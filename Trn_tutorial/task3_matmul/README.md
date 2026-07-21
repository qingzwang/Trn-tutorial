# Task 3 — Matrix multiply on the Tensor Engine

The first two tasks used the Vector / Scalar engines. This one drives the
**Tensor Engine** — the 128 × 128 systolic PE array that gives Trainium its
throughput on GEMM-heavy workloads.

We compute `C = A @ B` with:
* `AT` (i.e. A transposed) of shape `(K, M)`,
* `B`  of shape `(K, N)`,
* `C`  of shape `(M, N)`.

Passing A as its transpose keeps the contraction dim K on the partition axis
of both operand tiles, which is what `nisa.nc_matmul` requires.

## Where the data lives

```
  HBM   AT (K, M)      B (K, N)
   │                    │
   │   nl.load          │   nl.load
   ▼                    ▼
  SBUF a_tile (128,128)  b_tile (128,512)
        │  stationary       │  moving
        ▼                   ▼
     Tensor Engine ── nc_matmul ──►  PSUM (128, 512)  fp32
                                        │
                                        │  accumulate over K  (partial sums)
                                        │
                                        ▼
                                     nl.copy → SBUF (dtype cast back)
                                                │
                                                ▼
                                             HBM  C[Mtile, Ntile]
```

Key facts:

* **PSUM is float32-only** and is the only place `nc_matmul` can write. Even
  if the operands are bf16, the accumulator is fp32 — this is the source of
  Trainium's numerical stability on long reductions.
* **PSUM can't be DMA'd**. You always move it to SBUF first (`nl.copy`).
* **`nc_matmul(stationary, moving)` returns `stationary.T @ moving`.** So
  `stationary` should have K on the free axis (= the M chunk); its partition
  axis is K. That's precisely why we hand A in as `AT`.

## The kernel

```python
TILE_K = nl.tile_size.pmax                    # 128
TILE_M = nl.tile_size.gemm_stationary_fmax    # 128
TILE_N = nl.tile_size.gemm_moving_fmax        # 512

C = nl.ndarray((M, N), dtype=AT.dtype, buffer=nl.shared_hbm)

for i_m in nl.affine_range(M // TILE_M):
    for i_n in nl.affine_range(N // TILE_N):
        acc = nl.zeros((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)

        for i_k in nl.affine_range(K // TILE_K):
            a_tile = nl.load(AT[i_k*TILE_K:(i_k+1)*TILE_K,
                                i_m*TILE_M:(i_m+1)*TILE_M])
            b_tile = nl.load(B[i_k*TILE_K:(i_k+1)*TILE_K,
                               i_n*TILE_N:(i_n+1)*TILE_N])
            acc += nisa.nc_matmul(stationary=a_tile, moving=b_tile)

        out_sbuf = nl.copy(acc, dtype=AT.dtype)          # PSUM → SBUF
        nl.store(C[i_m*TILE_M:(i_m+1)*TILE_M,
                   i_n*TILE_N:(i_n+1)*TILE_N], out_sbuf)
```

Three nested loops correspond to the three GEMM dimensions:

| Loop     | What it walks over | Tile shape used |
|----------|--------------------|-----------------|
| `i_m`    | rows of C          | pick which 128 rows of the output |
| `i_n`    | cols of C          | pick which 512 cols of the output |
| `i_k`    | contraction K      | partial matmuls summed into PSUM |

Every output tile is produced by **exactly one PSUM zero + `K/128` matmuls +
one PSUM→SBUF copy + one DMA-out**.

## How to run

```bash
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
cd task3_matmul
python matmul.py --mode sim      # simulator only
python matmul.py --mode device   # real NeuronCore
python matmul.py --mode both     # both
```

## Expected output

```
Neuron NKI - Kernel call: nki_matmul(AT = Tensor(shape: (256, 256), dtype: float32), B = Tensor(shape: (256, 1024), dtype: float32))
[sim]    M,K,N = 256,256,1024  shape: (256, 1024)
[sim]    max |ref - nki|: 4.196e-05   relative: 5.416e-07
[sim]    PASS
Compiler status PASS
[device] M,K,N = 512,512,1024  shape: (512, 1024)
[device] max |ref - nki|: 0.000e+00   relative: 0.000e+00
[device] PASS
```

**Why the simulator shows tiny non-zero error but the device shows exactly
zero:** the simulator adds partial matmuls in a slightly different order than
the systolic array; different fp32 add ordering ⇒ different last-bit rounding.
Both are well within the reference GEMM tolerance.

## Extending it

Two natural next steps (both are TODOs left intentionally for readers):

1. **Handle ragged shapes.** Drop the `M % 128 == 0` / `N % 512 == 0`
   assertions. Use `min(TILE_*, ...)` at the loop tail, as in Task 2's edge
   case pointer.
2. **Fuse a bias-add + ReLU** so it becomes `C = relu(A @ B + bias)`. The
   fused version stays entirely in SBUF between the three ops. See
   `writing-kernels/writing_kernels_session.py::fused_matmul_bias_relu` in
   the bootcamp archive for the reference implementation.
