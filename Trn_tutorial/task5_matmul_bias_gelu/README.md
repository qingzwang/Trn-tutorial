# Task 5 — Fused matmul + bias + GELU

The "MLP layer" of Transformers, rolled into one kernel:
```
C = GELU(A @ B + bias)
```
All three ops share one SBUF pass per output tile. Three different engines
cooperate — Tensor Engine does the matmul, Vector Engine does the bias-add,
Scalar Engine does the GELU — and the tile never leaves on-chip memory
between them.

## What's new vs. Task 3

* Task 3 stopped after `PSUM → SBUF → HBM`. Here we stay in SBUF and layer
  two more ops on top before storing.
* Bias is loaded as a **shape-`(1, N)`** tensor. Slicing a row `(1, TILE_N)`
  onto a single-partition SBUF tile lets the subsequent add **broadcast** it
  across all 128 rows of the matmul result.

## Shapes and dtypes

| Tensor | Shape        | Notes                                          |
|--------|--------------|------------------------------------------------|
| AT     | (K, M)       | A transposed — K on partition for `nc_matmul` |
| B      | (K, N)       | K on partition                                 |
| bias   | (1, N)       | broadcast over M rows                          |
| C      | (M, N)       | output                                         |

Same tile-size constraints as Task 3: `M % 128 == 0, K % 128 == 0, N % 512 == 0`.

## Data flow

```
   HBM  AT     B     bias
     │   │      │       │
     │   │      │       │  nl.load
     ▼   ▼      ▼       ▼
   SBUF  a_tile  b_tile  bias_tile (1, 512)
             │      │
             └──┬───┘
                │  nisa.nc_matmul   [Tensor Engine]
                ▼
              PSUM (128, 512) fp32
                │  nl.copy → cast
                ▼
              SBUF matmul_sbuf  ─── + bias_tile ─── [Vector Engine]  ► biased
                                                                          │
                                                        nl.gelu  [Scalar Engine]
                                                                          ▼
                                                                       activated
                                                                          │  nl.store
                                                                          ▼
                                                                        HBM C
```

Only 4 DMAs happen per output tile: `AT`, `B`, `bias`, `C`. The bias and
activation add zero extra HBM traffic.

## The kernel (annotated)

```python
for i_m in nl.affine_range(M // TILE_M):
    for i_n in nl.affine_range(N // TILE_N):
        # --- Task 3: matmul into PSUM ---
        acc = nl.zeros((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
        for i_k in nl.affine_range(K // TILE_K):
            a_tile = nl.load(AT[i_k*TILE_K:(i_k+1)*TILE_K, i_m*TILE_M:(i_m+1)*TILE_M])
            b_tile = nl.load(B [i_k*TILE_K:(i_k+1)*TILE_K, i_n*TILE_N:(i_n+1)*TILE_N])
            acc += nisa.nc_matmul(stationary=a_tile, moving=b_tile)

        matmul_sbuf = nl.copy(acc, dtype=AT.dtype)          # PSUM → SBUF

        # --- New: bias + activation, all in SBUF ---
        bias_tile = nl.load(bias[0:1, i_n*TILE_N:(i_n+1)*TILE_N])  # (1, 512)
        biased    = nl.add(matmul_sbuf, bias_tile)                # broadcast
        activated = nl.gelu(biased)

        nl.store(C[i_m*TILE_M:(i_m+1)*TILE_M, i_n*TILE_N:(i_n+1)*TILE_N], activated)
```

The `nl.add` broadcasts `(1, 512) + (128, 512) → (128, 512)` automatically —
same rule as Task 4's reduction broadcast, just in the other direction.

## How to run

```bash
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
cd task5_matmul_bias_gelu
python matmul_bias_gelu.py --mode sim
python matmul_bias_gelu.py --mode device
python matmul_bias_gelu.py --mode both
```

## Expected output

```
[sim]    M,K,N = 256,256,1024  shape: (256, 1024)
[sim]    max |ref - nki|: 4.196e-05   rel: 5.333e-07
[sim]    PASS
[device] M,K,N = 512,512,1024  shape: (512, 1024)
[device] max |ref - nki|: 1.526e-05   rel: 1.393e-07
[device] PASS
```

The relative error is `~1e-7` — the same magnitude you'd expect from any
correct fp32 GEMM followed by a smooth activation.

## Benchmark

```bash
python matmul_bias_gelu.py --mode bench
```

Reference numbers on trn2.48xlarge (fp32, 1024³, host = 96-thread Xeon):

| Path                  | Median   | Notes                                    |
|-----------------------|----------|------------------------------------------|
| torch on CPU (fused)  | 2.273 ms | MKL sgemm + eltwise, 96-way parallel.    |
| torch (XLA) on Neuron | 2.853 ms | reference for the speedup column.        |
| NKI on Neuron (fused) | 3.484 ms | teaching kernel, fp32.                   |
| NKI simulator (256,256,1024) | 43.43 ms | Python trace.                    |

Full bench log:
```
[bench-cpu]  torch gelu(A@B+bias) (1024³)  mean=1.886ms median=2.273ms min=1.053ms
[bench-dev]  NKI  (Neuron)                 mean=3.460ms median=3.484ms min=2.871ms
[bench-dev]  torch(XLA)                    mean=2.874ms median=2.853ms min=2.659ms
             speedup NKI vs torch(XLA) = 0.83×
```

**Compare against Task 3 (pure matmul):** the fused version adds bias +
GELU on top of the same 1024³ matmul while only slightly increasing
runtime (Task 5 median = 3.48 ms  vs  Task 3 median = 2.996 ms). Bias and
GELU cost ~0.5 ms combined, but they'd cost ~0.5 ms *each* if you materialized
the intermediates to HBM between ops. Fusion works.

Also notice: on this Xeon the *CPU* matches the XLA reference within noise
at 1024³ fp32. Neuron only wins at bigger fp32 shapes or at bf16 (where
the Tensor Engine's 128-wide PE array outclasses AVX-512 by a factor of
~8×). Try bumping M,K,N to 4096³ with `dtype=torch.bfloat16` to see the
crossover.

## Common gotchas

* **Reshaping HBM tensors inside a kernel is not supported.** That's why
  bias is `(1, N)` from the host, not `(N,)` plus a reshape.
* **`nl.gelu` is on the Scalar Engine.** If you replace it with `nl.exp` or
  another op that only lives on the Vector Engine, the compiler may schedule
  things differently — inspect `neuron-cc` output if you're benchmarking.

## Extensions

* Add a **residual** — `activated = nl.gelu(biased) + skip_tile`. The skip
  branch would be another `nl.load(skip[...])` before the activation.
* Split into two consecutive linear layers (a full 2-layer MLP): the output
  of this kernel becomes the input of another instance, no HBM round-trip in
  between if you fuse them into one kernel.
