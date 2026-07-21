# Task 4 — Numerically-stable row-wise softmax

First kernel that does a **reduction**. `softmax` is a fantastic teaching
example because you can't fuse it into a single elementwise op: you need one
pass to find the row max, then a subtract + exp, then another reduction to
divide by the sum.

Formula:
```
softmax(x)_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))
```
Subtracting `max(x)` before `exp` is what keeps things numerically stable for
large inputs. Without it, `exp(20)+ = overflow → inf → NaN row`.

## What's new vs. Task 2

* `nl.max(..., axis=1, keepdims=True)` reduces a `(128, N)` tile down to
  `(128, 1)` on the Scalar / Vector Engine.
* NKI **automatically broadcasts** the reduced `(128, 1)` tile back across
  the free axis when you feed it into `nl.subtract` or `nl.divide`.
* Two reductions are chained in one kernel (max → subtract → exp → sum → div).

## The kernel

```python
@nki.jit
def nki_softmax(x_tensor):
    M, N = x_tensor.shape
    y_tensor = nl.ndarray((M, N), dtype=x_tensor.dtype, buffer=nl.shared_hbm)

    TILE_M = nl.tile_size.pmax  # 128
    for i in nl.affine_range(M // TILE_M):
        row_lo = i * TILE_M
        row_hi = row_lo + TILE_M

        x_tile  = nl.load(x_tensor[row_lo:row_hi, :])
        row_max = nl.max(x_tile, axis=1, keepdims=True)      # (128, 1)
        shifted = nl.subtract(x_tile, row_max)               # (128, N)
        e       = nl.exp(shifted)
        row_sum = nl.sum(e, axis=1, keepdims=True)           # (128, 1)
        y_tile  = nl.divide(e, row_sum)                      # (128, N)
        nl.store(y_tensor[row_lo:row_hi, :], y_tile)
    return y_tensor
```

### Why `keepdims=True` matters

`nl.max` with `keepdims=False` would return shape `(128,)` — a 1-D tile with
no free axis. The following `nl.subtract(x_tile, row_max)` would fail because
the compiler can't align a `(128,)` tile with a `(128, N)` tile. Keeping the
free axis at length 1 lets NKI broadcast automatically.

### Why we tile along partition dim, not free dim

The reduction is over the last dim (`axis=1`). Each row (`128` of them per
tile) is completely independent, so it's safe — and cheap — to load a full
`(128, N)` tile and reduce it in one shot. If N were huge (say 32 K), we'd
need a *second* level of tiling along the free axis with a running max +
sum, mirroring the flash-attention pattern in Task 6.

## How to run

```bash
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
cd task4_softmax
python softmax.py --mode sim
python softmax.py --mode device
python softmax.py --mode both
```

## Expected output

```
[sim]    shape: (256, 1024)
[sim]    max |ref - nki|: 2.384e-07
[sim]    max |row_sum - 1|: 2.980e-07
[sim]    PASS
[device] shape: (256, 1024)
[device] max |ref - nki|: 1.431e-06
[device] max |row_sum - 1|: 2.027e-06
[device] PASS
```

`row_sum - 1` is a sanity check specific to softmax: every row must sum to
exactly 1. Both simulator and device stay under `3e-6`.

## Benchmark

```bash
python softmax.py --mode bench
```

Reference numbers on trn2.48xlarge (fp32, 1024×4096, host = 96-thread Xeon):

| Path                  | Median    | Notes                                       |
|-----------------------|-----------|---------------------------------------------|
| numpy on CPU          | 14.76 ms  | serial `exp` on each row, single-threaded.  |
| torch on CPU          |  0.815 ms | vectorized MKL softmax, 96-way parallel.    |
| torch (XLA) on Neuron |  4.313 ms | reference for the speedup column.           |
| NKI on Neuron         |  5.513 ms | teaching kernel, fp32.                      |
| NKI simulator (256×1024) | 19.75 ms | Python + numpy trace.                     |

Full bench log:
```
[bench-cpu]  numpy   softmax (1024×4096)  mean=12.276ms median=14.760ms min=8.853ms
[bench-cpu]  torch   softmax (1024×4096)  mean= 1.088ms median= 0.815ms min=0.216ms
[bench-dev]  NKI       (Neuron)           mean= 5.475ms median= 5.513ms min=5.207ms
[bench-dev]  torch(XLA)                   mean= 4.358ms median= 4.313ms min=4.195ms
             speedup NKI vs torch(XLA) = 0.80×
```

**Notice the numpy row.** 14.7 ms — because numpy `exp` isn't threaded across
rows for you, so a 1024-row softmax is essentially serialized. Torch on the
same CPU parallelizes internally and hits 0.8 ms (17× faster). This is
exactly why we hand-tile softmax on the accelerator: 96-way CPU parallelism
already beats a naive fp32 Neuron kernel at this workload size.

Where the Neuron paths pay off is *combined with a matmul on the same
device* — e.g. `Q^T @ K → softmax → @ V` (Task 6's flash-attention pattern),
where round-tripping through the CPU would swamp the softmax time in DMAs.

The 20% gap between NKI and XLA on Neuron: the reduction path in our
kernel launches many small ops (max, subtract, exp, sum, divide). Rewriting
with `nisa.tensor_reduce` + `nisa.reciprocal` + `nisa.tensor_scalar` (as
in the bootcamp's `softmax_isa`) fuses them and closes most of the gap.

## Extensions

* Try `x *= 20` and see the naive un-shifted version blow up. Then reproduce
  the shift trick and watch it recover.
* Add a temperature parameter — `softmax(x / T)`. It's a single extra
  `nl.divide` before the reductions.
* Fuse a following op, e.g. cross-entropy loss = `-log(softmax(x)_target)`,
  where the target is a per-row index.
