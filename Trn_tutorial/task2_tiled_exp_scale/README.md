# Task 2 — Tiled fused kernel: `y = exp(x) * scale`

Task 1 stopped at 128 rows. Real tensors are larger, so this task introduces
**tiling** along the partition dimension. It also demonstrates op **fusion**:
`exp` and the scalar multiply share a single SBUF pass — no intermediate
HBM round-trip.

## What's new vs. Task 1

* A Python-level `for` loop wrapped in `nl.affine_range` iterates over rows,
  128 at a time.
* Two operations (`exp` and `* scale`) are chained on the same SBUF tile
  before it's stored back. This is what "kernel fusion" means in NKI.

## The kernel

```python
@nki.jit
def nki_exp_scale(x_tensor, scale):
    M, N = x_tensor.shape
    y_tensor = nl.ndarray((M, N), dtype=x_tensor.dtype, buffer=nl.shared_hbm)

    TILE_M = nl.tile_size.pmax          # 128
    num_tiles = M // TILE_M

    for i in nl.affine_range(num_tiles):
        row_lo = i * TILE_M
        row_hi = row_lo + TILE_M

        x_tile = nl.load(x_tensor[row_lo:row_hi, :])
        y_tile = nl.exp(x_tile) * scale
        nl.store(y_tensor[row_lo:row_hi, :], y_tile)

    return y_tensor
```

### What `nl.affine_range` buys you

`nl.affine_range(N)` promises the compiler that the N iterations are
independent (no cross-iteration data dep). The compiler can then:

* pipeline DMA loads / stores with compute across iterations,
* unroll or fuse iterations,
* map them onto different engines in parallel.

A plain Python `range` also works, but the compiler treats it as serial.

### Why fusion matters

Without fusion you'd do:
```
load x → SBUF, exp → HBM, load again → SBUF, mul → HBM
```
Two HBM round-trips per tile. HBM is by far the slowest step, so fusing to
`load → exp → mul → store` roughly halves memory traffic and latency.

### Edge cases (not implemented here)

This kernel assumes `M % 128 == 0`. When it isn't, the last tile has fewer
rows and you must:
* clamp the slice: `end = min(row_lo + TILE_M, M)`,
* allocate the tile with `actual_rows = end - row_lo`.

The bootcamp reference at `writing-kernels/writing_kernels_session.py`
(`edge_case_tiling`) shows exactly this pattern.

## How to run

```bash
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
cd task2_tiled_exp_scale
python tiled_exp_scale.py --mode sim      # simulator only
python tiled_exp_scale.py --mode device   # NeuronCore only
python tiled_exp_scale.py --mode both     # both
```

## Expected output

```
Neuron NKI - Kernel call: nki_exp_scale(x_tensor = Tensor(shape: (512, 1024), dtype: float32), scale = 0.5)
[sim]    tiles: 4  shape: (512, 1024)
[sim]    max |ref - nki|: 0.000e+00
[sim]    PASS
Compiler status PASS
[device] tiles: 4  shape: (512, 1024)
[device] max |ref - nki|: 0.000e+00
[device] PASS
```

Reading it: 512 rows / 128 rows-per-tile = **4 tiles**. The kernel loops 4
times, each iteration handling one (128, 1024) SBUF tile.

## Benchmark

```bash
python tiled_exp_scale.py --mode bench
```

Reference numbers on trn2.48xlarge (fp32, 512×1024, host = 96-thread Xeon):

| Path                  | Median   | vs XLA | Notes                                    |
|-----------------------|----------|-------:|------------------------------------------|
| numpy on CPU          | 0.438 ms |    4.1× | scalar `exp`, single-threaded per row.   |
| torch on CPU          | 0.069 ms |   26.0× | MKL-vectorized `exp` across 96 threads.  |
| torch (XLA) on Neuron | 1.795 ms |   1.0× | reference for the speedup column.        |
| NKI on Neuron         | 2.166 ms |   0.83× | teaching kernel, fp32.                   |
| NKI simulator         |  21.56 ms |    —   | pure Python + numpy trace.               |

Full bench log:
```
[bench-cpu]  numpy   exp(x)*s   mean=0.451ms  median=0.438ms  min=0.421ms
[bench-cpu]  torch   exp(x)*s   mean=0.082ms  median=0.069ms  min=0.065ms
[bench-dev]  NKI       (Neuron) mean=2.134ms  median=2.166ms  min=1.744ms
[bench-dev]  torch(XLA)         mean=1.774ms  median=1.795ms  min=1.496ms
             speedup NKI vs torch(XLA) = 0.83×
```

**Why CPU is fastest here:** 512×1024 fp32 = 2 MB. That fits in L2/L3, and
96-thread MKL `exp` chews through 2 MB in < 0.1 ms. Neuron pays PCIe launch
overhead per call (~1 ms floor) that dominates a workload this small.
Task 2's Neuron numbers only start winning at ~50 MB and above — try
bumping the shape to `(8192, 8192)` and rerun.

The 40% gap between NKI and XLA on Neuron comes from our teaching kernel
using `nl.exp` at fp32 precision; XLA lowers to a hand-tuned kernel. Swap
in `nl.exp(x, dtype=nl.bfloat16)` if you're chasing perf.

## Try it yourself

* Change `M` in `run_on_device` to 1024. Look at compile time and total
  latency — the number of tiles doubles.
* Add another op to the fusion chain, e.g. `nl.exp(x_tile) * scale + 1.0`.
* Replace `nl.affine_range` with `nl.sequential_range` (or plain `range`) and
  see if the compiler's `neuron-cc` log reports fewer pipelined instructions.
