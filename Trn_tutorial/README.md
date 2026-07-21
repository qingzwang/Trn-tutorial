# NKI Hands-on Tutorial (Trn1 / Trn2)

Six tiny, self-contained NKI (Neuron Kernel Interface) kernels — each
progressively introduces one more concept. Every task compiles and runs
end-to-end on a real NeuronCore **and** in the pure-numpy simulator.

Tasks 1–3 are the core basics; 4–6 are optional deeper dives you can pick
from depending on interest.

| # | Folder | What you learn | Engines used |
|---|--------|----------------|--------------|
| 1 | [`task1_tensor_add/`](task1_tensor_add/) | The NKI programming model: `@nki.jit`, HBM → SBUF → HBM, one tile | Vector |
| 2 | [`task2_tiled_exp_scale/`](task2_tiled_exp_scale/) | Tiling along the partition dim with `nl.affine_range`, fusing two ops in one SBUF pass | Vector / Scalar |
| 3 | [`task3_matmul/`](task3_matmul/) | Using the Tensor Engine via `nisa.nc_matmul`, PSUM accumulation over the contraction dim | Tensor + Vector |
| 4 | [`task4_softmax/`](task4_softmax/) | Row-wise reductions (`nl.max`, `nl.sum`) with `keepdims=True` broadcasting; numerically-stable softmax | Vector / Scalar |
| 5 | [`task5_matmul_bias_gelu/`](task5_matmul_bias_gelu/) | Fusing three ops in SBUF: matmul + broadcast-bias + activation | Tensor + Vector + Scalar |
| 6 | [`task6_flash_attention/`](task6_flash_attention/) | Mini flash-attention: online softmax with running max/normalizer, `sequential_range`, in-place `[...] =` updates | Tensor + Vector + Scalar |

## Prerequisites

* A Trn1 / Trn2 instance (or the Neuron simulator on any Linux box with the
  Neuron SDK installed).
* A Neuron python venv, e.g. `/opt/aws_neuronx_venv_pytorch_2_9`. Verify with:
  ```bash
  source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
  python -c "import neuronxcc.nki as nki; import neuronxcc.nki.language as nl; print('ok')"
  ```
* Optional: `neuron-ls` to confirm devices are visible.

## Running any task

Every task exposes the same CLI:

```bash
python <task>.py --mode sim      # numpy simulator, fast, no device needed
python <task>.py --mode device   # compile + run on a NeuronCore
python <task>.py --mode both     # both, sim first
python <task>.py --mode bench    # timing: sim + device, compile vs steady-state
```

The device path uses `torch-xla`; the first run per kernel takes ~30 s while
the Neuron compiler produces a NEFF (Neuron Executable File Format). Subsequent
runs of the same shape hit the cache and finish in seconds.

## Reading `--mode bench` output

Bench mode reports **four** things — a full ladder from CPU to hand-written NKI:

1. **NKI simulator time** — pure Python + numpy, useful only to see relative
   kernel complexity (matmul is bigger than exp+scale, etc.). Not comparable
   to real hardware.
2. **CPU baselines** — numpy and torch running on the host Xeon (this trn2
   has 96 threads). `benchmark_cpu` forces materialization with
   `.sum().item()` on every call because torch on CPU dispatches into MKL
   kernels that can complete asynchronously; the sync adds ~0.02–0.05 ms
   of overhead, dwarfed by any real op.
3. **Compile / first-call latency** on Neuron — the first device call
   includes graph tracing + Neuron compilation to a NEFF. The Neuron runtime
   caches NEFFs under `/var/tmp/neuron-compile-cache/`, so **the same script
   rerun a few seconds later drops this to ~10 ms**. Clear that cache to
   see a cold compile again.
4. **Steady-state execution time** — mean / median / min of 10–20 runs on
   Neuron for both NKI and torch-XLA, after warmup. The speedup line divides
   `torch(XLA) mean / NKI mean` — > 1.0 means the NKI kernel is faster than
   the same op expressed in torch and lowered by the Neuron XLA backend.

The device benchmark forces materialization with `.cpu()` on every run.
Without it, torch-XLA is lazy and will dead-code-eliminate a discarded
result — you'd see a constant ~0.1 ms "reference time" regardless of shape.

**Is CPU or Neuron faster? Should NKI beat the XLA backend?** Depends on
the workload:

* **Small workloads (Tasks 1, 2, 4)** — CPU wins. 96-thread MKL beats
  Neuron's ~1 ms PCIe launch floor for anything that fits in cache.
* **Compute-heavy workloads (Tasks 3, 5, 6)** — Neuron is competitive with
  CPU at 1024³ fp32 and pulls far ahead at larger shapes / lower precision.
* **NKI vs the XLA lowering** — Our teaching kernels use fp32 without
  PE-array tiling, so they land between 0.5× and 1.0× of the XLA reference
  on Neuron. The point of writing NKI is either (a) to express *fused* ops
  that XLA wouldn't fuse (Task 5 puts three ops in one SBUF pass; Task 6
  skips the O(seq²) HBM write), or (b) to hand-tune shapes the autotuner
  doesn't cover.

See each task's README "Benchmark" section for the concrete numbers.

## How the pieces fit together

```
  HBM  (host-visible device DRAM, big + slow)
   │      nl.load / nl.store   ⇐  Task 1 pattern
   ▼
  SBUF  (128 partitions × per-core scratchpad, fast)
   │      elementwise + scalar ⇐  Task 1 & 2 (Vector / Scalar engines)
   │      nc_matmul out ─┐
   │                     ▼
   │                   PSUM  (float32 systolic-array accumulator)
   │                     │
   │      nl.copy        │      ⇐  Task 3 pattern
   ▼                     ▼
  SBUF  ←────────────────┘
   │
   ▼
  HBM
```

Two invariants make NKI code look the way it does:

1. **Partition axis = first axis, ≤ 128.** Every SBUF tile is laid out across
   128 physical SRAM banks. A tile bigger than 128 rows won't fit; you tile.
2. **Only the Tensor Engine writes PSUM, and PSUM only feeds SBUF.** So after
   a matmul, you always end with `nl.copy(psum_tile) → SBUF → HBM`.

## Reference

- Official quickstart: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/quickstart-implement-run-kernel.html>
- NKI language docs: `neuronxcc.nki.language`
- NKI ISA docs: `neuronxcc.nki.isa` (for `nc_matmul`, `tensor_tensor`, etc.)
- Bootcamp source that inspired Task 3's matmul pattern:
  `s3://sagemaker-us-east-1-420486383638/NKIBootcamp-main.zip`
  (see `writing-kernels/writing_kernels_session.py` inside).
