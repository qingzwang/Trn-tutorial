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
```

The device path uses `torch-xla`; the first run per kernel takes ~30 s while
the Neuron compiler produces a NEFF (Neuron Executable File Format). Subsequent
runs of the same shape hit the cache and finish in seconds.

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
