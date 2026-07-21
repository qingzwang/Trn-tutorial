"""
Task 1 — Element-wise tensor add on a single NKI tile.

Goal: write the smallest possible NKI kernel that:
  1) loads two input tensors from HBM into SBUF,
  2) adds them on-chip,
  3) stores the result back to HBM.

Shape constraint: this kernel only handles inputs that fit in ONE tile,
i.e. rows <= nl.tile_size.pmax (128) and any number of columns.
Task 2 removes that restriction by adding tiling loops.
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch_xla.core import xla_model as xm

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench_utils import benchmark_sim, benchmark_cpu, benchmark_device  # noqa: E402


@nki.jit
def nki_tensor_add_single_tile(a_tensor, b_tensor):
    """Add two 2-D tensors that fit in a single NKI tile.

    Layout note: NKI tiles are (partition, free). The partition dim is mapped
    onto the 128 SBUF partitions of a NeuronCore, so it must be <= 128.
    """
    # Allocate an HBM tensor for the output. `shared_hbm` means the buffer is
    # visible to the host once the kernel returns.
    c_tensor = nl.ndarray(a_tensor.shape, dtype=a_tensor.dtype, buffer=nl.shared_hbm)

    # DMA the inputs from HBM into on-chip SBUF. `a` and `b` are tiles now.
    a = nl.load(a_tensor)
    b = nl.load(b_tensor)

    # Elementwise add happens on the vector engine.
    c = a + b

    # DMA the result back out to HBM.
    nl.store(c_tensor, c)
    return c_tensor


def run_on_device():
    """Execute the kernel on a real NeuronCore via torch-xla."""
    device = xm.xla_device()
    torch.manual_seed(0)

    # Keep rows <= 128 so everything fits in one tile.
    a = torch.rand((64, 512), dtype=torch.float32, device=device)
    b = torch.rand((64, 512), dtype=torch.float32, device=device)

    c = nki_tensor_add_single_tile(a, b)
    xm.mark_step()  # force graph execution

    ref = (a + b).cpu()
    got = c.cpu()
    max_abs_err = (ref - got).abs().max().item()
    print(f"[device] output shape: {tuple(got.shape)}  dtype: {got.dtype}")
    print(f"[device] max |ref - nki|: {max_abs_err:.3e}")
    assert torch.allclose(ref, got, atol=1e-5), "NKI result diverges from torch"
    print("[device] PASS")


def run_in_simulator():
    """Numerically verify the kernel without touching a NeuronCore.

    `nki.simulate_kernel` runs the kernel on numpy arrays through the NKI
    functional simulator, which is handy for CI and for iterating on kernels
    without waiting for compilation.
    """
    a = np.random.rand(64, 512).astype(np.float32)
    b = np.random.rand(64, 512).astype(np.float32)
    c = nki.simulate_kernel(nki_tensor_add_single_tile, a, b)

    max_abs_err = float(np.max(np.abs((a + b) - c)))
    print(f"[sim]    output shape: {c.shape}  dtype: {c.dtype}")
    print(f"[sim]    max |ref - nki|: {max_abs_err:.3e}")
    assert np.allclose(a + b, c, atol=1e-5)
    print("[sim]    PASS")


def run_benchmark(n_sim=10, n_cpu=50, n_dev=20):
    """Report CPU / simulator / device timings, with compile-vs-steady-state split."""
    print("=== Task 1: tensor add ===")

    a_np = np.random.rand(64, 512).astype(np.float32)
    b_np = np.random.rand(64, 512).astype(np.float32)
    benchmark_sim("nki_tensor_add (64, 512)",
                  lambda: nki.simulate_kernel(nki_tensor_add_single_tile, a_np, b_np),
                  n=n_sim)

    # ---- CPU baselines (numpy + torch, same shape as the device run) --------
    a_cpu = torch.rand((64, 512), dtype=torch.float32)
    b_cpu = torch.rand((64, 512), dtype=torch.float32)
    benchmark_cpu("numpy  a+b  (64, 512)", lambda: a_np + b_np, n=n_cpu)
    benchmark_cpu("torch  a+b  (64, 512) [cpu]", lambda: a_cpu + b_cpu, n=n_cpu)

    # ---- Neuron: torch(XLA) vs NKI ------------------------------------------
    device = xm.xla_device()
    torch.manual_seed(0)
    a = torch.rand((64, 512), dtype=torch.float32, device=device)
    b = torch.rand((64, 512), dtype=torch.float32, device=device)

    benchmark_device(
        "nki_tensor_add (64, 512)  vs  torch a+b",
        nki_fn=lambda: nki_tensor_add_single_tile(a, b),
        ref_fn=lambda: a + b,
        n=n_dev,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["device", "sim", "both", "bench"],
        default="both",
        help="'device' compiles + runs on a real NeuronCore, "
             "'sim' runs the numpy simulator, 'both' runs both, "
             "'bench' times sim + device (with compile vs steady-state split).",
    )
    args = parser.parse_args()

    if args.mode in ("sim", "both"):
        run_in_simulator()
    if args.mode in ("device", "both"):
        run_on_device()
    if args.mode == "bench":
        run_benchmark()


if __name__ == "__main__":
    main()
