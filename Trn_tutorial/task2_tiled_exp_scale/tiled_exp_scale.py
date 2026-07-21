"""
Task 2 — Tiled fused kernel: y = exp(x) * scale.

What's new vs. Task 1?
  * Task 1 required rows <= 128 because one NKI tile can occupy at most 128
    SBUF partitions.
  * Real tensors are bigger, so we tile along the partition dim (rows) with a
    Python `for` loop wrapped in `nl.affine_range`.
  * We also fuse two ops (exp + scalar multiply) into one SBUF pass — the tile
    stays on-chip between the two ops, so we save an HBM round-trip.

Kernel signature: y = exp(x) * scale
  - x:     (M, N) tensor, M can be arbitrary (but a multiple of 128 keeps this
           example simple; see Task 1's README for the edge-case pattern).
  - scale: python float, applied as a broadcast scalar multiply.
"""

import argparse
import math
import numpy as np
import torch
from torch_xla.core import xla_model as xm

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl


@nki.jit
def nki_exp_scale(x_tensor, scale):
    """Compute y = exp(x) * scale, tiled across the partition dimension."""
    M, N = x_tensor.shape

    # Output lives in HBM so the host can read it back.
    y_tensor = nl.ndarray((M, N), dtype=x_tensor.dtype, buffer=nl.shared_hbm)

    TILE_M = nl.tile_size.pmax  # 128 SBUF partitions per tile
    num_tiles = M // TILE_M     # assume M is a multiple of 128 for clarity

    # `nl.affine_range` tells the compiler "iterations are independent" so it
    # can pipeline DMA/compute across tiles. A plain `range` also works but is
    # more restrictive.
    for i in nl.affine_range(num_tiles):
        row_lo = i * TILE_M
        row_hi = row_lo + TILE_M

        # Load one (128, N) tile from HBM into SBUF.
        x_tile = nl.load(x_tensor[row_lo:row_hi, :])

        # Fused compute: exp on the scalar/vector engine, then a scalar multiply.
        # Both are lazy element-wise ops that stay in SBUF.
        y_tile = nl.exp(x_tile) * scale

        # DMA the tile back to HBM.
        nl.store(y_tensor[row_lo:row_hi, :], y_tile)

    return y_tensor


def run_in_simulator():
    """Numerically verify the kernel via the NKI numpy simulator."""
    rng = np.random.default_rng(0)
    # 512 rows > 128 → the kernel must tile 512/128 = 4 times.
    x = rng.standard_normal((512, 1024)).astype(np.float32)
    scale = 0.5

    y = nki.simulate_kernel(nki_exp_scale, x, scale)
    ref = np.exp(x) * scale

    max_abs_err = float(np.max(np.abs(ref - y)))
    print(f"[sim]    tiles: {512 // 128}  shape: {y.shape}")
    print(f"[sim]    max |ref - nki|: {max_abs_err:.3e}")
    assert np.allclose(ref, y, atol=1e-5, rtol=1e-5)
    print("[sim]    PASS")


def run_on_device():
    """Run the kernel on a NeuronCore through torch-xla."""
    device = xm.xla_device()
    torch.manual_seed(0)

    x = torch.randn((512, 1024), dtype=torch.float32, device=device)
    scale = 0.5

    y = nki_exp_scale(x, scale)
    xm.mark_step()  # force the XLA graph to execute

    ref = (torch.exp(x) * scale).cpu()
    got = y.cpu()
    max_abs_err = (ref - got).abs().max().item()
    print(f"[device] tiles: {512 // 128}  shape: {tuple(got.shape)}")
    print(f"[device] max |ref - nki|: {max_abs_err:.3e}")
    assert torch.allclose(ref, got, atol=1e-4, rtol=1e-4)
    print("[device] PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["device", "sim", "both"], default="both")
    args = parser.parse_args()

    if args.mode in ("sim", "both"):
        run_in_simulator()
    if args.mode in ("device", "both"):
        run_on_device()


if __name__ == "__main__":
    main()
