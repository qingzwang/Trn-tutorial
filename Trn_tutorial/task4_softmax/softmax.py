"""
Task 4 — Numerically-stable row-wise softmax.

Softmax(x)_i = exp(x_i - max(x)) / sum_j exp(x_j - max(x))

The "- max(x)" trick keeps `exp` from overflowing when any x is large.

What's new vs. Task 2?
  * Task 2 was purely elementwise. Here we do REDUCTIONS along the free axis
    (max over a row, then sum over a row).
  * The reduction result must be BROADCAST back across the same axis before
    the subtract and divide can happen — NKI handles that automatically as
    long as the reduced tensor is `keepdims=True`.

Input layout: (M, N) where the softmax is applied over the last dim (N).
For clarity this kernel assumes M is a multiple of 128; N is arbitrary.
"""

import argparse
import numpy as np
import torch
from torch_xla.core import xla_model as xm

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl


@nki.jit
def nki_softmax(x_tensor):
    """Row-wise softmax on the last dim, tiled across the partition dim."""
    M, N = x_tensor.shape
    y_tensor = nl.ndarray((M, N), dtype=x_tensor.dtype, buffer=nl.shared_hbm)

    TILE_M = nl.tile_size.pmax          # 128 rows per tile
    num_tiles = M // TILE_M

    for i in nl.affine_range(num_tiles):
        row_lo = i * TILE_M
        row_hi = row_lo + TILE_M

        # Bring (128, N) rows on-chip.
        x_tile = nl.load(x_tensor[row_lo:row_hi, :])

        # ---- Step 1: row-wise max (reduce over the free axis) ----------------
        # `axis=1` reduces along N; `keepdims=True` keeps the result shaped
        # (128, 1) so the following subtract broadcasts across all N cols.
        row_max = nl.max(x_tile, axis=1, keepdims=True)

        # ---- Step 2: shift + exp ---------------------------------------------
        # nl.exp(a - b) is a single fused elementwise op on the Scalar engine.
        shifted = nl.subtract(x_tile, row_max)
        e = nl.exp(shifted)

        # ---- Step 3: row-wise sum, then divide -------------------------------
        row_sum = nl.sum(e, axis=1, keepdims=True)   # (128, 1)
        y_tile = nl.divide(e, row_sum)               # broadcasts (128, N)

        nl.store(y_tensor[row_lo:row_hi, :], y_tile)

    return y_tensor


def run_in_simulator():
    rng = np.random.default_rng(0)
    # Mix small and large values so the "- max" step is doing real work.
    x = rng.standard_normal((256, 1024)).astype(np.float32) * 8.0
    y = nki.simulate_kernel(nki_softmax, x)

    x64 = x.astype(np.float64)
    ref = np.exp(x64 - x64.max(axis=1, keepdims=True))
    ref = ref / ref.sum(axis=1, keepdims=True)
    ref = ref.astype(np.float32)

    max_abs_err = float(np.max(np.abs(ref - y)))
    row_sum_err = float(np.max(np.abs(y.sum(axis=1) - 1.0)))
    print(f"[sim]    shape: {y.shape}")
    print(f"[sim]    max |ref - nki|: {max_abs_err:.3e}")
    print(f"[sim]    max |row_sum - 1|: {row_sum_err:.3e}")
    assert np.allclose(ref, y, atol=1e-5, rtol=1e-5)
    print("[sim]    PASS")


def run_on_device():
    device = xm.xla_device()
    torch.manual_seed(0)

    x = (torch.randn((256, 1024), dtype=torch.float32, device=device) * 8.0)
    y = nki_softmax(x)
    xm.mark_step()

    ref = torch.softmax(x, dim=-1).cpu()
    got = y.cpu()
    max_abs_err = (ref - got).abs().max().item()
    row_sum_err = (got.sum(dim=-1) - 1.0).abs().max().item()
    print(f"[device] shape: {tuple(got.shape)}")
    print(f"[device] max |ref - nki|: {max_abs_err:.3e}")
    print(f"[device] max |row_sum - 1|: {row_sum_err:.3e}")
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-4)
    print("[device] PASS")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["device", "sim", "both"], default="both")
    a = p.parse_args()
    if a.mode in ("sim", "both"):
        run_in_simulator()
    if a.mode in ("device", "both"):
        run_on_device()


if __name__ == "__main__":
    main()
