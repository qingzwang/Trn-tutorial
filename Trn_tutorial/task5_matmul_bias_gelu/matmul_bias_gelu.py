"""
Task 5 — Fused kernel: C = GELU(A @ B + bias).

Extends Task 3 by keeping the output tile on-chip while three engines
cooperate to finish it:

    HBM ─── nl.load ──► SBUF (a_tile, b_tile)
    SBUF ── nc_matmul ► PSUM   (Tensor Engine, fp32 accumulator)
    PSUM ── nl.copy ──► SBUF   (matmul_sbuf)
    SBUF ── + bias ───► SBUF   (Vector Engine, broadcast add)
    SBUF ── GELU ─────► SBUF   (Scalar/Vector Engine activation)
    SBUF ── nl.store ─► HBM

Everything between the initial `load` and the final `store` stays in SBUF —
one HBM read for A, one for B, one for bias, one HBM write for the output
tile. No intermediate round-trips.

Assumes M, K multiples of 128; N a multiple of 512 (same as Task 3).
"""

import argparse
import math
import os
import sys

import numpy as np
import torch
from torch_xla.core import xla_model as xm

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench_utils import benchmark_sim, benchmark_cpu, benchmark_device  # noqa: E402


@nki.jit
def nki_matmul_bias_gelu(AT, B, bias):
    """C = GELU(A @ B + bias), with A supplied as AT of shape (K, M)."""
    K, M = AT.shape
    K2, N = B.shape

    TILE_K = nl.tile_size.pmax                    # 128
    TILE_M = nl.tile_size.gemm_stationary_fmax    # 128
    TILE_N = nl.tile_size.gemm_moving_fmax        # 512

    assert K == K2, f"K mismatch: AT has K={K}, B has K={K2}"
    assert bias.shape == (1, N), f"bias must be shape (1, N), got {bias.shape}"
    assert M % TILE_M == 0 and K % TILE_K == 0 and N % TILE_N == 0

    C = nl.ndarray((M, N), dtype=AT.dtype, buffer=nl.shared_hbm)

    for i_m in nl.affine_range(M // TILE_M):
        for i_n in nl.affine_range(N // TILE_N):

            # PSUM (fp32) accumulator, zeroed once per output tile.
            acc = nl.zeros((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)

            # Contraction over K — same pattern as Task 3.
            for i_k in nl.affine_range(K // TILE_K):
                a_tile = nl.load(AT[i_k * TILE_K:(i_k + 1) * TILE_K,
                                    i_m * TILE_M:(i_m + 1) * TILE_M])
                b_tile = nl.load(B[i_k * TILE_K:(i_k + 1) * TILE_K,
                                   i_n * TILE_N:(i_n + 1) * TILE_N])
                acc += nisa.nc_matmul(stationary=a_tile, moving=b_tile)

            # PSUM → SBUF; cast back to input dtype.
            matmul_sbuf = nl.copy(acc, dtype=AT.dtype)

            # Load the bias slice for this N-tile as a (1, TILE_N) tile. Bias
            # is stored on the host as shape (1, N) precisely so we can slice
            # directly along the free axis without any reshape. The subsequent
            # add broadcasts this single-partition tile across all 128 rows
            # of matmul_sbuf.
            bias_tile = nl.load(bias[0:1, i_n * TILE_N:(i_n + 1) * TILE_N])

            # Vector Engine: element-wise add with broadcast.
            biased = nl.add(matmul_sbuf, bias_tile)

            # Scalar/Vector Engine: GELU activation.
            activated = nl.gelu(biased)

            nl.store(C[i_m * TILE_M:(i_m + 1) * TILE_M,
                       i_n * TILE_N:(i_n + 1) * TILE_N],
                     activated)

    return C


def _torch_gelu(x):
    # Matches torch's default 'none' approximation used by nl.gelu.
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _np_gelu(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def run_in_simulator():
    rng = np.random.default_rng(0)
    M, K, N = 256, 256, 1024
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    bias = rng.standard_normal((1, N)).astype(np.float32)
    AT = np.ascontiguousarray(A.T)

    C = nki.simulate_kernel(nki_matmul_bias_gelu, AT, B, bias)
    ref = _np_gelu(A @ B + bias).astype(np.float32)

    max_abs_err = float(np.max(np.abs(ref - C)))
    rel_err = max_abs_err / float(np.max(np.abs(ref)))
    print(f"[sim]    M,K,N = {M},{K},{N}  shape: {C.shape}")
    print(f"[sim]    max |ref - nki|: {max_abs_err:.3e}   rel: {rel_err:.3e}")
    assert np.allclose(ref, C, atol=1e-2, rtol=1e-2)
    print("[sim]    PASS")


def run_on_device():
    device = xm.xla_device()
    torch.manual_seed(0)
    M, K, N = 512, 512, 1024

    A = torch.randn((M, K), dtype=torch.float32, device=device)
    B = torch.randn((K, N), dtype=torch.float32, device=device)
    bias = torch.randn((1, N), dtype=torch.float32, device=device)
    AT = A.transpose(0, 1).contiguous()

    C = nki_matmul_bias_gelu(AT, B, bias)
    xm.mark_step()

    ref = _torch_gelu(A @ B + bias).cpu()
    got = C.cpu()
    max_abs_err = (ref - got).abs().max().item()
    rel_err = max_abs_err / ref.abs().max().item()
    print(f"[device] M,K,N = {M},{K},{N}  shape: {tuple(got.shape)}")
    print(f"[device] max |ref - nki|: {max_abs_err:.3e}   rel: {rel_err:.3e}")
    assert torch.allclose(ref, got, atol=1e-2, rtol=1e-2)
    print("[device] PASS")


def run_benchmark(n_sim=2, n_cpu=10, n_dev=20):
    print("=== Task 5: matmul + bias + GELU ===")
    rng = np.random.default_rng(0)
    M, K, N = 256, 256, 1024
    A_sim = rng.standard_normal((M, K)).astype(np.float32)
    B_sim = rng.standard_normal((K, N)).astype(np.float32)
    bias_sim = rng.standard_normal((1, N)).astype(np.float32)
    AT_sim = np.ascontiguousarray(A_sim.T)
    benchmark_sim(f"nki_matmul_bias_gelu (M,K,N={M},{K},{N})",
                  lambda: nki.simulate_kernel(nki_matmul_bias_gelu, AT_sim, B_sim, bias_sim),
                  n=n_sim)

    # ---- CPU baselines at device shape --------------------------------------
    M, K, N = 1024, 1024, 1024
    A_np = rng.standard_normal((M, K)).astype(np.float32)
    B_np = rng.standard_normal((K, N)).astype(np.float32)
    bias_np = rng.standard_normal((1, N)).astype(np.float32)
    A_cpu = torch.from_numpy(A_np)
    B_cpu = torch.from_numpy(B_np)
    bias_cpu = torch.from_numpy(bias_np)
    benchmark_cpu(f"torch  gelu(A@B + bias)  (M,K,N={M},{K},{N}) [cpu]",
                  lambda: _torch_gelu(A_cpu @ B_cpu + bias_cpu), n=n_cpu)

    # ---- Neuron -------------------------------------------------------------
    device = xm.xla_device()
    torch.manual_seed(0)
    A = torch.randn((M, K), dtype=torch.float32, device=device)
    B = torch.randn((K, N), dtype=torch.float32, device=device)
    bias = torch.randn((1, N), dtype=torch.float32, device=device)
    AT = A.transpose(0, 1).contiguous()

    benchmark_device(
        f"nki_matmul_bias_gelu (M,K,N={M},{K},{N})  vs  torch fused eqiv.",
        nki_fn=lambda: nki_matmul_bias_gelu(AT, B, bias),
        ref_fn=lambda: _torch_gelu(A @ B + bias),
        n=n_dev,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["device", "sim", "both", "bench"], default="both")
    a = p.parse_args()
    if a.mode in ("sim", "both"):
        run_in_simulator()
    if a.mode in ("device", "both"):
        run_on_device()
    if a.mode == "bench":
        run_benchmark()


if __name__ == "__main__":
    main()
