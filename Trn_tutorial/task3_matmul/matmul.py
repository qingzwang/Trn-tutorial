"""
Task 3 — Matrix multiply on the NeuronCore Tensor Engine.

Compute C = A^T @ B  where A is passed as its transpose (AT).
  AT: (K, M)
  B : (K, N)
  C : (M, N) = AT.T @ B = A @ B    (if A were (M, K))

Why transpose A? The Tensor Engine's `nc_matmul` expects BOTH operand tiles
to have the contraction dim K on the partition axis. Handing A in as AT keeps
things simple: partitions of a_tile ARE the K dim, matching b_tile.

Memory flow this kernel uses:
    HBM --load--> SBUF (a_tile, b_tile)
    SBUF --nc_matmul--> PSUM (float32 accumulator on the Tensor Engine)
    PSUM --copy--> SBUF                          # PSUM can't be DMA'd directly
    SBUF --store--> HBM

Tile sizes on trn2 / trn1:
    TILE_K = 128 (partition dim, aka nl.tile_size.pmax)
    TILE_M = 128 (stationary free dim: nl.tile_size.gemm_stationary_fmax)
    TILE_N = 512 (moving     free dim: nl.tile_size.gemm_moving_fmax)

For pedagogical clarity this kernel assumes M % 128 == 0, K % 128 == 0,
N % 512 == 0. The bootcamp `writing_kernels_session.py` shows how to
handle ragged edges — see README for a pointer.
"""

import argparse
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
def nki_matmul(AT, B):
    """C = AT.T @ B, computed one output tile at a time on the Tensor Engine."""
    K, M = AT.shape
    K2, N = B.shape

    TILE_K = nl.tile_size.pmax                    # 128
    TILE_M = nl.tile_size.gemm_stationary_fmax    # 128
    TILE_N = nl.tile_size.gemm_moving_fmax        # 512

    assert K == K2, f"K mismatch: AT has K={K}, B has K={K2}"
    assert M % TILE_M == 0 and K % TILE_K == 0 and N % TILE_N == 0, (
        f"This kernel assumes clean tile sizes; got M={M}, K={K}, N={N}"
    )

    C = nl.ndarray((M, N), dtype=AT.dtype, buffer=nl.shared_hbm)

    # Two nested loops walk the output tiles; the inner K-loop accumulates the
    # dot product for one output tile.
    for i_m in nl.affine_range(M // TILE_M):
        for i_n in nl.affine_range(N // TILE_N):

            # PSUM is a small, wide, float32-only accumulator wired to the
            # Tensor Engine. We zero it once per output tile and then add the
            # partial matmuls across the K dimension into it.
            acc = nl.zeros((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)

            for i_k in nl.affine_range(K // TILE_K):
                a_tile = nl.load(
                    AT[i_k * TILE_K:(i_k + 1) * TILE_K,
                       i_m * TILE_M:(i_m + 1) * TILE_M]
                )
                b_tile = nl.load(
                    B[i_k * TILE_K:(i_k + 1) * TILE_K,
                      i_n * TILE_N:(i_n + 1) * TILE_N]
                )
                # nc_matmul(stationary, moving) returns a PSUM tile whose value
                # is `stationary.T @ moving`. The stationary tile is loaded
                # into the PE array once; the moving tile streams through it.
                # Because AT already has K on the partition axis, stationary.T
                # is A's slice — so this is exactly a partial A @ B.
                acc += nisa.nc_matmul(stationary=a_tile, moving=b_tile)

            # PSUM cannot be DMA'd back to HBM. `nl.copy` moves PSUM -> SBUF
            # and casts back to the input dtype in one shot.
            out_sbuf = nl.copy(acc, dtype=AT.dtype)

            nl.store(
                C[i_m * TILE_M:(i_m + 1) * TILE_M,
                  i_n * TILE_N:(i_n + 1) * TILE_N],
                out_sbuf,
            )

    return C


def run_in_simulator():
    """Simulator is fastest for iterating on correctness."""
    rng = np.random.default_rng(0)
    M, K, N = 256, 256, 1024   # 2 x M-tiles, 2 x K-tiles, 2 x N-tiles

    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    AT = np.ascontiguousarray(A.T)  # shape (K, M)

    C = nki.simulate_kernel(nki_matmul, AT, B)
    ref = A @ B

    max_abs_err = float(np.max(np.abs(ref - C)))
    rel_err = max_abs_err / float(np.max(np.abs(ref)))
    print(f"[sim]    M,K,N = {M},{K},{N}  shape: {C.shape}")
    print(f"[sim]    max |ref - nki|: {max_abs_err:.3e}   relative: {rel_err:.3e}")
    assert np.allclose(ref, C, atol=1e-3, rtol=1e-3)
    print("[sim]    PASS")


def run_on_device():
    """Run the same kernel on a NeuronCore."""
    device = xm.xla_device()
    torch.manual_seed(0)

    M, K, N = 512, 512, 1024
    A = torch.randn((M, K), dtype=torch.float32, device=device)
    B = torch.randn((K, N), dtype=torch.float32, device=device)
    AT = A.transpose(0, 1).contiguous()  # (K, M)

    C = nki_matmul(AT, B)
    xm.mark_step()

    ref = (A @ B).cpu()
    got = C.cpu()
    max_abs_err = (ref - got).abs().max().item()
    rel_err = max_abs_err / ref.abs().max().item()
    print(f"[device] M,K,N = {M},{K},{N}  shape: {tuple(got.shape)}")
    print(f"[device] max |ref - nki|: {max_abs_err:.3e}   relative: {rel_err:.3e}")
    assert torch.allclose(ref, got, atol=1e-2, rtol=1e-2)
    print("[device] PASS")


def run_benchmark(n_sim=3, n_cpu=10, n_dev=20):
    print("=== Task 3: matmul on Tensor Engine ===")
    rng = np.random.default_rng(0)
    M, K, N = 256, 256, 1024
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    AT = np.ascontiguousarray(A.T)
    benchmark_sim(f"nki_matmul (M,K,N={M},{K},{N})",
                  lambda: nki.simulate_kernel(nki_matmul, AT, B),
                  n=n_sim)

    # ---- CPU baselines at the device shape ---------------------------------
    M, K, N = 1024, 1024, 1024
    A_np = rng.standard_normal((M, K)).astype(np.float32)
    B_np = rng.standard_normal((K, N)).astype(np.float32)
    A_cpu = torch.from_numpy(A_np)
    B_cpu = torch.from_numpy(B_np)
    benchmark_cpu(f"numpy  A @ B  (M,K,N={M},{K},{N})", lambda: A_np @ B_np, n=n_cpu)
    benchmark_cpu(f"torch  A @ B  (M,K,N={M},{K},{N}) [cpu]",
                  lambda: A_cpu @ B_cpu, n=n_cpu)

    # ---- Neuron ------------------------------------------------------------
    device = xm.xla_device()
    torch.manual_seed(0)
    A = torch.randn((M, K), dtype=torch.float32, device=device)
    B = torch.randn((K, N), dtype=torch.float32, device=device)
    AT = A.transpose(0, 1).contiguous()

    benchmark_device(
        f"nki_matmul (M,K,N={M},{K},{N})  vs  torch A @ B",
        nki_fn=lambda: nki_matmul(AT, B),
        ref_fn=lambda: A @ B,
        n=n_dev,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["device", "sim", "both", "bench"], default="both")
    args = parser.parse_args()
    if args.mode in ("sim", "both"):
        run_in_simulator()
    if args.mode in ("device", "both"):
        run_on_device()
    if args.mode == "bench":
        run_benchmark()


if __name__ == "__main__":
    main()
