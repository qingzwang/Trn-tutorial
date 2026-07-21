"""
Task 6 — Mini flash-attention forward pass.

Standard attention materializes the full (seq_q, seq_kv) score matrix in HBM.
Flash-attention doesn't: it walks the K,V dimension in blocks and keeps a
running softmax state (max `m`, normalizer `l`, output `O`) entirely in SBUF.
The intermediate scores never leave the chip.

Recurrence, per Q-block:
  For each KV block j:
      S_j   = softmax_scale * Q_blk^T @ K_j                # (B_q, B_kv)
      m_new = max(m_prev, rowmax(S_j))                     # (B_q, 1)
      alpha = exp(m_prev - m_new)                          # (B_q, 1)
      P_j   = exp(S_j - m_new)                             # (B_q, B_kv)
      l_new = alpha * l_prev + rowsum(P_j)
      O_new = alpha * O_prev + P_j @ V_j
  After the last block: O_final = O_new / l_new

The trick is that `alpha` corrects the old partial results as soon as we see a
new global max. `l` and `O` grow by exactly the contribution of one KV block
per iteration, so we never need to see all scores at once.

Layout choices (fixed at 128 for pedagogical simplicity):
  Q: (d_head=128, seq_q)    — d_head on partition axis (nc_matmul stationary)
  K: (d_head=128, seq_kv)   — d_head on partition axis (nc_matmul moving)
  V: (seq_kv, d_head=128)   — chunked into 128-partition tiles
  O: (seq_q, d_head)        — natural output layout

Block sizes:
  B_q  = 128  (q rows processed per outer iteration)
  B_kv = 128  (kv columns processed per inner iteration)

Every seq_q // 128 outer iteration processes ONE Q block against ALL KV
blocks, doing the online-softmax update above. It's ~60 lines of NKI.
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
def flash_attn_fwd(Q, K, V, softmax_scale):
    d, seq_q = Q.shape
    d2, seq_kv = K.shape
    seq_kv2, d3 = V.shape
    assert d == d2 == d3 == 128, "This mini version fixes d_head at 128."
    assert seq_kv == seq_kv2

    B_q  = 128
    B_kv = 128
    assert seq_q  % B_q  == 0
    assert seq_kv % B_kv == 0

    O = nl.ndarray((seq_q, d), dtype=Q.dtype, buffer=nl.shared_hbm)

    # Softmax "identity" for the running max: any real score beats -inf.
    NEG_INF = -1.0e30

    for q_i in nl.affine_range(seq_q // B_q):
        # Load one Q block: (d partitions, B_q free). Stays in SBUF the whole
        # time this outer iteration runs.
        Q_blk = nl.load(Q[:, q_i * B_q:(q_i + 1) * B_q])

        # Running softmax state. B_q on the partition axis so per-row scalars
        # broadcast cleanly against the (B_q, B_kv) score tile.
        m_i = nl.full((B_q, 1), NEG_INF, dtype=nl.float32, buffer=nl.sbuf)
        l_i = nl.zeros((B_q, 1), dtype=nl.float32, buffer=nl.sbuf)
        O_i = nl.zeros((B_q, d),  dtype=nl.float32, buffer=nl.sbuf)

        # `sequential_range` is required because `m_i`, `l_i`, `O_i` carry
        # state across iterations — the compiler must NOT reorder or pipeline
        # the KV loop.
        for kv_i in nl.sequential_range(seq_kv // B_kv):
            K_blk = nl.load(K[:, kv_i * B_kv:(kv_i + 1) * B_kv])
            V_blk = nl.load(V[kv_i * B_kv:(kv_i + 1) * B_kv, :])

            # --- S = scale * Q_blk^T @ K_blk ---
            S_psum = nl.zeros((B_q, B_kv), dtype=nl.float32, buffer=nl.psum)
            S_psum += nisa.nc_matmul(stationary=Q_blk, moving=K_blk)
            S = nl.copy(S_psum, dtype=nl.float32)
            S_scaled = nl.multiply(S, softmax_scale)

            # --- Online softmax update ---
            m_new_local = nl.max(S_scaled, axis=1, keepdims=True)   # (B_q, 1)
            m_new       = nl.maximum(m_i, m_new_local)              # (B_q, 1)
            alpha       = nl.exp(nl.subtract(m_i, m_new))           # correction factor
            P           = nl.exp(nl.subtract(S_scaled, m_new))      # (B_q, B_kv)
            rowsum_P    = nl.sum(P, axis=1, keepdims=True)          # (B_q, 1)

            # Update running normalizer and max IN PLACE. The `[...] =` form is
            # required — a plain `l_i = ...` would create a fresh tile with no
            # cross-iteration meaning.
            l_i[...] = nl.add(nl.multiply(alpha, l_i), rowsum_P)
            m_i[...] = m_new

            # --- PV: we need (B_q, d) = P @ V. nc_matmul computes
            #     stationary.T @ moving, so pass P^T as stationary.
            P_t_psum = nl.transpose(P)                    # (B_kv, B_q) on PSUM
            P_t      = nl.copy(P_t_psum, dtype=nl.float32)

            PV_psum  = nl.zeros((B_q, d), dtype=nl.float32, buffer=nl.psum)
            PV_psum += nisa.nc_matmul(stationary=P_t, moving=V_blk)
            PV       = nl.copy(PV_psum, dtype=nl.float32)

            # --- Rescale old O and accumulate new contribution ---
            O_i[...] = nl.add(nl.multiply(alpha, O_i), PV)

        # After all KV blocks: divide by the final normalizer.
        O_out = nl.divide(O_i, l_i)
        nl.store(O[q_i * B_q:(q_i + 1) * B_q, :], O_out)

    return O


def _reference_numpy(Q, K, V, scale):
    """Plain numpy softmax attention, for comparison."""
    S = (Q.T @ K) * scale                             # (seq_q, seq_kv)
    m = S.max(axis=1, keepdims=True)
    P = np.exp(S - m)
    P = P / P.sum(axis=1, keepdims=True)
    return P @ V                                       # (seq_q, d)


def run_in_simulator():
    rng = np.random.default_rng(0)
    d, seq_q, seq_kv = 128, 256, 256
    Q = (rng.standard_normal((d, seq_q)) * 0.5).astype(np.float32)
    K = (rng.standard_normal((d, seq_kv)) * 0.5).astype(np.float32)
    V = (rng.standard_normal((seq_kv, d)) * 0.5).astype(np.float32)
    scale = np.float32(1.0 / math.sqrt(d))

    O   = nki.simulate_kernel(flash_attn_fwd, Q, K, V, scale)
    ref = _reference_numpy(Q, K, V, scale)

    err = float(np.max(np.abs(ref - O)))
    rel = err / float(np.max(np.abs(ref)))
    print(f"[sim]    d,seq_q,seq_kv = {d},{seq_q},{seq_kv}  shape: {O.shape}")
    print(f"[sim]    max |ref - nki|: {err:.3e}   rel: {rel:.3e}")
    assert np.allclose(ref, O, atol=1e-4, rtol=1e-4)
    print("[sim]    PASS")


def run_on_device():
    device = xm.xla_device()
    torch.manual_seed(0)
    d, seq_q, seq_kv = 128, 512, 512
    Q = torch.randn((d, seq_q),  dtype=torch.float32, device=device) * 0.5
    K = torch.randn((d, seq_kv), dtype=torch.float32, device=device) * 0.5
    V = torch.randn((seq_kv, d), dtype=torch.float32, device=device) * 0.5
    scale = 1.0 / math.sqrt(d)

    O = flash_attn_fwd(Q, K, V, scale)
    xm.mark_step()

    S   = (Q.T @ K) * scale
    ref = (torch.softmax(S, dim=-1) @ V).cpu()
    got = O.cpu()

    err = (ref - got).abs().max().item()
    rel = err / ref.abs().max().item()
    print(f"[device] d,seq_q,seq_kv = {d},{seq_q},{seq_kv}  shape: {tuple(got.shape)}")
    print(f"[device] max |ref - nki|: {err:.3e}   rel: {rel:.3e}")
    assert torch.allclose(ref, got, atol=1e-4, rtol=1e-4)
    print("[device] PASS")


def run_benchmark(n_sim=2, n_cpu=8, n_dev=10):
    print("=== Task 6: mini flash-attention forward ===")
    rng = np.random.default_rng(0)
    d, seq_q, seq_kv = 128, 256, 256
    Q_sim = (rng.standard_normal((d, seq_q)) * 0.5).astype(np.float32)
    K_sim = (rng.standard_normal((d, seq_kv)) * 0.5).astype(np.float32)
    V_sim = (rng.standard_normal((seq_kv, d)) * 0.5).astype(np.float32)
    scale_sim = np.float32(1.0 / math.sqrt(d))
    benchmark_sim(f"flash_attn_fwd (d,sq,skv={d},{seq_q},{seq_kv})",
                  lambda: nki.simulate_kernel(flash_attn_fwd, Q_sim, K_sim, V_sim, scale_sim),
                  n=n_sim)

    # ---- CPU baseline at device shape ---------------------------------------
    d, seq_q, seq_kv = 128, 1024, 1024
    Q_cpu = torch.randn((d, seq_q),  dtype=torch.float32) * 0.5
    K_cpu = torch.randn((d, seq_kv), dtype=torch.float32) * 0.5
    V_cpu = torch.randn((seq_kv, d), dtype=torch.float32) * 0.5
    scale = 1.0 / math.sqrt(d)

    def _cpu_attn():
        S = (Q_cpu.T @ K_cpu) * scale
        return torch.softmax(S, dim=-1) @ V_cpu

    benchmark_cpu(f"torch  softmax(Q^TK)V  (d,sq,skv={d},{seq_q},{seq_kv}) [cpu]",
                  _cpu_attn, n=n_cpu)

    # ---- Neuron -------------------------------------------------------------
    device = xm.xla_device()
    torch.manual_seed(0)
    Q = torch.randn((d, seq_q),  dtype=torch.float32, device=device) * 0.5
    K = torch.randn((d, seq_kv), dtype=torch.float32, device=device) * 0.5
    V = torch.randn((seq_kv, d), dtype=torch.float32, device=device) * 0.5

    def _torch_attn():
        S = (Q.T @ K) * scale
        return torch.softmax(S, dim=-1) @ V

    benchmark_device(
        f"flash_attn_fwd (d,sq,skv={d},{seq_q},{seq_kv})  vs  torch softmax(Q^TK)V",
        nki_fn=lambda: flash_attn_fwd(Q, K, V, scale),
        ref_fn=_torch_attn,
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
