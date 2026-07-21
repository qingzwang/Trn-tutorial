# Task 6 — Mini flash-attention forward pass

The most substantial kernel in this tutorial. Standard attention needs an
`(seq_q, seq_kv)` scratch matrix in HBM; **flash-attention** avoids it by
walking the KV dimension in blocks and maintaining a running softmax state
entirely in SBUF. The intermediate score matrix is never written out.

If you understand Task 4 (softmax with `max` + `sum` reductions) and Task 3
(`nc_matmul` with PSUM accumulation), Task 6 is the two combined, plus one
clever trick — the **online softmax rescale**.

## The math, in one place

Given `Q` (d, seq_q), `K` (d, seq_kv), `V` (seq_kv, d), and a scale s = 1/√d:

```
S      = s · Qᵀ K                      shape (seq_q, seq_kv)
P      = softmax(S, axis=kv)
O      = P V                           shape (seq_q, d)
```

Flash-attention rewrites this as a per-Q-block recurrence over KV blocks:

```
Initialise per-Q-block:  m_prev = -∞,  l_prev = 0,  O_prev = 0
For each KV block j:
    S_j    = s · Q_blkᵀ K_j
    m_new  = max(m_prev, rowmax(S_j))
    α      = exp(m_prev − m_new)          # correction for the old numerator/denom
    P_j    = exp(S_j − m_new)
    l_new  = α · l_prev + rowsum(P_j)     # running normalizer
    O_new  = α · O_prev + P_j V_j         # running unnormalized output
Finally:   O_final = O_new / l_new
```

Two invariants make the algorithm correct:
1. `O_prev` is always the unnormalized softmax output *as if the current
   running max were the global max*. Whenever the global max grows, we
   multiply by `α = exp(m_prev - m_new)` to bring it in line with the new
   max — exactly the same correction as the standard "subtract max" trick,
   just applied incrementally.
2. `l_prev` is the running denominator kept in sync with `O_prev`.

## Data layout (fixed at 128 for simplicity)

| Tensor | Shape          | Why this layout                                 |
|--------|----------------|-------------------------------------------------|
| Q      | (128, seq_q)   | d_head on partition → matches nc_matmul input   |
| K      | (128, seq_kv)  | same                                            |
| V      | (seq_kv, 128)  | seq_kv chunks map naturally onto 128 partitions |
| O      | (seq_q, 128)   | natural output layout                           |

Block sizes are hard-coded to 128 for both Q and KV — one block fits in
exactly one SBUF tile, so we can focus on the algorithm rather than a fourth
level of tiling.

## What's new — the two NKI concepts

### 1. `nl.sequential_range` — mandatory when state crosses iterations

`nl.affine_range` promises the compiler that iterations are independent, so
it may reorder or pipeline them. In this kernel `m_i`, `l_i`, `O_i` are
threaded across all KV iterations — **iteration order matters**. Use
`nl.sequential_range` for the KV loop:

```python
for kv_i in nl.sequential_range(seq_kv // B_kv):
    ...
```

Try changing it to `affine_range` and you'll get:
```
SyntaxError: Unexpected output dependencies, missing indices in the dst access: kv_i
```

### 2. In-place tile update with `[...] =`

`l_i = nl.add(...)` in the KV loop wouldn't do what you want — it would
create a fresh tile with no relation to the previous one. The correct form
is:

```python
l_i[...] = nl.add(nl.multiply(alpha, l_i), rowsum_P)
m_i[...] = m_new
O_i[...] = nl.add(nl.multiply(alpha, O_i), PV)
```

`x[...] = expr` writes into the existing SBUF allocation, so the "same"
tile carries state to the next iteration.

## The kernel (skeleton)

```python
for q_i in nl.affine_range(seq_q // B_q):
    Q_blk = nl.load(Q[:, q_i*B_q:(q_i+1)*B_q])            # (128, B_q)

    m_i = nl.full((B_q, 1), -1e30, dtype=nl.float32, buffer=nl.sbuf)
    l_i = nl.zeros((B_q, 1), dtype=nl.float32, buffer=nl.sbuf)
    O_i = nl.zeros((B_q, d),  dtype=nl.float32, buffer=nl.sbuf)

    for kv_i in nl.sequential_range(seq_kv // B_kv):
        K_blk = nl.load(K[:, kv_i*B_kv:(kv_i+1)*B_kv])
        V_blk = nl.load(V[kv_i*B_kv:(kv_i+1)*B_kv, :])

        # S = scale * Q^T K
        S_psum = nl.zeros((B_q, B_kv), dtype=nl.float32, buffer=nl.psum)
        S_psum += nisa.nc_matmul(stationary=Q_blk, moving=K_blk)
        S = nl.copy(S_psum, dtype=nl.float32)
        S_scaled = nl.multiply(S, softmax_scale)

        # Online softmax
        m_new  = nl.maximum(m_i, nl.max(S_scaled, axis=1, keepdims=True))
        alpha  = nl.exp(nl.subtract(m_i, m_new))
        P      = nl.exp(nl.subtract(S_scaled, m_new))

        l_i[...] = nl.add(nl.multiply(alpha, l_i), nl.sum(P, axis=1, keepdims=True))
        m_i[...] = m_new

        # PV via nc_matmul: pass P^T as stationary so we get (B_q, d)
        P_t = nl.copy(nl.transpose(P), dtype=nl.float32)
        PV_psum = nl.zeros((B_q, d), dtype=nl.float32, buffer=nl.psum)
        PV_psum += nisa.nc_matmul(stationary=P_t, moving=V_blk)
        PV = nl.copy(PV_psum, dtype=nl.float32)

        O_i[...] = nl.add(nl.multiply(alpha, O_i), PV)

    nl.store(O[q_i*B_q:(q_i+1)*B_q, :], nl.divide(O_i, l_i))
```

## How to run

```bash
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
cd task6_flash_attention
python flash_attention.py --mode sim
python flash_attention.py --mode device
python flash_attention.py --mode both
```

## Expected output

```
[sim]    d,seq_q,seq_kv = 128,256,256  shape: (256, 128)
[sim]    max |ref - nki|: 9.686e-08   rel: 8.392e-07
[sim]    PASS
[device] d,seq_q,seq_kv = 128,512,512  shape: (512, 128)
[device] max |ref - nki|: 7.860e-07   rel: 7.771e-06
[device] PASS
```

## Why "mini"

This is deliberately the smallest thing worthy of the name flash-attention.
The bootcamp's `attention-tutorial/attention_kernels.py` walks through nine
progressively better versions (`attn_fwd_v1` … `attn_fwd_v10`) that add:

* **Larger d_head** (this task hard-codes 128).
* **Larger KV blocks** (512 or bigger) via multi-block PSUM tiles and V
  pre-transposition; halves the number of `nc_matmul` calls.
* **Causal masking** — skip S entries where kv_idx > q_idx.
* **bfloat16 inputs with fp32 accumulator** — 2× throughput on the Tensor
  Engine.
* **PSUM double-buffering** — overlap the next KV block's matmul with the
  current block's softmax.
* **Multi-head layout** — batch the outer dim.

Each version is a bounded, hackable next step; the mini kernel here is a
solid launchpad.

## Common pitfalls

* **Forgetting `sequential_range` on the KV loop.** Compiler errors are
  loud (see above).
* **Forgetting `[...] =` on the running state.** No error, just silently
  wrong output — every iteration overwrites a fresh tile.
* **Using `nl.matmul` directly.** It emits an extra transpose to align
  with the Tensor Engine. `nisa.nc_matmul(stationary, moving)` is what you
  want when you can control the layout yourself.
* **fp32 numerics.** With bf16 inputs the relative error is closer to
  `1e-3`; that's a property of bf16, not a bug.
