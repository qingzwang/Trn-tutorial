# Task 1 — Element-wise tensor add (one tile)

The smallest interesting NKI kernel: `c = a + b`, on two tensors that both fit
in a single tile. It's a "hello world" — the point is to see the NKI plumbing
(the decorator, the HBM allocation, the load / compute / store cycle) with as
little arithmetic as possible.

## What the kernel does

```python
@nki.jit
def nki_tensor_add_single_tile(a_tensor, b_tensor):
    c_tensor = nl.ndarray(a_tensor.shape, dtype=a_tensor.dtype, buffer=nl.shared_hbm)
    a = nl.load(a_tensor)   # HBM  → SBUF
    b = nl.load(b_tensor)   # HBM  → SBUF
    c = a + b               # elementwise add on the Vector engine
    nl.store(c_tensor, c)   # SBUF → HBM
    return c_tensor
```

Line-by-line:

| Line | Concept |
|------|---------|
| `@nki.jit` | Marks the function as an NKI kernel. At call time the tracer builds an IR, the Neuron compiler lowers it to a NEFF, and the runtime dispatches it to a NeuronCore. |
| `nl.ndarray(..., buffer=nl.shared_hbm)` | Allocates the *output* buffer in device DRAM. `shared_hbm` = host-visible after the kernel returns. |
| `nl.load(x)` | DMAs `x` from HBM into SBUF (on-chip scratchpad). Returns an in-SBUF *tile*. |
| `a + b` | Element-wise ops on tiles are just Python operators; they get lowered to Vector-engine instructions. |
| `nl.store(dst, src)` | DMA the SBUF tile back to HBM. |

### Why "one tile only"?

SBUF is organized as 128 physical partitions. An NKI tile's **first** dimension
is the partition axis, so it has to be `<= 128`. In this task we use 64 rows,
so a single tile is enough. Task 2 walks through what changes when the input
has more than 128 rows.

## How to run

```bash
source /opt/aws_neuronx_venv_pytorch_2_9/bin/activate
cd task1_tensor_add

# fast path: numpy simulator (no device needed, ~2 s)
python tensor_add.py --mode sim

# real hardware: compile + run on a NeuronCore (~30 s first time)
python tensor_add.py --mode device

# both
python tensor_add.py --mode both
```

## Expected output

```
Neuron NKI - Kernel call: nki_tensor_add_single_tile(a_tensor = Tensor(shape: (64, 512), dtype: float32), b_tensor = Tensor(shape: (64, 512), dtype: float32))
[sim]    output shape: (64, 512)  dtype: float32
[sim]    max |ref - nki|: 0.000e+00
[sim]    PASS
Compiler status PASS
[device] output shape: (64, 512)  dtype: torch.float32
[device] max |ref - nki|: 0.000e+00
[device] PASS
```

Zero absolute error is expected: the kernel does the same additions torch
would do, on the same fp32 inputs, in the same order.

## Common gotchas

* **`nl.load` returns a tile, not a torch tensor.** You can't `.cpu()` it or
  index it with fancy indexing — inside the kernel it's a symbolic buffer.
* **Rows > 128 → compilation error.** The compiler will complain that the
  partition axis exceeds `pmax=128`. That's the cue to tile — see Task 2.
* **The `torch-xla` warnings about `xm.xla_device` / `xm.mark_step` being
  deprecated are benign** on the current SDK; they don't affect correctness.
