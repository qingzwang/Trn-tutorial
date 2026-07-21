"""Shared timing helper for the NKI tutorial.

Each task imports `benchmark_sim`, `benchmark_cpu`, and `benchmark_device`
from here so we don't duplicate the same 40 lines six times.

What each helper measures:

benchmark_sim(name, fn, *args, n=10)
    Runs the kernel through `nki.simulate_kernel` (numpy) `n` times after a
    single warmup call. Reports mean / median / min wall time in ms.
    Useful only for relative sim comparisons — this is Python + numpy,
    NOT hardware.

benchmark_cpu(name, fn, n=20)
    Runs a pure-CPU callable `n` times after warmup. Used to get a baseline
    for the same op (numpy or torch on CPU) so you can see the full ladder:
    CPU  ─→  Neuron/XLA  ─→  hand-written NKI.

benchmark_device(name, nki_fn, ref_fn, n=20)
    Runs the NKI kernel and a torch-XLA reference on the NeuronCore.
    - First call is timed on its own — it MAY include the neuron-cc compile
      step if the local NEFF cache is cold (`/var/tmp/neuron-compile-cache/`).
      Rerunning the same script hits the cache and this drops to steady-state.
    - Then `n` steady-state calls are timed for each of NKI and torch-XLA.
    - Speedup = torch_mean / nki_mean.

`fn`, `nki_fn`, and `ref_fn` are ZERO-ARG callables that close over the actual
tensors — that keeps this helper simple regardless of a kernel's signature.
"""

import time


def _stats(ts):
    s = sorted(ts)
    return {"mean": sum(ts) / len(ts), "median": s[len(ts) // 2], "min": min(ts)}


def benchmark_sim(name, fn, *args, n=10):
    """Time a NKI kernel via the numpy simulator."""
    fn(*args)  # single warmup — simulator caches nothing, but Python does
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    s = _stats(times)
    print(f"[bench-sim]  {name}  n={n}")
    print(f"    mean={s['mean']:8.2f} ms   "
          f"median={s['median']:8.2f} ms   min={s['min']:8.2f} ms")
    return s


def _touch_result(out):
    """Force actual materialization of a numpy array or torch CPU tensor.

    Even on CPU, torch dispatches into ATen / MKL kernels that can complete
    asynchronously across threads — a raw `torch.softmax(x)` may return
    before all threads have flushed, so the *next* call ends up racing with
    the previous one and per-call timing looks impossibly small.

    Reading a single element (`out[0,0].item()`) is NOT enough for torch:
    the scheduler can hand back a not-yet-populated view. Summing the whole
    thing to a python scalar forces every worker thread to finish AND
    forces the underlying storage to be materialized.
    """
    import torch as _torch
    if isinstance(out, _torch.Tensor):
        _ = out.sum().item()
    elif hasattr(out, "sum"):
        _ = float(out.sum())


def benchmark_cpu(name, fn, n=20):
    """Time a pure-CPU callable (numpy or torch on CPU).

    `fn` is a zero-arg callable that closes over CPU-side tensors and returns
    a numpy array or CPU torch.Tensor. This helper sums the result to a
    python scalar (`.sum().item()`) to force all threads to complete before
    stopping the clock. Without that sync torch under-reports by up to 10×
    because ATen kernels can return before their MKL threads flush. The
    sum adds ~0.02–0.05 ms of overhead — dwarfed by any real op.
    """
    for _ in range(3):  # extra warmups to let MKL settle
        _touch_result(fn())

    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        _touch_result(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    s = _stats(times)
    print(f"[bench-cpu]  {name}  n={n}")
    print(f"    mean={s['mean']:8.3f} ms  median={s['median']:8.3f} ms  "
          f"min={s['min']:8.3f} ms")
    return s


def benchmark_device(name, nki_fn, ref_fn, n=20):
    """Time an NKI kernel vs. a torch-XLA reference on a NeuronCore.

    `nki_fn` and `ref_fn` are zero-arg callables that each launch one call
    and return an XLA tensor. This helper handles the sync + timing loop.

    Important detail on why we materialize each result (`.cpu()`):
    torch-XLA is lazy — if you compute `A @ B` and discard it, the XLA
    compiler is free to dead-code-eliminate the whole graph. Then
    `torch_xla.sync()` finishes in ~0.1 ms regardless of shape and your
    "reference time" is meaningless. Pulling the result to CPU forces
    materialization. Both branches pay the same DMA-out cost, so the
    comparison remains fair — the *ratio* reflects on-device compute time.

    Reports:
      * first-call latency for both — may include Neuron compilation if the
        local NEFF cache is cold
      * steady-state mean/median/min across `n` runs
      * speedup (ref_mean / nki_mean) — > 1.0 means NKI is faster
      * an "estimated compile overhead" line, useful only on the very first
        run of a fresh kernel where the cache is empty
    """
    import torch_xla
    import torch_xla.core.xla_model as xm

    def sync():
        torch_xla.sync()
        xm.wait_device_ops()

    def timed_call(fn):
        t0 = time.perf_counter()
        out = fn()
        _ = out.cpu()   # force materialization
        sync()
        return (time.perf_counter() - t0) * 1000.0

    sync()

    # -------- first call (may include neuron-cc compile) ----------------------
    nki_first_ms = timed_call(nki_fn)
    ref_first_ms = timed_call(ref_fn)

    # -------- warmup: 2 more calls each to settle any first-run costs --------
    for _ in range(2):
        timed_call(nki_fn)
        timed_call(ref_fn)

    # -------- steady-state timing --------------------------------------------
    nki_times = [timed_call(nki_fn) for _ in range(n)]
    ref_times = [timed_call(ref_fn) for _ in range(n)]

    ns, rs = _stats(nki_times), _stats(ref_times)

    nki_compile_est = max(0.0, nki_first_ms - ns['mean'])
    ref_compile_est = max(0.0, ref_first_ms - rs['mean'])
    print(f"[bench-dev]  {name}")
    print(f"    compile / first-call latency (drops to ~0 on rerun, NEFF cached):")
    print(f"        NKI          first={nki_first_ms:9.2f} ms  "
          f"(≈ compile+exec, compile≈{nki_compile_est:.1f} ms)")
    print(f"        torch (XLA)  first={ref_first_ms:9.2f} ms  "
          f"(≈ compile+exec, compile≈{ref_compile_est:.1f} ms)")
    print(f"    steady-state execution time, n={n} runs each:")
    print(f"        NKI          mean={ns['mean']:8.3f} ms  "
          f"median={ns['median']:8.3f} ms  min={ns['min']:8.3f} ms")
    print(f"        torch (XLA)  mean={rs['mean']:8.3f} ms  "
          f"median={rs['median']:8.3f} ms  min={rs['min']:8.3f} ms")
    print(f"    speedup vs torch(XLA) = {rs['mean'] / ns['mean']:.2f}x  "
          f"(> 1.0 means NKI is faster)")
    return {
        "nki_first_ms": nki_first_ms, "ref_first_ms": ref_first_ms,
        "nki": ns, "ref": rs,
    }


def _import_from_parent():
    """Trick to let each task_N/ script `from bench_utils import ...`
    without an installable package. Not used inside this module — callers
    in the task folders prepend the parent directory to sys.path themselves.
    """
    return None
