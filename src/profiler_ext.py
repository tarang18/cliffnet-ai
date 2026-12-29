"""Optional runtime profilers for multi-thread/GIL contention and C-extension vs Python bytecode attribution.

Uses pure Python stdlib (`threading`, `cProfile`, `pstats`, `time`). Only runs when explicitly requested via
CLI flags (`--profile-threads`, `--profile-native`) — never invoked during default offline static/GBDT inference.
"""

from __future__ import annotations

import cProfile
import pstats
import threading
import time
from typing import Any, Callable, Dict, List, Tuple


def profile_threads(
    fn: Callable[..., Any],
    args: Tuple[Any, ...] = (),
    *,
    n_threads: int = 4,
    repeats: int = 2,
) -> Dict[str, Any]:
    """Measures multi-thread wall time vs summed CPU thread time to diagnose GIL/lock contention."""
    n_threads = max(1, min(16, int(n_threads)))
    repeats = max(1, min(10, int(repeats)))

    # Single-thread baseline; auto-batch tiny functions so Windows thread_time_ns ticks measure real CPU work
    t0 = time.perf_counter_ns()
    fn(*args)
    raw_single_s = max((time.perf_counter_ns() - t0) * 1e-9, 1e-9)
    iters = max(1, min(5000, int(0.015 / raw_single_s))) if raw_single_s < 0.015 else 1
    if iters > 1:
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            fn(*args)
        single_s = max((time.perf_counter_ns() - t0) * 1e-9, 1e-9)
    else:
        single_s = raw_single_s

    ratios: List[float] = []
    wall_samples: List[float] = []
    cpu_samples: List[float] = []
    errors: List[str] = []

    for _ in range(repeats):
        barrier = threading.Barrier(n_threads)
        thread_cpu = [0.0] * n_threads

        def _worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                c0 = time.thread_time_ns()
                for _ in range(iters):
                    fn(*args)
                thread_cpu[idx] = (time.thread_time_ns() - c0) * 1e-9
            except Exception as exc:  # pragma: no cover - surfaced in report
                errors.append(f"thread-{idx}: {exc}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
        w0 = time.perf_counter_ns()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        wall_s = max((time.perf_counter_ns() - w0) * 1e-9, 1e-9)
        sum_cpu = sum(thread_cpu)
        parallelism = sum_cpu / wall_s
        ratios.append(parallelism)
        wall_samples.append(wall_s)
        cpu_samples.append(sum_cpu)

    avg_wall = sum(wall_samples) / len(wall_samples)
    avg_cpu = sum(cpu_samples) / len(cpu_samples)
    avg_par = sum(ratios) / len(ratios)
    efficiency = avg_par / float(n_threads)
    contention = max(0.0, min(1.0, 1.0 - efficiency))
    verdict = (
        "parallel_scaling" if efficiency >= 0.70 else (
            "moderate_contention" if efficiency >= 0.40 else "gil_or_lock_bound"
        )
    )
    return {
        "threads": n_threads,
        "repeats": repeats,
        "single_thread_ms": round(single_s * 1000.0, 3),
        "avg_wall_ms": round(avg_wall * 1000.0, 3),
        "avg_total_cpu_ms": round(avg_cpu * 1000.0, 3),
        "effective_parallelism": round(avg_par, 3),
        "scaling_efficiency": round(efficiency, 3),
        "contention_score": round(contention, 3),
        "verdict": verdict,
        "errors": errors,
    }


def profile_native_vs_python(fn: Callable[..., Any], *args: Any, top_k: int = 8, **kwargs: Any) -> Dict[str, Any]:
    """Splits execution time into Python bytecode vs built-in/C-extension calls using cProfile."""
    prof = cProfile.Profile()
    prof.enable()
    try:
        fn(*args, **kwargs)
    finally:
        prof.disable()

    stats = pstats.Stats(prof)
    py_time = 0.0
    native_time = 0.0
    native_calls: List[Dict[str, Any]] = []
    python_calls: List[Dict[str, Any]] = []

    for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in stats.stats.items():
        if "_lsprof" in funcname or funcname == "<built-in method builtins.eval>":
            continue
        is_native = filename == "~" or filename.startswith("<built-in") or filename.endswith((".pyd", ".so"))
        row = {
            "name": funcname,
            "file": filename,
            "line": int(lineno),
            "calls": int(nc),
            "self_ms": round(tt * 1000.0, 4),
            "cum_ms": round(ct * 1000.0, 4),
        }
        if is_native:
            native_time += tt
            native_calls.append(row)
        else:
            py_time += tt
            python_calls.append(row)

    total = max(py_time + native_time, 1e-12)
    native_share = native_time / total
    python_share = py_time / total
    native_calls.sort(key=lambda r: -r["self_ms"])
    python_calls.sort(key=lambda r: -r["self_ms"])

    note = (
        "Dominated by C/built-in calls — pure Python line counts may understate native cost."
        if native_share >= 0.55
        else "Dominated by Python bytecode — sys.monitoring line attribution is reliable."
    )
    return {
        "total_ms": round(total * 1000.0, 4),
        "python_ms": round(py_time * 1000.0, 4),
        "native_ms": round(native_time * 1000.0, 4),
        "python_share": round(python_share, 4),
        "native_share": round(native_share, 4),
        "top_native_calls": native_calls[:top_k],
        "top_python_calls": python_calls[:top_k],
        "note": note,
    }
