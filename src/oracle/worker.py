"""Isolated probe worker using Python >=3.12 sys.monitoring LINE events + tracemalloc snapshots.

Every measurement is strictly keyed by (file, lineno, function, code_obj_id) — never lineno alone.
"""

from __future__ import annotations

import bisect
import builtins
import collections
import copy
import functools
import heapq
import itertools
import json
import math
import operator
import statistics
import string
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

from .generators import build_call_args

TARGET_FILE = "<oracle_target>"
_ALLOWED_MODULES = {
    "math": math, "collections": collections, "functools": functools,
    "heapq": heapq, "bisect": bisect, "itertools": itertools,
    "statistics": statistics, "operator": operator, "string": string, "copy": copy,
}
_SAFE_NAMES = [
    "abs", "all", "any", "bool", "bytes", "bytearray", "callable", "chr", "complex",
    "dict", "divmod", "enumerate", "filter", "float", "frozenset", "getattr", "hasattr",
    "hash", "hex", "int", "isinstance", "issubclass", "iter", "len", "list", "map",
    "max", "min", "next", "oct", "ord", "pow", "range", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "type", "zip",
    "ValueError", "TypeError", "IndexError", "KeyError", "ZeroDivisionError",
    "StopIteration", "RuntimeError", "ArithmeticError", "AssertionError", "Exception",
]
_SAFE_BUILTINS = {k: getattr(builtins, k) for k in _SAFE_NAMES if hasattr(builtins, k)}
_SAFE_BUILTINS["__import__"] = lambda name, *a, **kw: _ALLOWED_MODULES.get(name) or (
    _ for _ in ()
).throw(ImportError(f"Blocked import: {name}"))

if not hasattr(sys, "monitoring"):
    raise RuntimeError(f"Python >= 3.12 required for sys.monitoring; got {sys.version}")


def _compile_target(source: str, func_name: str):
    env: Dict[str, Any] = {
        "__builtins__": _SAFE_BUILTINS,
        **_ALLOWED_MODULES,
        "deque": collections.deque,
        "defaultdict": collections.defaultdict,
        "Counter": collections.Counter,
        "OrderedDict": collections.OrderedDict,
        "lru_cache": functools.lru_cache,
        "cache": getattr(functools, "cache", functools.lru_cache),
        "reduce": functools.reduce,
        "heappush": heapq.heappush,
        "heappop": heapq.heappop,
        "heapify": heapq.heapify,
        "bisect_left": bisect.bisect_left,
        "bisect_right": bisect.bisect_right,
        "accumulate": itertools.accumulate,
        "permutations": itertools.permutations,
        "combinations": itertools.combinations,
        "product": itertools.product,
        "chain": itertools.chain,
        "islice": itertools.islice,
        "groupby": itertools.groupby,
        "deepcopy": copy.deepcopy,
    }
    code_obj = compile(source, TARGET_FILE, "exec")
    exec(code_obj, env, env)
    fn = env.get(func_name)
    if not callable(fn):
        raise ValueError(f"Callable `{func_name}` not found.")
    return fn


def _key_str(filename: str, lineno: int, func: str, code_id: int) -> str:
    return f"{filename}|{lineno}|{func}|{code_id}"


def _probe_single_call(fn, args: List[Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    # 1. Exact per-line execution counts via sys.monitoring LINE events keyed by (file, lineno, func, code_obj)
    line_counts: Dict[str, int] = {}
    tool_id = None
    for cid in (sys.monitoring.PROFILER_ID, sys.monitoring.COVERAGE_ID, 3, 4):
        try:
            sys.monitoring.use_tool_id(cid, "cliffnet_v4_oracle")
            tool_id = cid
            break
        except ValueError:
            continue
    if tool_id is None:
        raise RuntimeError("No free sys.monitoring tool_id available.")

    # Cache code_obj -> (filename, qualname, stable_int_id)
    code_ids: Dict[int, int] = {}

    def _on_line(code, lineno):
        if code.co_filename == TARGET_FILE:
            cid = id(code)
            sid = code_ids.get(cid)
            if sid is None:
                sid = len(code_ids)
                code_ids[cid] = sid
            k = _key_str(TARGET_FILE, lineno, code.co_name, sid)
            line_counts[k] = line_counts.get(k, 0) + 1
        return None

    def _on_jump(code, instruction_offset, destination_offset):
        # PEP 709 inlined comprehensions stay on the same lineno, so LINE fires once; JUMP fires every iteration!
        if code.co_filename == TARGET_FILE and destination_offset <= instruction_offset:
            cid = id(code)
            sid = code_ids.get(cid)
            if sid is None:
                sid = len(code_ids)
                code_ids[cid] = sid
            lineno = code.co_firstlineno
            for start, end, ln in code.co_lines():
                if start <= instruction_offset < end and ln is not None:
                    lineno = ln
                    break
            k = _key_str(TARGET_FILE, lineno, code.co_name, sid)
            line_counts[k] = line_counts.get(k, 0) + 1
        return None

    t0 = time.perf_counter_ns()
    try:
        ev_mask = sys.monitoring.events.LINE | sys.monitoring.events.JUMP
        sys.monitoring.register_callback(tool_id, sys.monitoring.events.LINE, _on_line)
        sys.monitoring.register_callback(tool_id, sys.monitoring.events.JUMP, _on_jump)
        sys.monitoring.set_events(tool_id, ev_mask)
        _ = fn(*args, **kwargs)
    finally:
        sys.monitoring.set_events(tool_id, 0)
        sys.monitoring.register_callback(tool_id, sys.monitoring.events.LINE, None)
        sys.monitoring.register_callback(tool_id, sys.monitoring.events.JUMP, None)
        sys.monitoring.free_tool_id(tool_id)
    wall_mon_s = max((time.perf_counter_ns() - t0) / 1e9, 1e-9)

    # 2. Exact per-line peak memory deltas via tracemalloc snapshot diff (separate pass so counts stay clean)
    line_mem: Dict[str, int] = {}
    peak_bytes = 0
    if wall_mon_s < 0.45:
        args_mem = copy.deepcopy(args)
        kwargs_mem = copy.deepcopy(kwargs)
        tracemalloc.start(1)
        try:
            snap0 = tracemalloc.take_snapshot()
            res_holder = fn(*args_mem, **kwargs_mem)
            _, peak_bytes = tracemalloc.get_traced_memory()
            snap1 = tracemalloc.take_snapshot()
            for stat in snap1.compare_to(snap0, "lineno"):
                fr = stat.traceback[0] if stat.traceback else None
                if fr is not None and fr.filename == TARGET_FILE:
                    delta = max(0, int(stat.size_diff))
                    if delta > 0:
                        k = _key_str(TARGET_FILE, fr.lineno, "<mem>", 0)
                        line_mem[k] = line_mem.get(k, 0) + delta
            for stat in snap1.statistics("lineno"):
                fr = stat.traceback[0] if stat.traceback else None
                if fr is not None and fr.filename == TARGET_FILE:
                    k = _key_str(TARGET_FILE, fr.lineno, "<mem>", 0)
                    line_mem[k] = max(line_mem.get(k, 0), int(stat.size))
            del res_holder
        finally:
            tracemalloc.stop()

    return {
        "wall_mon_s": wall_mon_s,
        "total_ops": int(sum(line_counts.values())),
        "peak_bytes": int(max(peak_bytes, 0)),
        "line_counts": line_counts,
        "line_mem": line_mem,
    }


def _run_strategy(fn, input_spec, schedule, strategy: str, seed: int, call_cap_s: float, mem_cap_bytes: int, growth_exp: float) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    aborted_reason = None
    prev_wall = None
    prev_ops = None
    prev_n = None
    if schedule:
        try:
            w_n = int(schedule[0][0])
            w_m = int(schedule[0][1]) if len(schedule[0]) > 1 and schedule[0][1] is not None else None
            wa, wkw = build_call_args(input_spec, w_n, w_m, strategy, seed)
            _ = _probe_single_call(fn, wa, wkw)
        except Exception:
            pass

    for idx, pair in enumerate(schedule):
        n = int(pair[0])
        m = int(pair[1]) if len(pair) > 1 and pair[1] is not None else None
        if prev_n is not None and n > prev_n:
            ratio = n / prev_n
            if prev_wall is not None and prev_wall > 0.03 and prev_wall * (ratio ** growth_exp) > call_cap_s * 1.6:
                aborted_reason = f"early_abort_time_n={n}"
                break
            if prev_ops is not None and prev_ops > 250_000 and prev_ops * (ratio ** growth_exp) > 8_000_000:
                aborted_reason = f"early_abort_ops_n={n}"
                break
        args, kwargs = build_call_args(input_spec, n, m, strategy, seed + idx * 19)
        try:
            meas = _probe_single_call(fn, args, kwargs)
        except (MemoryError, RecursionError) as exc:
            aborted_reason = f"{type(exc).__name__}_n={n}"
            break
        except Exception as exc:
            return {"ok": False, "strategy": strategy, "error": f"{type(exc).__name__}: {str(exc)[:120]}", "points": points}
        meas["n"] = n
        meas["m"] = m
        points.append(meas)
        prev_wall = meas["wall_mon_s"]
        prev_ops = meas["total_ops"]
        prev_n = n
        if meas["wall_mon_s"] > call_cap_s:
            aborted_reason = f"wall_cap_n={n}"
            break
        if meas["peak_bytes"] > mem_cap_bytes:
            aborted_reason = f"mem_cap_n={n}"
            break
    return {"ok": True, "strategy": strategy, "points": points, "aborted_reason": aborted_reason}


def main() -> None:
    req = json.loads(sys.stdin.read())
    fn = _compile_target(req["source"], req["func_name"])
    input_spec = req["input_spec"]
    schedule = req["schedule"]
    call_cap_s = float(req.get("call_timeout_s", 0.6))
    mem_cap_bytes = int(req.get("memory_cap_mb", 128)) * 1024 * 1024
    growth_exp = float(req.get("early_abort_growth_ratio", 2.2))

    if req.get("batch"):
        # Execute K repeats x strategies inside one isolated function subprocess
        repeats_k = int(req.get("repeats_k", 3))
        strategies = req["strategies"]
        base_seed = int(req.get("seed", 42))
        all_reps = []
        for r in range(repeats_k):
            rep_res = []
            for si, strat in enumerate(strategies):
                rep_res.append(_run_strategy(fn, input_spec, schedule, strat, base_seed + r * 1009 + si * 73, call_cap_s, mem_cap_bytes, growth_exp))
            all_reps.append(rep_res)
        sys.stdout.write(json.dumps({"ok": True, "repeats": all_reps}))
        return

    res = _run_strategy(fn, input_spec, schedule, req["strategy"], int(req.get("seed", 42)), call_cap_s, mem_cap_bytes, growth_exp)
    sys.stdout.write(json.dumps(res))


if __name__ == "__main__":
    main()
