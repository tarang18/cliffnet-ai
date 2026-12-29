"""Oracle harness (oracle-v2.0.0): fits PER LINE first (sys.monitoring + tracemalloc),
aggregates to function, ensembles worst-case across 6 strategies, repeats K times for stability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import ORACLE_VERSION
from .generators import STRATEGIES, build_schedule
from .nnls import fit_basis_nnls, select_class_nnls
from .sandbox import run_batch_subprocess, run_worker_subprocess
from ..schema import CLASS_RANK, eval_basis


def _parse_key(key: str) -> Tuple[str, int, str, int]:
    parts = key.split("|")
    return parts[0], int(parts[1]), parts[2], int(parts[3])


def _fit_strategy_per_line(pts: List[Dict[str, Any]], has_m: bool) -> Dict[str, Any]:
    """Fits NNLS PER LINE (keyed by file|lineno|func|code_obj) first, then aggregates to function."""
    ns = [float(p["n"]) for p in pts]
    ms = [float(p["m"]) for p in pts] if has_m and all(p.get("m") is not None for p in pts) else None
    max_n_i = int(np.argmax(ns))

    # --- TIME: sys.monitoring LINE counts per (file, lineno, func, code_obj) ---
    time_keys = sorted({k for p in pts for k in p.get("line_counts", {}).keys()})
    time_lines: List[Dict[str, Any]] = []
    tot_max_ops = 0.0
    for k in time_keys:
        _, ln, fn_n, _ = _parse_key(k)
        ys = [float(p.get("line_counts", {}).get(k, 0)) for p in pts]
        if max(ys) <= 0:
            continue
        fit = select_class_nnls(ns, ys, ms=ms, has_secondary=has_m)
        mx = float(ys[max_n_i])
        tot_max_ops += mx
        time_lines.append({
            "key": k,
            "lineno": ln,
            "func": fn_n,
            "resource": "time",
            "class": fit["class"],
            "coef": float(fit["coef"]),
            "r2": float(fit["r2"]),
            "counts": [int(round(v)) for v in ys],
            "obs_max": mx,
        })

    # Aggregate time class from lines carrying >=5% of max ops (fallback to total line sum)
    tot_ops_series = [float(p.get("total_ops", 0)) for p in pts]
    tot_t_fit = select_class_nnls(ns, tot_ops_series, ms=ms, has_secondary=has_m, abs_flat_floor=3.0)
    sig_time = [ln for ln in time_lines if tot_max_ops > 0 and (ln["obs_max"] / tot_max_ops) >= 0.05]
    if sig_time:
        # Highest-rank significant line dominates asymptotic growth!
        dom_t = sorted(sig_time, key=lambda d: (-CLASS_RANK[d["class"]], -d["obs_max"]))[0]
        agg_time_class = dom_t["class"]
        t_refit = fit_basis_nnls(ns, tot_ops_series, agg_time_class, ms=ms)
        if t_refit["r2"] < 0.70 and tot_t_fit["r2"] >= 0.85:
            agg_time_class = tot_t_fit["class"]
            t_refit = tot_t_fit
    else:
        agg_time_class = tot_t_fit["class"]
        t_refit = tot_t_fit

    # Compute exact time shares under winning class
    t_basis_max = eval_basis(agg_time_class, ns[max_n_i], ms[max_n_i] if ms else None)
    denom_t = sum(ln["obs_max"] for ln in time_lines) or 1.0
    for ln in time_lines:
        ln["share"] = round(max(0.0, min(1.0, ln["obs_max"] / denom_t)), 4)

    # --- SPACE: tracemalloc snapshot deltas per lineno ---
    mem_keys = sorted({k for p in pts for k in p.get("line_mem", {}).keys()})
    mem_lines: List[Dict[str, Any]] = []
    tot_max_mem = 0.0
    for k in mem_keys:
        _, ln, _, _ = _parse_key(k)
        ys = [float(p.get("line_mem", {}).get(k, 0)) for p in pts]
        if max(ys) <= 0:
            continue
        fit = select_class_nnls(ns, ys, ms=ms, has_secondary=has_m, abs_flat_floor=512.0, simplicity_weight=0.065)
        mx = float(ys[max_n_i])
        tot_max_mem += mx
        mem_lines.append({
            "key": k,
            "lineno": ln,
            "func": "<mem>",
            "resource": "memory",
            "class": fit["class"],
            "coef": float(fit["coef"]),
            "r2": float(fit["r2"]),
            "counts": [int(round(v)) for v in ys],
            "obs_max": mx,
        })

    peak_series = [float(p.get("peak_bytes", 0)) for p in pts]
    tot_s_fit = select_class_nnls(ns, peak_series, ms=ms, has_secondary=has_m, abs_flat_floor=512.0, simplicity_weight=0.065)
    sig_mem = [ln for ln in mem_lines if tot_max_mem > 0 and (ln["obs_max"] / tot_max_mem) >= 0.10]
    if sig_mem and tot_s_fit["class"] != "O(1)":
        dom_s = sorted(sig_mem, key=lambda d: (-CLASS_RANK[d["class"]], -d["obs_max"]))[0]
        agg_space_class = dom_s["class"]
        s_refit = fit_basis_nnls(ns, peak_series, agg_space_class, ms=ms)
        if s_refit["r2"] < 0.70 or tot_s_fit["nrmse"] < s_refit["nrmse"] * 0.65:
            agg_space_class = tot_s_fit["class"]
            s_refit = tot_s_fit
    else:
        agg_space_class = tot_s_fit["class"]
        s_refit = tot_s_fit

    denom_s = sum(ln["obs_max"] for ln in mem_lines) or 1.0
    for ln in mem_lines:
        ln["share"] = round(max(0.0, min(1.0, ln["obs_max"] / denom_s)), 4)

    # Merge lines per lineno for compact JSONL emission (preserving highest-share time & memory info)
    time_lines.sort(key=lambda d: (-CLASS_RANK[d["class"]], -d["share"], d["lineno"]))
    mem_lines.sort(key=lambda d: (-CLASS_RANK[d["class"]], -d["share"], d["lineno"]))

    return {
        "time_class": agg_time_class,
        "coef_time": float(max(0.0, t_refit.get("coef", 0.0))),
        "time_r2": float(t_refit.get("r2", 0.0)),
        "space_class": agg_space_class,
        "coef_mem": float(max(0.0, s_refit.get("coef", 0.0))),
        "space_r2": float(s_refit.get("r2", 0.0)),
        "time_lines": time_lines[:6],
        "mem_lines": mem_lines[:4],
        "points": pts,
    }


def probe_and_label(
    function_id: str,
    source: str,
    func_name: str,
    input_spec: Dict[str, Any],
    *,
    strategies: Sequence[str] = STRATEGIES,
    repeats_k: int = 3,
    seed: int = 42,
    call_timeout_s: float = 0.6,
    memory_cap_mb: int = 128,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs oracle-v2.0.0 across strategies and K repeats, enforcing worst-case ensemble & stability."""
    sched, has_m = build_schedule(input_spec)
    sched_json = [[int(n), int(m) if m is not None else None] for n, m in sched]

    repeat_summaries: List[Dict[str, Any]] = []
    errors: List[str] = []

    batch_out = run_batch_subprocess(
        source,
        func_name,
        input_spec,
        sched_json,
        list(strategies),
        repeats_k=repeats_k,
        seed=seed,
        call_timeout_s=call_timeout_s,
        memory_cap_mb=memory_cap_mb,
        python_exe=python_exe,
    )
    if not batch_out.get("ok"):
        errors.append(str(batch_out.get("error", "batch_failed")))
        raw_repeats = []
    else:
        raw_repeats = batch_out.get("repeats", [])

    for r, rep_list in enumerate(raw_repeats):
        strat_results: List[Dict[str, Any]] = []
        for res in rep_list:
            strat = res.get("strategy", "?")
            if not res.get("ok") or len(res.get("points", [])) < 3:
                errors.append(f"r{r}:{strat}:{res.get('error', 'too_few_pts')}")
                continue
            sr = _fit_strategy_per_line(res["points"], has_m)
            sr["strategy"] = strat
            strat_results.append(sr)

        if not strat_results:
            continue

        # Time: worst-case strategy ensemble (exposes Timsort random/adversarial O(n log n))
        good_t = [s for s in strat_results if s["time_r2"] >= 0.70] or strat_results
        win_t = sorted(good_t, key=lambda s: (-CLASS_RANK[s["time_class"]], -s["time_r2"], -s["coef_time"]))[0]
        # Space: majority vote across strategies (guards against single-strategy bigint/resize spike noise)
        from collections import Counter
        s_votes = Counter(s["space_class"] for s in strat_results)
        s_win_cls = sorted(s_votes.items(), key=lambda kv: (-kv[1], CLASS_RANK[kv[0]]))[0][0]
        s_cands = [s for s in strat_results if s["space_class"] == s_win_cls]
        win_s = sorted(s_cands, key=lambda s: (-s["space_r2"], -s["coef_mem"]))[0]

        repeat_summaries.append({
            "time_class": win_t["time_class"],
            "coef_time": win_t["coef_time"],
            "time_r2": win_t["time_r2"],
            "time_strategy": win_t["strategy"],
            "time_lines": win_t["time_lines"],
            "space_class": win_s["space_class"],
            "coef_mem": win_s["coef_mem"],
            "space_r2": win_s["space_r2"],
            "space_strategy": win_s["strategy"],
            "mem_lines": win_s["mem_lines"],
            "raw_points": [
                {
                    "strategy": s["strategy"],
                    "ns": [p["n"] for p in s["points"]],
                    "ms": [p.get("m") for p in s["points"]],
                    "total_ops": [p["total_ops"] for p in s["points"]],
                    "peak_bytes": [p["peak_bytes"] for p in s["points"]],
                    "wall_mon_s": [round(p["wall_mon_s"], 7) for p in s["points"]],
                }
                for s in strat_results
            ],
        })

    if not repeat_summaries:
        return {
            "function_id": function_id,
            "source": source,
            "func_name": func_name,
            "n_param": input_spec.get("size_param", "n"),
            "input_spec": input_spec,
            "time_class": None,
            "space_class": None,
            "coef_time": 0.0,
            "coef_mem": 0.0,
            "r2": {"time": 0.0, "space": 0.0},
            "line_labels": [],
            "raw_measurements": [],
            "stable": False,
            "errors": errors[:6],
            "oracle_version": ORACLE_VERSION,
        }

    # Exact self-consistency across all K repeats (strict: must agree on both time and space!)
    t_set = {r["time_class"] for r in repeat_summaries}
    s_set = {r["space_class"] for r in repeat_summaries}
    stable = (len(repeat_summaries) == repeats_k) and (len(t_set) == 1) and (len(s_set) == 1)

    r0 = repeat_summaries[0]
    med_coef_t = float(np.median([r["coef_time"] for r in repeat_summaries]))
    med_coef_s = float(np.median([r["coef_mem"] for r in repeat_summaries]))
    med_r2_t = float(np.median([r["time_r2"] for r in repeat_summaries]))
    med_r2_s = float(np.median([r["space_r2"] for r in repeat_summaries]))

    # Format line_labels: [{lineno, class, share, counts, resource}]
    line_labels: List[Dict[str, Any]] = []
    for ln in r0["time_lines"]:
        line_labels.append({
            "lineno": int(ln["lineno"]),
            "class": ln["class"],
            "share": float(ln["share"]),
            "counts": ln["counts"],
            "resource": "time",
        })
    for ln in r0["mem_lines"][:2]:
        line_labels.append({
            "lineno": int(ln["lineno"]),
            "class": ln["class"],
            "share": float(ln["share"]),
            "counts": ln["counts"],
            "resource": "memory",
        })

    return {
        "function_id": function_id,
        "source": source,
        "func_name": func_name,
        "n_param": input_spec.get("size_param", "n"),
        "input_spec": input_spec,
        "time_class": r0["time_class"],
        "space_class": r0["space_class"],
        "coef_time": round(med_coef_t, 6),
        "coef_mem": round(med_coef_s, 4),
        "r2": {"time": round(med_r2_t, 4), "space": round(med_r2_s, 4)},
        "line_labels": line_labels,
        "raw_measurements": r0["raw_points"],
        "repeat_classes": {"time": [r["time_class"] for r in repeat_summaries], "space": [r["space_class"] for r in repeat_summaries]},
        "stable": bool(stable),
        "errors": errors[:6],
        "oracle_version": ORACLE_VERSION,
    }
