"""Metrics: Macro-F1, All@1, coef median rel log10 err, knee bucket & log10 err,
blame Top-1/Top-3 & dominant-set F1 (strict & innermost loop-nest), ECE, risk-coverage,
latency p50/p95, peak RSS (Windows K32GetProcessMemoryInfo / POSIX resource), artifact size.
"""

from __future__ import annotations

import ctypes
import math
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from ..data.features import innermost_loop_map
from ..schema import n_crit_to_bucket, solve_knee, validate_contract


def peak_rss_mb() -> float:
    try:
        if hasattr(ctypes, "windll"):
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PMC(); pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    vals = []
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        if tp == 0 and (fp > 0 or fn > 0):
            vals.append(0.0)
        elif tp > 0:
            pr = tp / (tp + fp)
            rc = tp / (tp + fn)
            vals.append(2 * pr * rc / max(pr + rc, 1e-12))
    return float(np.mean(vals)) if vals else 0.0


def compute_ece(confs: List[float], corrects: List[int], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    ca, ya = np.asarray(confs, dtype=np.float64), np.asarray(corrects, dtype=np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (ca >= lo) & (ca <= hi if b == n_bins - 1 else ca < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / len(ca)) * abs(float(np.mean(ya[m])) - float(np.mean(ca[m])))
    return float(ece)


def _match_line(pl: int, tl: int, lmap: Dict[int, int], tol: str) -> bool:
    if pl == tl:
        return True
    if tol == "loop_nest":
        return lmap.get(pl) is not None and lmap.get(pl) == lmap.get(tl)
    return False


def _blame_eval(rows: List[Dict[str, Any]], preds: List[Dict[str, Any]], tol: str) -> Dict[str, float]:
    t1 = t3 = cnt = 0
    f1s: List[float] = []
    for r, pr in zip(rows, preds):
        t_lines = [l for l in r.get("line_labels", []) if l.get("resource") == "time"]
        if not t_lines:
            continue
        max_sh = max(float(l["share"]) for l in t_lines)
        true_dom = {int(l["lineno"]) for l in t_lines if float(l["share"]) >= max(0.18, max_sh * 0.55)}
        if not true_dom:
            true_dom = {int(t_lines[0]["lineno"])}
        cnt += 1
        lmap = innermost_loop_map(r["source"])
        plines = [int(b["line"]) for b in pr.get("blame", [])]
        pdom = {int(b["line"]) for b in pr.get("blame", []) if b["role"] == "dominant"} or ({plines[0]} if plines else set())
        if plines and any(_match_line(plines[0], tl, lmap, tol) for tl in true_dom):
            t1 += 1
        if any(_match_line(pl, tl, lmap, tol) for pl in plines[:3] for tl in true_dom):
            t3 += 1
        if pdom:
            tp = sum(1 for pl in pdom if any(_match_line(pl, tl, lmap, tol) for tl in true_dom))
            tr = sum(1 for tl in true_dom if any(_match_line(pl, tl, lmap, tol) for pl in pdom))
            prec = tp / max(len(pdom), 1)
            rec = tr / max(len(true_dom), 1)
            f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        else:
            f1s.append(0.0)
    if cnt == 0:
        return {"top1": 0.0, "top3": 0.0, "dom_set_f1": 0.0}
    return {"top1": round(t1 / cnt, 4), "top3": round(t3 / cnt, 4), "dom_set_f1": round(float(np.mean(f1s)), 4)}


def risk_coverage(confs: List[float], corrects: List[int]) -> List[Dict[str, float]]:
    if not confs:
        return []
    pairs = sorted(zip(confs, corrects), key=lambda x: -x[0])
    n = len(pairs)
    out = []
    for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.25):
        k = max(1, int(round(n * frac)))
        sub = pairs[:k]
        acc = sum(c for _, c in sub) / k
        out.append({"coverage": round(k / n, 4), "threshold": round(sub[-1][0], 4), "selective_accuracy": round(acc, 4), "selective_risk": round(1.0 - acc, 4)})
    return out


def evaluate_backend(
    name: str,
    rows: List[Dict[str, Any]],
    call_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    ops_per_sec: float,
    budget_s: float = 1.0,
    params: int = 0,
    artifact_bytes: int = 0,
) -> Dict[str, Any]:
    preds: List[Dict[str, Any]] = []
    lats: List[float] = []
    valid_cnt = 0
    for r in rows:
        t0 = time.perf_counter_ns()
        pr = call_fn(r)
        lats.append((time.perf_counter_ns() - t0) / 1e6)
        ok, _ = validate_contract(pr)
        if ok:
            valid_cnt += 1
        preds.append(pr)

    yt = [r["time_class"] for r in rows]
    yp = [p["time"]["class"] for p in preds]
    st = [r["space_class"] for r in rows]
    sp = [p["space"]["class"] for p in preds]
    all1 = sum(1 for a, b, c, d in zip(yt, yp, st, sp) if a == b and c == d) / max(len(rows), 1)
    corr_all = [1 if (a == b and c == d) else 0 for a, b, c, d in zip(yt, yp, st, sp)]
    corr_t = [1 if a == b else 0 for a, b in zip(yt, yp)]
    confs = [float(p["confidence"]) for p in preds]
    abstain_cnt = sum(1 for p in preds if p.get("abstain"))

    tc_err = [abs(math.log10(max(p["time"]["coef_ops"], 1e-6)) - math.log10(max(float(r["coef_time"]), 1e-6))) for r, p in zip(rows, preds)]
    sc_err = [abs(math.log10(max(p["space"]["coef_bytes"], 1e-2)) - math.log10(max(float(r["coef_mem"]), 1e-2))) for r, p in zip(rows, preds)]

    # Ground-truth knee from oracle coef_ops via the same host ops_per_sec
    kb_hits = 0
    kl_errs: List[float] = []
    for r, p in zip(rows, preds):
        gt_nc = solve_knee(r["time_class"], float(r["coef_time"]) / max(ops_per_sec, 1.0), budget_s)
        gt_b = n_crit_to_bucket(gt_nc)
        if p["knee"]["n_crit_bucket"] == gt_b:
            kb_hits += 1
        pr_nc = p["knee"]["n_crit"]
        if gt_nc is not None and pr_nc is not None and gt_nc > 0 and pr_nc > 0:
            kl_errs.append(abs(math.log10(pr_nc) - math.log10(gt_nc)))

    return {
        "model": name,
        "status": "measured",
        "n_test": len(rows),
        "schema_valid_rate": round(valid_cnt / max(len(rows), 1), 4),
        "abstain_rate": round(abstain_cnt / max(len(rows), 1), 4),
        "time_macro_f1": round(macro_f1(yt, yp), 4),
        "space_macro_f1": round(macro_f1(st, sp), 4),
        "all_at_1": round(all1, 4),
        "time_coef_med_log10_err": round(float(np.median(tc_err)), 4) if tc_err else None,
        "space_coef_med_log10_err": round(float(np.median(sc_err)), 4) if sc_err else None,
        "knee_bucket_acc": round(kb_hits / max(len(rows), 1), 4),
        "knee_med_log10_err": round(float(np.median(kl_errs)), 4) if kl_errs else None,
        "blame_strict": _blame_eval(rows, preds, "strict"),
        "blame_loop_nest": _blame_eval(rows, preds, "loop_nest"),
        "ece_time": round(compute_ece(confs, corr_t), 4),
        "ece_all": round(compute_ece(confs, corr_all), 4),
        "risk_coverage": risk_coverage(confs, corr_all),
        "params": int(params),
        "artifact_bytes": int(artifact_bytes),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
    }
