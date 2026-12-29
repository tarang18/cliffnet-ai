"""Pure-NumPy Lawson-Hanson NNLS and simplicity-biased asymptotic basis selector."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..schema import CLASS_NAMES, CLASS_RANK, eval_basis


def nnls(A: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, float]:
    """Exact Lawson-Hanson active-set NNLS: min_{x >= 0} ||Ax - b||_2."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    _, n = A.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64), float(np.linalg.norm(b))
    max_iter = max(5 * n, 50)
    passive = np.zeros(n, dtype=bool)
    x = np.zeros(n, dtype=np.float64)
    w = A.T @ (b - A @ x)
    iters = 0
    while (not np.all(passive)) and (np.max(w[~passive]) > tol) and iters < max_iter:
        cand = np.where(~passive, w, -np.inf)
        j = int(np.argmax(cand))
        passive[j] = True
        while True:
            iters += 1
            if iters > max_iter * 4:
                break
            p_idx = np.where(passive)[0]
            if p_idx.size == 0:
                break
            s_p, *_ = np.linalg.lstsq(A[:, p_idx], b, rcond=None)
            if np.all(s_p > tol):
                x[:] = 0.0
                x[p_idx] = s_p
                break
            neg = s_p <= tol
            xp = x[p_idx]
            denom = xp[neg] - s_p[neg]
            ratios = np.where(denom > 0, xp[neg] / np.maximum(denom, 1e-30), np.inf)
            alpha = min(max(float(np.min(ratios)) if ratios.size else 0.0, 0.0), 1.0)
            s_full = np.zeros(n, dtype=np.float64)
            s_full[p_idx] = s_p
            x = x + alpha * (s_full - x)
            zero_mask = passive & (x <= tol)
            passive[zero_mask] = False
            x[zero_mask] = 0.0
            if np.all(~passive):
                break
        w = A.T @ (b - A @ x)
    x = np.maximum(x, 0.0)
    return x, float(np.linalg.norm(A @ x - b))


def fit_basis_nnls(
    ns: Sequence[float],
    ys: Sequence[float],
    cls_name: str,
    ms: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    y_arr = np.asarray(ys, dtype=np.float64)
    n_pts = len(y_arr)
    if n_pts == 0:
        return {"coef": 0.0, "intercept": 0.0, "r2": 0.0, "nrmse": 1.0, "log_rmse": 1.0, "valid": 0.0}
    b_vals = []
    for i, n in enumerate(ns):
        bv = eval_basis(cls_name, n, ms[i] if ms is not None else None)
        if not math.isfinite(bv) or bv > 1e150:
            return {"coef": 0.0, "intercept": 0.0, "r2": -1.0, "nrmse": 1e6, "log_rmse": 1e6, "valid": 0.0}
        b_vals.append(bv)
    b_arr = np.asarray(b_vals, dtype=np.float64)
    y_scale = float(np.max(np.abs(y_arr)))
    if y_scale <= 1e-18:
        return {"coef": 0.0, "intercept": 0.0, "r2": (1.0 if cls_name == "O(1)" else 0.0), "nrmse": 0.0, "log_rmse": 0.0, "valid": 1.0}
    y_norm = y_arr / y_scale
    if cls_name == "O(1)":
        pred_norm = np.full_like(y_norm, float(np.mean(y_norm)))
        coef = float(np.mean(y_arr))
        intercept = coef
    else:
        b_scale = float(np.max(b_arr))
        if b_scale <= 1e-18:
            return {"coef": 0.0, "intercept": 0.0, "r2": -1.0, "nrmse": 1e6, "log_rmse": 1e6, "valid": 0.0}
        b_norm = b_arr / b_scale
        A = np.column_stack([np.ones(n_pts), b_norm])
        x, _ = nnls(A, y_norm)
        intercept = float(x[0] * y_scale)
        coef = float(x[1] * y_scale / b_scale)
        pred_norm = A @ x
    ss_res = float(np.sum((y_norm - pred_norm) ** 2))
    ss_tot = float(np.sum((y_norm - float(np.mean(y_norm))) ** 2))
    r2 = (1.0 if ss_res <= 1e-6 else 0.0) if ss_tot <= 1e-12 else (1.0 - ss_res / ss_tot)
    nrmse = math.sqrt(ss_res / max(n_pts, 1))
    eps = max(y_scale * 1e-4, 1e-12)
    log_rmse = float(np.sqrt(np.mean((np.log10(np.maximum(y_arr, eps)) - np.log10(np.maximum(pred_norm * y_scale, eps))) ** 2)))
    return {
        "coef": max(0.0, coef),
        "intercept": max(0.0, intercept),
        "r2": float(max(-1.0, min(1.0, r2))),
        "nrmse": float(nrmse),
        "log_rmse": float(log_rmse),
        "valid": 1.0,
    }


def select_class_nnls(
    ns: Sequence[float],
    ys: Sequence[float],
    ms: Optional[Sequence[float]] = None,
    has_secondary: bool = False,
    simplicity_weight: float = 0.045,
    rel_flat_tol: float = 0.22,
    abs_flat_floor: float = 0.0,
) -> Dict[str, object]:
    """Selects class minimizing (0.55*NRMSE + 0.45*log_RMSE + simplicity_weight*rank/9)."""
    y_arr = np.asarray(ys, dtype=np.float64)
    n_arr = np.asarray(ns, dtype=np.float64)
    if len(y_arr) < 2:
        return {"class": "O(1)", "coef": float(np.mean(y_arr)) if len(y_arr) else 0.0, "intercept": 0.0, "r2": 0.0, "nrmse": 1.0}
    y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
    span_n = float(np.max(n_arr) / max(np.min(n_arr), 1.0))
    order = np.argsort(n_arr)
    y_ord = y_arr[order]
    # Non-increasing or flat curves (e.g., warmup/cache-shrinking noise) are strictly O(1)
    if y_max <= 1e-15 or float(y_ord[-1]) <= float(y_ord[0]) * 1.08 or (abs_flat_floor > 0 and (y_max - y_min) <= abs_flat_floor) or (span_n >= 3.0 and (y_max - y_min) / max(y_max, 1e-12) <= rel_flat_tol):
        return {"class": "O(1)", "coef": float(np.mean(y_arr)), "intercept": float(np.mean(y_arr)), "r2": 1.0, "nrmse": 0.0}

    m_indep = False
    if has_secondary and ms is not None and len(ms) == len(ns):
        ratios = [float(mv) / max(float(nv), 1.0) for nv, mv in zip(ns, ms)]
        if max(ratios) / max(min(ratios), 1e-9) >= 2.0:
            m_indep = True

    cands: Dict[str, Dict[str, float]] = {}
    best_cls, best_score, best_fit = "O(1)", float("inf"), {}
    for cls_name in CLASS_NAMES:
        if cls_name == "O(n*m)" and not m_indep:
            continue
        if cls_name in {"O(2**n)", "O(n!)"} and float(np.max(n_arr)) > 35:
            continue
        fit = fit_basis_nnls(ns, ys, cls_name, ms=ms)
        if fit["valid"] < 0.5:
            continue
        pen = simplicity_weight * (CLASS_RANK[cls_name] / 9.0)
        if cls_name == "O(n**2 log n)":
            pen += 0.028
        score = 0.55 * fit["nrmse"] + 0.45 * min(fit["log_rmse"], 2.0) + pen
        if cls_name == "O(1)" and y_max / max(y_min, 1e-12) >= 1.5 and span_n >= 3.0:
            score += 0.35
        cands[cls_name] = fit
        if score < best_score:
            best_score, best_cls, best_fit = score, cls_name, fit

    # Simplicity tie-breaker: downgrade when simpler basis achieves nearly identical residual
    for hi, lo in (("O(n log n)", "O(n)"), ("O(n**2 log n)", "O(n**2)"), ("O(n**3)", "O(n**2)")):
        mult = 1.32 if hi == "O(n**2 log n)" else 1.15
        if best_cls == hi and lo in cands and cands[lo]["nrmse"] <= cands[hi]["nrmse"] * mult:
            best_cls, best_fit = lo, cands[lo]
    if m_indep and "O(n*m)" in cands and "O(n**2)" in cands:
        if cands["O(n*m)"]["nrmse"] < cands["O(n**2)"]["nrmse"] * 0.85:
            best_cls, best_fit = "O(n*m)", cands["O(n*m)"]

    return {
        "class": best_cls,
        "coef": float(best_fit.get("coef", 0.0)),
        "intercept": float(best_fit.get("intercept", 0.0)),
        "r2": float(best_fit.get("r2", 0.0)),
        "nrmse": float(best_fit.get("nrmse", 1.0)),
    }
