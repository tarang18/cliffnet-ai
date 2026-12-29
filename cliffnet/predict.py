"""High-level inference, Timeout-Cliff solver, and optional live CPU calibration."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np

from .model import CliffNetModel
from .parser import parse_python_code


def compute_timeout_cliff(alpha: float, log10_c: float, budget_s: float) -> Optional[int]:
    """Solves c * N^alpha = budget_s for N* (input size hitting SLA budget)."""
    if budget_s <= 0:
        return None
    if alpha <= 0.08:
        return None  # Essentially constant — will not time out from growth alone
    log_n = (math.log10(budget_s) - log10_c) / alpha
    if log_n > 12:
        return 10 ** 12
    if log_n < 0:
        return 1
    return int(round(10 ** log_n))


def predict_curve(alpha: float, log10_c: float, sizes: List[int]) -> List[Dict[str, float]]:
    pts = []
    for n in sizes:
        log_t = log10_c + alpha * math.log10(max(1, n))
        t_ms = float(10 ** min(9.0, log_t)) * 1000.0
        pts.append({"n": n, "predicted_ms": round(t_ms, 4)})
    return pts


def analyze_code(
    source: str,
    model: CliffNetModel,
    sla_budgets_s: Tuple[float, ...] = (0.1, 1.0, 10.0),
) -> Dict[str, object]:
    """Runs offline CliffNet prediction on any Python source snippet in <1 ms."""
    t0 = time.perf_counter_ns()
    parsed = parse_python_code(source)
    x = np.array(parsed.features, dtype=np.float64)
    pred = model.predict(x)
    infer_ms = (time.perf_counter_ns() - t0) / 1e6

    # Aggregate node attention scores by source line number
    line_scores: Dict[int, float] = {}
    for line, score in zip(parsed.line_nos, pred["attn"]):
        line_scores[line] = line_scores.get(line, 0.0) + float(score)

    ranked_lines = sorted(line_scores.items(), key=lambda kv: kv[1], reverse=True)
    src_lines = source.splitlines()
    hotspots = []
    for line, score in ranked_lines[:4]:
        snippet = src_lines[line - 1].strip() if 1 <= line <= len(src_lines) else ""
        hotspots.append({"line": int(line), "attention": round(float(score), 4), "code": snippet})

    alpha_lo, alpha_hi = pred["alpha_interval"]
    cliffs = {}
    for budget in sla_budgets_s:
        key = f"{int(budget * 1000)}ms" if budget < 1 else f"{int(budget)}s"
        cliffs[key] = {
            "median_n": compute_timeout_cliff(pred["alpha"], pred["log10_c"], budget),
            "conservative_n": compute_timeout_cliff(alpha_hi, pred["log10_c"], budget),
            "optimistic_n": compute_timeout_cliff(alpha_lo, pred["log10_c"], budget),
        }

    curve_sizes = [10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
    risk_level = (
        "critical"
        if pred["big_o"] in {"O(2^n)", "O(n^3)"} or pred["alpha"] >= 2.5
        else "high"
        if pred["big_o"] == "O(n^2)" or pred["alpha"] >= 1.65
        else "moderate"
        if pred["big_o"] == "O(n log n)" or pred["alpha"] >= 1.08
        else "low"
    )

    return {
        "big_o": pred["big_o"],
        "confidence": pred["confidence"],
        "class_probs": pred["class_probs"],
        "runtime_exponent_alpha": round(float(pred["alpha"]), 4),
        "alpha_90_interval": [round(float(alpha_lo), 4), round(float(alpha_hi), 4)],
        "memory_exponent_beta": round(float(pred["beta"]), 4),
        "beta_90_interval": [round(float(pred["beta_interval"][0]), 4), round(float(pred["beta_interval"][1]), 4)],
        "log10_c": round(float(pred["log10_c"]), 4),
        "risk_level": risk_level,
        "timeout_cliffs": cliffs,
        "scaling_curve": predict_curve(pred["alpha"], pred["log10_c"], curve_sizes),
        "hotspot_lines": hotspots,
        "optimization_hints": parsed.hints,
        "ast_summary": parsed.summary,
        "inference_ms": round(infer_ms, 3),
    }
