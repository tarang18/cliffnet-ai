"""High-level v2 inference: CliffNet scaling laws + CliffLM <think> reasoning + metrics + auto-optimizer."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .lm import CliffLM, build_reasoning_prompt_tokens
from .metrics import compute_code_metrics
from .model import CliffNetModel
from .optimizer import auto_optimize_python, estimate_speedup
from .parser import parse_python_code


def compute_timeout_cliff(alpha: float, log10_c: float, budget_s: float) -> Optional[int]:
    """Solves c * N^alpha = budget_s for N* (input size hitting SLA budget)."""
    if budget_s <= 0:
        return None
    if alpha <= 0.08:
        return None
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


def _format_tokens_prose(tokens: List[str]) -> Dict[str, str]:
    raw_think: List[str] = []
    raw_ans: List[str] = []
    mode = None
    for tok in tokens:
        if tok == "<think>":
            mode = "think"
        elif tok == "</think>":
            mode = None
        elif tok == "<answer>":
            mode = "answer"
        elif tok == "</answer>":
            mode = None
        elif mode == "think":
            raw_think.append(tok)
        elif mode == "answer":
            raw_ans.append(tok)

    def join_clean(arr: List[str]) -> str:
        s = " ".join(arr)
        return s.replace(" .", ".").replace(" ,", ",").strip()

    return {
        "think": join_clean(raw_think),
        "answer": join_clean(raw_ans),
        "tokens": tokens,
    }


def analyze_code(
    source: str,
    model: CliffNetModel,
    lm: Optional[CliffLM] = None,
    sla_budgets_s: Tuple[float, ...] = (0.1, 1.0, 10.0),
    include_auto_fix: bool = True,
    custom_cpu_override: Optional[Tuple[float, float]] = None,
) -> Dict[str, object]:
    """Runs offline CliffNet v2 + optional CliffLM autoregressive reasoning in ~1-3 ms."""
    t0 = time.perf_counter_ns()
    parsed = parse_python_code(source)
    x = np.array(parsed.features, dtype=np.float64)
    pred = model.predict(x)

    alpha = float(pred["alpha"])
    log10_c = float(pred["log10_c"])
    if custom_cpu_override is not None:
        alpha, log10_c = float(custom_cpu_override[0]), float(custom_cpu_override[1])

    infer_ms = (time.perf_counter_ns() - t0) / 1e6

    # Aggregate attention weights per source line
    line_scores: Dict[int, float] = {}
    for line, score in zip(parsed.line_nos, pred["attn"]):
        line_scores[line] = line_scores.get(line, 0.0) + float(score)
    ranked_lines = sorted(line_scores.items(), key=lambda kv: kv[1], reverse=True)
    src_lines = source.splitlines()
    hotspots = [
        {
            "line": int(line),
            "attention": round(float(score), 4),
            "code": src_lines[line - 1].strip() if 1 <= line <= len(src_lines) else "",
        }
        for line, score in ranked_lines[:5]
    ]

    q_a = float(model.conformal.get("alpha_q90", 0.35))
    alpha_lo = max(0.0, alpha - q_a)
    alpha_hi = min(3.8, alpha + q_a)
    cliffs = {}
    for budget in sla_budgets_s:
        key = f"{int(budget * 1000)}ms" if budget < 1 else f"{int(budget)}s"
        cliffs[key] = {
            "median_n": compute_timeout_cliff(alpha, log10_c, budget),
            "conservative_n": compute_timeout_cliff(alpha_hi, log10_c, budget),
            "optimistic_n": compute_timeout_cliff(alpha_lo, log10_c, budget),
        }

    curve_sizes = [10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
    risk_level = (
        "critical"
        if pred["big_o"] in {"O(2^n)", "O(n^3)"} or alpha >= 2.5
        else "high"
        if pred["big_o"] == "O(n^2)" or alpha >= 1.65
        else "moderate"
        if pred["big_o"] == "O(n log n)" or alpha >= 1.08
        else "low"
    )

    code_metrics = compute_code_metrics(source)

    report: Dict[str, object] = {
        "big_o": pred["big_o"],
        "confidence": pred["confidence"],
        "calibrated_confidence": pred["confidence"],
        "predictive_entropy": pred["predictive_entropy"],
        "ood_distance": pred["ood_distance"],
        "trust_tier": pred["trust_tier"],
        "class_probs": pred["class_probs"],
        "runtime_exponent_alpha": round(alpha, 4),
        "alpha_90_interval": [round(alpha_lo, 4), round(alpha_hi, 4)],
        "memory_exponent_beta": round(float(pred["beta"]), 4),
        "beta_90_interval": [round(float(pred["beta_interval"][0]), 4), round(float(pred["beta_interval"][1]), 4)],
        "log10_c": round(log10_c, 4),
        "risk_level": risk_level,
        "timeout_cliffs": cliffs,
        "scaling_curve": predict_curve(alpha, log10_c, curve_sizes),
        "hotspot_lines": hotspots,
        "optimization_hints": parsed.hints,
        "static_metrics": code_metrics,
        "ast_summary": parsed.summary,
        "inference_ms": round(infer_ms, 3),
    }

    # Optional CliffLM autoregressive <think>...</think> reasoning
    if lm is not None:
        prompt_toks = build_reasoning_prompt_tokens(report)
        gen_toks = lm.generate(prompt_toks, max_new_tokens=44, temperature=0.0)
        parsed_r = _format_tokens_prose(gen_toks)
        report["reasoning"] = {
            "model": "CliffLM v1.0",
            "prompt_tokens": prompt_toks,
            "think": parsed_r["think"],
            "answer": parsed_r["answer"],
            "raw_tokens": parsed_r["tokens"],
        }

    # Optional safe Before -> After auto-optimizer + predicted speedup proof
    if include_auto_fix:
        opt = auto_optimize_python(source)
        if opt["changed"]:
            try:
                after_parsed = parse_python_code(opt["optimized_code"])
                after_pred = model.predict(np.array(after_parsed.features, dtype=np.float64))
                speedup_10k = estimate_speedup(alpha, log10_c, after_pred["alpha"], after_pred["log10_c"], n=10_000)
                opt["after_big_o"] = after_pred["big_o"]
                opt["after_alpha"] = round(float(after_pred["alpha"]), 4)
                opt["after_beta"] = round(float(after_pred["beta"]), 4)
                opt["speedup_at_10k"] = speedup_10k
            except SyntaxError:
                pass
        report["auto_fix"] = opt

    return report
