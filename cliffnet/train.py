"""End-to-end CliffNet dataset generation, training, ablation, evaluation & export."""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np

from .dataset_gen import generate_empirical_dataset, load_dataset
from .model import AdamW, CliffNetModel, finite_difference_grad_check
from .parser import CLASSES, NODE_FEAT_DIM, parse_python_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _featurize(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out = []
    for r in records:
        parsed = parse_python_code(r["code"])
        x = np.array(parsed.features, dtype=np.float64)
        L = x.shape[0]
        target_line = int(r["hotspot_line"])
        t_attn = np.array([1.0 if ln == target_line else 0.0 for ln in parsed.line_nos], dtype=np.float64)
        if np.sum(t_attn) == 0:
            # Nearest line fallback
            dists = [abs(ln - target_line) for ln in parsed.line_nos]
            best_i = int(np.argmin(dists))
            t_attn[best_i] = 1.0
        t_attn /= float(np.sum(t_attn))
        out.append(
            {
                "id": r["id"],
                "family": r["family"],
                "split": r["split"],
                "x": x,
                "line_nos": parsed.line_nos,
                "hotspot_line": target_line,
                "t_attn": t_attn,
                "alpha": float(r["alpha"]),
                "log10_c": float(r["log10_c"]),
                "beta": float(r["beta"]),
                "class_idx": int(r["class_idx"]),
                "max_loop_depth": int(parsed.summary["max_loop_depth"]),
                "has_branch_rec": bool(parsed.summary["has_branching_recursion"]),
                "has_sort": bool(parsed.summary["has_sort"]),
                "has_halving": bool(parsed.summary["has_halving_loop"]),
            }
        )
    return out


def _macro_f1(y_true: List[int], y_pred: List[int], n_cls: int = len(CLASSES)) -> float:
    f1s = []
    for c in range(n_cls):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        if tp + fp + fn == 0:
            continue
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _eval_model(model: CliffNetModel, samples: List[Dict[str, object]]) -> Dict[str, float]:
    errs_a, errs_b, sq_a = [], [], []
    y_true, y_pred = [], []
    cov_a, cov_b = [], []
    loc_hits = 0
    lat_ms = []

    for s in samples:
        t0 = time.perf_counter_ns()
        pred = model.predict(s["x"])
        lat_ms.append((time.perf_counter_ns() - t0) / 1e6)

        ea = abs(pred["alpha"] - s["alpha"])
        eb = abs(pred["beta"] - s["beta"])
        errs_a.append(ea)
        errs_b.append(eb)
        sq_a.append((pred["alpha"] - s["alpha"]) ** 2)
        y_true.append(s["class_idx"])
        y_pred.append(pred["class_idx"])

        lo_a, hi_a = pred["alpha_interval"]
        lo_b, hi_b = pred["beta_interval"]
        cov_a.append(1 if lo_a <= s["alpha"] <= hi_a else 0)
        cov_b.append(1 if lo_b <= s["beta"] <= hi_b else 0)

        # Top-1 line localization (aggregate node attention per line)
        ls: Dict[int, float] = {}
        for ln, sc in zip(s["line_nos"], pred["attn"]):
            ls[ln] = ls.get(ln, 0.0) + float(sc)
        best_ln = max(ls.items(), key=lambda kv: kv[1])[0]
        if abs(best_ln - s["hotspot_line"]) <= 1:
            loc_hits += 1

    ya = np.array([s["alpha"] for s in samples])
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    r2_a = 1.0 - (float(np.sum(sq_a)) / ss_tot) if ss_tot > 1e-12 else 0.0
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))

    return {
        "n": len(samples),
        "mae_alpha": round(float(np.mean(errs_a)), 4),
        "rmse_alpha": round(math.sqrt(float(np.mean(sq_a))), 4),
        "r2_alpha": round(r2_a, 4),
        "mae_beta": round(float(np.mean(errs_b)), 4),
        "big_o_acc": round(acc, 4),
        "macro_f1": round(_macro_f1(y_true, y_pred), 4),
        "hotspot_top1_pm1": round(loc_hits / max(1, len(samples)), 4),
        "conformal_cov_alpha90": round(float(np.mean(cov_a)), 4),
        "conformal_cov_beta90": round(float(np.mean(cov_b)), 4),
        "median_infer_ms": round(float(np.median(lat_ms)), 3),
    }


def _eval_ridge_baseline(train_s: List[Dict], eval_s: List[Dict], lam: float = 1.0) -> Dict[str, float]:
    """Mean-pooled AST features -> closed-form Ridge regression baseline."""
    Xtr = np.array([np.mean(s["x"], axis=0) for s in train_s])
    Xtr_b = np.hstack([Xtr, np.ones((len(train_s), 1))])
    y_a = np.array([s["alpha"] for s in train_s])
    y_b = np.array([s["beta"] for s in train_s])
    eye = np.eye(Xtr_b.shape[1])
    eye[-1, -1] = 0.0
    w_a = np.linalg.solve(Xtr_b.T @ Xtr_b + lam * eye, Xtr_b.T @ y_a)
    w_b = np.linalg.solve(Xtr_b.T @ Xtr_b + lam * eye, Xtr_b.T @ y_b)

    Xev = np.array([np.mean(s["x"], axis=0) for s in eval_s])
    Xev_b = np.hstack([Xev, np.ones((len(eval_s), 1))])
    pa = Xev_b @ w_a
    pb = Xev_b @ w_b
    ya = np.array([s["alpha"] for s in eval_s])
    yb = np.array([s["beta"] for s in eval_s])
    mae_a = float(np.mean(np.abs(pa - ya)))
    rmse_a = math.sqrt(float(np.mean((pa - ya) ** 2)))
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    r2_a = 1.0 - float(np.sum((pa - ya) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
    return {
        "n": len(eval_s),
        "mae_alpha": round(mae_a, 4),
        "rmse_alpha": round(rmse_a, 4),
        "r2_alpha": round(r2_a, 4),
        "mae_beta": round(float(np.mean(np.abs(pb - yb))), 4),
    }


def _eval_loop_depth_heuristic(eval_s: List[Dict]) -> Dict[str, float]:
    """Naive static rule: predict alpha directly from max loop nesting depth (ignores hidden traps)."""
    errs_a, sq_a = [], []
    y_true, y_pred = [], []
    for s in eval_s:
        if s["has_branch_rec"]:
            pa, pc = 3.4, 6
        elif s["max_loop_depth"] >= 3:
            pa, pc = 3.0, 5
        elif s["max_loop_depth"] == 2:
            pa, pc = 2.0, 4
        elif s["has_sort"]:
            pa, pc = 1.15, 3
        elif s["max_loop_depth"] == 1:
            pa, pc = 1.0, 2
        elif s["has_halving"]:
            pa, pc = 0.12, 1
        else:
            pa, pc = 0.0, 0
        errs_a.append(abs(pa - s["alpha"]))
        sq_a.append((pa - s["alpha"]) ** 2)
        y_true.append(s["class_idx"])
        y_pred.append(pc)
    ya = np.array([s["alpha"] for s in eval_s])
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    return {
        "n": len(eval_s),
        "mae_alpha": round(float(np.mean(errs_a)), 4),
        "rmse_alpha": round(math.sqrt(float(np.mean(sq_a))), 4),
        "r2_alpha": round(1.0 - float(np.sum(sq_a)) / ss_tot if ss_tot > 1e-12 else 0.0, 4),
        "big_o_acc": round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true)), 4),
        "macro_f1": round(_macro_f1(y_true, y_pred), 4),
    }


def _train_single(
    train_s: List[Dict],
    val_s: List[Dict],
    cal_s: List[Dict],
    use_attention: bool = True,
    d_model: int = 40,
    epochs: int = 45,
    batch_size: int = 16,
    lr_max: float = 5e-3,
    seed: int = 42,
) -> Tuple[CliffNetModel, List[Dict[str, float]]]:
    model = CliffNetModel(in_dim=NODE_FEAT_DIM, d_model=d_model, use_attention=use_attention, seed=seed)
    model.fit_normalizer([s["x"] for s in train_s])
    opt = AdamW(model.params, lr=lr_max, wd=4e-3)
    rng = random.Random(seed)
    history = []
    best_val_loss = float("inf")
    best_params = {k: v.copy() for k, v in model.params.items()}

    for ep in range(1, epochs + 1):
        # Cosine annealing LR schedule
        opt.lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs - 1))))
        order = list(range(len(train_s)))
        rng.shuffle(order)

        ep_loss = 0.0
        for i in range(0, len(order), batch_size):
            batch_idx = order[i : i + batch_size]
            acc_grads = {k: np.zeros_like(v) for k, v in model.params.items()}
            for bi in batch_idx:
                s = train_s[bi]
                loss, gs = model.loss_and_grads_single(
                    s["x"],
                    s["alpha"],
                    s["log10_c"],
                    s["beta"],
                    s["class_idx"],
                    target_attn=s["t_attn"] if use_attention else None,
                )
                ep_loss += loss
                for k in acc_grads:
                    acc_grads[k] += gs[k]
            inv_b = 1.0 / len(batch_idx)
            for k in acc_grads:
                acc_grads[k] *= inv_b
            opt.step(model.params, acc_grads, clip_norm=5.0)

        val_metrics = _eval_model(model, val_s)
        val_score = val_metrics["mae_alpha"] + val_metrics["mae_beta"] * 0.5 + (1.0 - val_metrics["big_o_acc"])
        if val_score < best_val_loss:
            best_val_loss = val_score
            best_params = {k: v.copy() for k, v in model.params.items()}

        if ep in {1, 5, 10, 20, 30, epochs}:
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(ep_loss / len(train_s), 4),
                    "val_mae_alpha": val_metrics["mae_alpha"],
                    "val_big_o_acc": val_metrics["big_o_acc"],
                    "lr": round(opt.lr, 6),
                }
            )

    model.params = best_params
    model.calibrate_conformal(cal_s, alpha_level=0.10, val_samples=val_s, train_samples=train_s)
    return model, history


def main() -> None:
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "benchmarks"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)

    print("[1/5] Running finite-difference analytical gradient check...")
    grad_check = finite_difference_grad_check(seed=7)
    print(f"      max_relative_error = {grad_check['max_relative_error']:.2e}")
    assert grad_check["max_relative_error"] < 1e-5, f"Grad check failed: {grad_check}"
    with open(os.path.join(ROOT, "benchmarks", "grad_check.json"), "w", encoding="utf-8") as f:
        json.dump(grad_check, f, indent=2)

    print("[2/5] Profiling real Python workloads & generating empirical dataset...")
    ds_path = os.path.join(ROOT, "data", "dataset.jsonl")
    ds_info = generate_empirical_dataset(ds_path, variants_per_family=14, seed=42)
    print(f"      generated {ds_info['total']} samples across {ds_info['families']} families: {ds_info['splits']}")

    records = load_dataset(ds_path)
    featurized = _featurize(records)
    train_s = [s for s in featurized if s["split"] == "train"]
    val_s = [s for s in featurized if s["split"] == "val"]
    cal_s = [s for s in featurized if s["split"] == "cal"]
    test_s = [s for s in featurized if s["split"] == "test"]
    ood_s = [s for s in featurized if s["split"] == "ood_test"]

    print("[3/5] Training CliffNet (Self-Attention + Supervised Line Pooling)...")
    t_start = time.time()
    cliffnet, hist_full = _train_single(train_s, val_s, cal_s, use_attention=True, d_model=28, epochs=60, batch_size=16, lr_max=6e-3, seed=42)
    train_sec = round(time.time() - t_start, 2)
    print(f"      params={cliffnet.count_parameters():,}  train_time={train_sec}s  conformal={cliffnet.conformal}")

    print("[4/5] Running ablation (No-Attention Mean-Pool MLP) & baselines...")
    ablation, _ = _train_single(train_s, val_s, cal_s, use_attention=False, d_model=28, epochs=60, batch_size=16, lr_max=6e-3, seed=42)

    results = {
        "model": "CliffNet v1.0 (Pure-NumPy Multi-Task AST Self-Attention)",
        "parameters": cliffnet.count_parameters(),
        "train_seconds": train_sec,
        "dataset": ds_info,
        "grad_check_max_rel_err": grad_check["max_relative_error"],
        "conformal_calibration": cliffnet.conformal,
        "training_curve": hist_full,
        "in_distribution_test": {
            "CliffNet_Full": _eval_model(cliffnet, test_s),
            "Ablation_NoAttention": _eval_model(ablation, test_s),
            "Baseline_Ridge": _eval_ridge_baseline(train_s, test_s),
            "Baseline_LoopDepthHeuristic": _eval_loop_depth_heuristic(test_s),
        },
        "ood_unseen_families": {
            "CliffNet_Full": _eval_model(cliffnet, ood_s),
            "Ablation_NoAttention": _eval_model(ablation, ood_s),
            "Baseline_Ridge": _eval_ridge_baseline(train_s, ood_s),
            "Baseline_LoopDepthHeuristic": _eval_loop_depth_heuristic(ood_s),
        },
    }

    print("[5/5] Saving checkpoints, browser JS weights & benchmark report...")
    cliffnet.save_npz(os.path.join(ROOT, "weights", "cliffnet_v1.npz"))
    cliffnet.export_json(os.path.join(ROOT, "weights", "cliffnet_v1.json"))
    cliffnet.export_json(os.path.join(ROOT, "docs", "weights.json"))

    with open(os.path.join(ROOT, "benchmarks", "report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ROOT, "docs", "report_v2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    def fmt_row(name: str, m: Dict[str, object]) -> str:
        return (
            f"| {name} | {m.get('mae_alpha', '—')} | {m.get('r2_alpha', '—')} | "
            f"{m.get('mae_beta', '—')} | {m.get('big_o_acc', '—')} | {m.get('macro_f1', '—')} | "
            f"{m.get('hotspot_top1_pm1', '—')} | {m.get('conformal_cov_alpha90', '—')} |"
        )

    md = [
        "# CliffNet Benchmark Results",
        "",
        f"- **Architecture:** Multi-Task AST Self-Attention (`d_model=28`, `{cliffnet.count_parameters():,}` trainable parameters)",
        f"- **Gradient Check (finite-diff max rel error):** `{grad_check['max_relative_error']:.2e}`",
        f"- **Training Time (CPU only, pure NumPy):** `{train_sec}s`",
        f"- **Dataset:** `{ds_info['total']}` empirically profiled Python programs across `{ds_info['families']}` algorithmic & anti-pattern families",
        "",
        "## In-Distribution Held-Out Test Set",
        "",
        "| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot Loc (±1 ln) ↑ | 90% Interval Cov. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[fmt_row(k, v) for k, v in results["in_distribution_test"].items()],
        "",
        "## Out-of-Distribution (Unseen Program Families!)",
        "",
        "| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot Loc (±1 ln) ↑ | 90% Interval Cov. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[fmt_row(k, v) for k, v in results["ood_unseen_families"].items()],
        "",
    ]
    with open(os.path.join(ROOT, "benchmarks", "results_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(json.dumps(results["in_distribution_test"], indent=2))
    print(json.dumps(results["ood_unseen_families"], indent=2))


if __name__ == "__main__":
    main()
