"""Cross-commit longitudinal complexity tracking, baselines & regression diffs (CodSpeed-style for Big-O)."""

from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
from typing import Any, Dict, List, Optional

RANK_ORDER = {
    "O(1)": 0, "O(log n)": 1, "O(n)": 2, "O(n log n)": 3,
    "O(n^2)": 4, "O(n**2)": 4, "O(n^3)": 5, "O(n**3)": 5,
    "O(2^n)": 6, "O(2**n)": 6, "O(n!)": 7,
}


def get_git_commit_sha(cwd: Optional[str] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def summarize_scan(results: List[Dict[str, Any]], *, commit: Optional[str] = None) -> Dict[str, Any]:
    valid = [r for r in results if "error" not in r]
    counts: Dict[str, int] = {}
    alphas: List[float] = []
    betas: List[float] = []
    max_rank = 0
    worst_cls = "O(1)"
    files_map: Dict[str, Dict[str, Any]] = {}

    for r in valid:
        cls = str(r.get("big_o", "O(n)"))
        rel = str(r.get("file", "")).replace("\\", "/")
        counts[cls] = counts.get(cls, 0) + 1
        a = float(r.get("alpha", 0.0))
        b = float(r.get("beta", 0.0))
        alphas.append(a)
        betas.append(b)
        rk = RANK_ORDER.get(cls, 2)
        if rk > max_rank:
            max_rank = rk
            worst_cls = cls
        files_map[rel] = {"big_o": cls, "rank": rk, "alpha": round(a, 3), "beta": round(b, 3), "cc": int(r.get("cc", 1))}

    return {
        "commit": commit or get_git_commit_sha(),
        "date": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(valid),
        "worst_big_o": worst_cls,
        "max_rank": max_rank,
        "avg_alpha": round(sum(alphas) / len(alphas), 3) if alphas else 0.0,
        "avg_beta": round(sum(betas) / len(betas), 3) if betas else 0.0,
        "big_o_counts": counts,
        "files": files_map,
    }


def save_baseline(snapshot: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)


def load_baseline(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_history(snapshot: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    compact = {k: v for k, v in snapshot.items() if k != "files"}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(compact) + "\n")


def load_history(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def compare_baseline(baseline: Dict[str, Any], current: Dict[str, Any], *, alpha_tol: float = 0.20) -> Dict[str, Any]:
    """Compares current scan snapshot against baseline, surfacing asymptotic regressions & improvements."""
    b_files = baseline.get("files", {})
    c_files = current.get("files", {})
    regressions: List[Dict[str, Any]] = []
    improvements: List[Dict[str, Any]] = []
    added: List[str] = []

    for fp, cur in sorted(c_files.items()):
        prev = b_files.get(fp)
        if not prev:
            added.append(fp)
            continue
        da = round(float(cur["alpha"]) - float(prev["alpha"]), 3)
        if int(cur["rank"]) > int(prev["rank"]) or da > alpha_tol:
            regressions.append({
                "file": fp,
                "before": prev["big_o"],
                "after": cur["big_o"],
                "delta_alpha": da,
            })
        elif int(cur["rank"]) < int(prev["rank"]) or da < -alpha_tol:
            improvements.append({
                "file": fp,
                "before": prev["big_o"],
                "after": cur["big_o"],
                "delta_alpha": da,
            })

    return {
        "baseline_commit": baseline.get("commit", "unknown"),
        "current_commit": current.get("commit", "unknown"),
        "regressions": regressions,
        "improvements": improvements,
        "added_files": added,
        "has_regression": len(regressions) > 0,
    }
