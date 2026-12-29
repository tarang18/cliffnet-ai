"""Phase 2 dataset builder: mines 4 repos + stdlib + 30 adversarial seeds, AST-dedupes,
runs oracle-v2.0.0 in parallel subprocesses, splits STRICTLY by repo, and writes
dataset.jsonl + no_probe_dataset.jsonl + splits.json + mining_report.json.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List

from .dedup_split import dedupe_by_ast, split_by_repo
from .features import build_probe_summary_from_oracle, extract_features
from .mine_repos import mine_all_candidates
from ..oracle import ORACLE_VERSION
from ..oracle.harness import probe_and_label

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT_DIR, "data", "v4")
CACHE_PATH = os.path.join(OUT_DIR, "oracle_cache.jsonl")


def _load_cache() -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if row.get("oracle_version") == ORACLE_VERSION and row.get("ast_hash"):
                        cache[row["ast_hash"]] = row
                except Exception:
                    continue
    return cache


def _run_one(item: Dict[str, Any], seed: int) -> Dict[str, Any]:
    # Use 6 strategies for adversarial seeds & 3 representative strategies? NO — follow spec: all 6 strategies!
    # Keep repeats_k=3 and call_timeout_s=0.35 so parallel mining finishes cleanly within minutes.
    res = probe_and_label(
        item["id"],
        item["source"],
        item["func_name"],
        item["input_spec"],
        repeats_k=3,
        seed=seed,
        call_timeout_s=0.35,
        memory_cap_mb=128,
    )
    res["repo"] = item["repo"]
    res["origin_file"] = item.get("origin_file", "")
    res["ast_hash"] = item["ast_hash"]
    return res


def build_v4_dataset(per_repo_limit: int = 150, max_workers: int = 3, seed: int = 42, use_cache: bool = True) -> Dict[str, Any]:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    cands, mine_report = mine_all_candidates(per_repo_limit=per_repo_limit)
    deduped, dups_removed = dedupe_by_ast(cands)
    print(f"[phase2] Mined {len(cands)} pure candidates across {len(mine_report['repos'])+1} sources; deduped to {len(deduped)} (removed {dups_removed} AST duplicates).")

    cache = _load_cache() if use_cache else {}
    todo = [(i, it) for i, it in enumerate(deduped) if it["ast_hash"] not in cache]
    print(f"[phase2] Cache hits={len(deduped) - len(todo)}, probing {len(todo)} functions with {max_workers} workers...")

    new_rows: List[Dict[str, Any]] = []
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_one, it, seed + i * 17): it for i, it in todo}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                done += 1
                row = fut.result()
                new_rows.append(row)
                cache[row["ast_hash"]] = row
                if done % 25 == 0 or done == len(todo):
                    st = sum(1 for r in new_rows if r.get("stable"))
                    print(f"  [probe {done}/{len(todo)}] stable_so_far={st}/{len(new_rows)} elapsed={time.time()-t0:.1f}s")
        # Append cache atomically
        with open(CACHE_PATH, "w", encoding="utf-8") as cf:
            for r in cache.values():
                cf.write(json.dumps(r) + "\n")

    all_probed = [cache[it["ast_hash"]] for it in deduped if it["ast_hash"] in cache]
    stable_rows = [r for r in all_probed if r.get("stable") and r.get("time_class") and r.get("space_class")]
    unstable_rows = [r for r in all_probed if not r.get("stable")]

    repo_split = split_by_repo(stable_rows)
    split_counts: Counter[str] = Counter()
    dataset_rows: List[Dict[str, Any]] = []
    no_probe_rows: List[Dict[str, Any]] = []

    for r in stable_rows:
        sp = repo_split[r["repo"]]
        split_counts[sp] += 1
        ps = build_probe_summary_from_oracle(r)
        has_m = bool(r.get("input_spec", {}).get("has_m", False))
        f_with = extract_features(r["source"], ps, use_probe=True, has_m=has_m)
        f_none = extract_features(r["source"], None, use_probe=False, has_m=has_m)

        rec = {
            **r,
            "split": sp,
            "probe_summary": ps,
            "ast_summary": {
                "max_loop_depth": f_with["max_loop_depth"],
                "builtin_hints": f_with["builtin_hints"],
                "n_lines": len(f_with["line_nos"]),
            },
        }
        dataset_rows.append(rec)
        no_probe_rows.append({
            "function_id": r["function_id"],
            "repo": r["repo"],
            "split": sp,
            "ast_hash": r["ast_hash"],
            "n_param": r["n_param"],
            "time_class": r["time_class"],
            "space_class": r["space_class"],
            "coef_time": r["coef_time"],
            "coef_mem": r["coef_mem"],
            "r2": r["r2"],
            "line_labels": r["line_labels"],
            "stable": r["stable"],
            "oracle_version": r["oracle_version"],
            "global_vec_no_probe": [float(x) for x in f_none["global_vec"].tolist()],
            "max_loop_depth": f_none["max_loop_depth"],
            "builtin_hints": f_none["builtin_hints"],
        })

    ds_path = os.path.join(OUT_DIR, "dataset.jsonl")
    np_path = os.path.join(OUT_DIR, "no_probe_dataset.jsonl")
    with open(ds_path, "w", encoding="utf-8") as f:
        for r in dataset_rows:
            f.write(json.dumps(r) + "\n")
    with open(np_path, "w", encoding="utf-8") as f:
        for r in no_probe_rows:
            f.write(json.dumps(r) + "\n")

    splits_out = {
        "policy": "by_repo_never_by_function",
        "repo_to_split": repo_split,
        "counts": dict(split_counts),
        "repos_per_split": {sp: sorted([rp for rp, s in repo_split.items() if s == sp]) for sp in ("train", "val", "cal", "test")},
    }
    with open(os.path.join(OUT_DIR, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits_out, f, indent=2)

    time_dist = Counter(r["time_class"] for r in stable_rows)
    space_dist = Counter(r["space_class"] for r in stable_rows)
    mining_out = {
        **mine_report,
        "ast_duplicates_removed": dups_removed,
        "deduped_total": len(deduped),
        "probed_total": len(all_probed),
        "stable_kept": len(stable_rows),
        "unstable_or_failed_excluded": len(unstable_rows),
        "split_counts": dict(split_counts),
        "time_class_dist": dict(time_dist),
        "space_class_dist": dict(space_dist),
        "elapsed_s": round(time.time() - t0, 2),
        # Explicitly list unstable / failed hard examples (never silently dropped!)
        "unstable_examples": [
            {"id": u["function_id"], "repo": u["repo"], "repeat_classes": u.get("repeat_classes"), "errors": u.get("errors", [])[:2]}
            for u in unstable_rows[:80]
        ],
    }
    with open(os.path.join(OUT_DIR, "mining_report.json"), "w", encoding="utf-8") as f:
        json.dump(mining_out, f, indent=2)

    print(f"[phase2] DONE in {mining_out['elapsed_s']}s: stable={len(stable_rows)}, unstable={len(unstable_rows)}, splits={dict(split_counts)}")
    print(f"[phase2] Time dist: {dict(time_dist)}")
    print(f"[phase2] Space dist: {dict(space_dist)}")
    return mining_out


if __name__ == "__main__":
    build_v4_dataset(per_repo_limit=140, max_workers=3, seed=42)
