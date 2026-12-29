"""One-command reproducer: Phase 1 acceptance -> Phase 2 dataset -> Phase 3/4 train & eval -> results/RESULTS.md."""

from __future__ import annotations

import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data.build_dataset import build_v4_dataset
from src.eval.run_eval import run_evaluation
from src.oracle.hand_adjudicated import run_acceptance


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate dataset, trained models, and results/RESULTS.md from scratch.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-repo-limit", type=int, default=140)
    ap.add_argument("--skip-phase1", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    if not args.skip_phase1:
        run_acceptance(seed=args.seed, save_path=os.path.join(ROOT_DIR, "results", "phase1_hand_adjudicated.json"))
    build_v4_dataset(per_repo_limit=args.per_repo_limit, max_workers=3, seed=args.seed, use_cache=not args.no_cache)
    run_evaluation(seed=args.seed)


if __name__ == "__main__":
    main()
