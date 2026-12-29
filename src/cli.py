"""Phase 5 CLI: `predict <file.py> --func f --n-arg n --budget 1s` -> strict JSON on stdout."""

from __future__ import annotations

import argparse
import os
import sys

from .calibration import get_host_calibration
from .model.baselines import StaticRulesAdapter
from .model.gbdt_backend import GBDTAdapter
from .model.qwen_adapter import QwenGGUFAdapter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GBDT = os.path.join(ROOT_DIR, "models", "gbdt_ast_probe.json")
DEFAULT_GBDT_NOPROBE = os.path.join(ROOT_DIR, "models", "gbdt_no_probe.json")
DEFAULT_GGUF = os.path.join(ROOT_DIR, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")


def main() -> None:
    parser = argparse.ArgumentParser(prog="predict", description="Offline Python scaling predictor emitting strict JSON.")
    parser.add_argument("file", help="Path to Python source file")
    parser.add_argument("--func", required=True, help="Target function name")
    parser.add_argument("--n-arg", required=True, help="Designated size parameter name")
    parser.add_argument("--budget", default="1s", help="Budget string, e.g. 1s, 500ms, 256MB")
    parser.add_argument("--resource", choices=("time", "memory"), default="time")
    parser.add_argument("--backend", choices=("auto", "gbdt", "static", "qwen"), default="auto")
    parser.add_argument("--abstain-threshold", type=float, default=0.45)
    args = parser.parse_args()

    with open(args.file, "r", encoding="utf-8-sig") as f:
        source = f.read()

    cal = get_host_calibration()
    ops_per_sec = float(cal["ops_per_sec"])

    fallback = GBDTAdapter.load_json(DEFAULT_GBDT_NOPROBE) if os.path.exists(DEFAULT_GBDT_NOPROBE) else StaticRulesAdapter()
    if args.backend == "static":
        adapter = StaticRulesAdapter()
    elif args.backend == "qwen":
        adapter = QwenGGUFAdapter(DEFAULT_GGUF, expected_sha256="UNPINNED", fallback=fallback)
    else:
        adapter = fallback

    raw_json, _ = adapter.predict(
        source,
        args.n_arg,
        budget=args.budget,
        knee_resource=args.resource,
        ops_per_sec=ops_per_sec,
        probe_summary=None,
        abstain_threshold=args.abstain_threshold,
    )
    sys.stdout.write(raw_json + "\n")


if __name__ == "__main__":
    main()
