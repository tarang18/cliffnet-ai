"""Command-line interface for CliffNet."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .model import CliffNetModel
from .predict import analyze_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "cliffnet_v1.npz")


def _fmt_n(val) -> str:
    if val is None:
        return "No cliff"
    if val >= 1_000_000_000:
        return f"{val / 1e9:.1f}B"
    if val >= 1_000_000:
        return f"{val / 1e6:.1f}M"
    if val >= 1_000:
        return f"{val / 1e3:.1f}K"
    return str(val)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cliffnet",
        description="Predict empirical runtime/memory scaling laws, timeout cliffs, and bottleneck lines of Python code.",
    )
    parser.add_argument("file", nargs="?", help="Path to Python file (omit to read from stdin)")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to CliffNet .npz weights file")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON report")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            source = f.read()
    else:
        source = sys.stdin.read()

    if not source.strip():
        parser.error("No Python source code provided.")

    model = CliffNetModel.load_npz(args.weights)
    report = analyze_code(source, model)

    if args.json:
        print(json.dumps(report, indent=2))
        return

    lo_a, hi_a = report["alpha_90_interval"]
    lo_b, hi_b = report["beta_90_interval"]
    print("=" * 64)
    print(f"CliffNet Analysis  |  Risk: {report['risk_level'].upper()}  |  {report['inference_ms']} ms")
    print("=" * 64)
    print(f"Predicted Big-O    : {report['big_o']}  ({report['confidence'] * 100:.1f}% confidence)")
    print(f"Runtime exponent α : {report['runtime_exponent_alpha']:.2f}  (90% band: [{lo_a:.2f}, {hi_a:.2f}])")
    print(f"Memory exponent β  : {report['memory_exponent_beta']:.2f}  (90% band: [{lo_b:.2f}, {hi_b:.2f}])")
    print("\nTimeout Cliffs (predicted input size N*):")
    for budget, vals in report["timeout_cliffs"].items():
        print(
            f"  {budget:>5} SLA  ->  median {_fmt_n(vals['median_n']):>9}  "
            f"(conservative {_fmt_n(vals['conservative_n'])}, optimistic {_fmt_n(vals['optimistic_n'])})"
        )
    print("\nTop Hotspot Lines (Attention Attribution):")
    for h in report["hotspot_lines"][:3]:
        print(f"  L{h['line']:<3} ({h['attention'] * 100:5.1f}%)  {h['code']}")
    if report["optimization_hints"]:
        print("\nOptimization Hints:")
        for hint in report["optimization_hints"]:
            print(f"  [{hint['severity'].upper()}] L{hint['line']}: {hint['message']}")
    print("=" * 64)


if __name__ == "__main__":
    main()
