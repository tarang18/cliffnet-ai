"""CliffNet v2 CLI — single file analysis, directory CI scanner, auto-fix diff & CPU calibration."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from .lm import CliffLM
from .model import CliffNetModel
from .parser import CLASSES
from .predict import analyze_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "cliffnet_v1.npz")
DEFAULT_LM = os.path.join(ROOT, "weights", "clifflm_v1.npz")

CALIBRATION_SNIPPET = '''# Paste into your project to measure real (alpha, log10_c, R^2) on YOUR CPU:
import math, time
def cliffnet_calibrate(fn, build_input, sizes=(200, 600, 1800, 5000)):
    xs, ys = [], []
    for n in sizes:
        fn(build_input(n))
        t0 = time.perf_counter_ns()
        fn(build_input(n))
        dt = max((time.perf_counter_ns() - t0) / 1e9, 1e-6)
        xs.append(math.log10(n)); ys.append(math.log10(dt))
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    alpha = sum((x-mx)*(y-my) for x,y in zip(xs,ys)) / sum((x-mx)**2 for x in xs)
    log10_c = my - alpha * mx
    print(f"alpha={alpha:.3f}  log10_c={log10_c:.3f}")
'''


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


def _rank_class(big_o: str) -> int:
    return CLASSES.index(big_o) if big_o in CLASSES else 2


def _collect_py_files(target_dir: str) -> List[str]:
    files = []
    for root, dirs, names in os.walk(target_dir):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "node_modules", ".venv", "venv"}]
        for name in names:
            if name.endswith(".py"):
                files.append(os.path.join(root, name))
    return sorted(files)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cliffnet",
        description="CliffNet AI v2 — Scaling laws, timeout cliffs, CliffLM reasoning, static metrics & CI gate.",
    )
    parser.add_argument("files", nargs="*", help="Python file path(s) (omit to read stdin; 2+ files run multi-file scan)")
    parser.add_argument("--scan", help="Scan all .py files in a directory (CI mode)")
    parser.add_argument("--fail-above", choices=CLASSES, help="Exit 1 if any file exceeds this Big-O tier")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to CliffNet .npz checkpoint")
    parser.add_argument("--lm-weights", default=DEFAULT_LM, help="Path to CliffLM .npz checkpoint")
    parser.add_argument("--diff-fix", action="store_true", help="Print unified diff for auto-optimized code")
    parser.add_argument("--calibrate-snippet", action="store_true", help="Print CPU self-calibration snippet")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON report")
    parser.add_argument("--format", choices=("text", "json", "sarif", "speedscope", "markdown"), default="text", help="Output format")
    parser.add_argument("--save-baseline", help="Write baseline snapshot JSON during --scan")
    parser.add_argument("--append-history", help="Append commit snapshot row to history JSONL during --scan")
    parser.add_argument("--compare-baseline", help="Compare --scan against saved baseline JSON")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any file regressed vs --compare-baseline")
    parser.add_argument("--export-html", help="Write standalone HTML repository complexity explorer report")
    parser.add_argument("--badge", action="store_true", help="Print Shields.io complexity badge Markdown")
    parser.add_argument("--fix-all-preview", action="store_true", help="Show unified auto-fix diffs across all scanned files (read-only)")
    args = parser.parse_args()

    if args.calibrate_snippet:
        print(CALIBRATION_SNIPPET)
        return

    model = CliffNetModel.load_npz(args.weights)
    lm = CliffLM.load_npz(args.lm_weights) if os.path.exists(args.lm_weights) else None

    explicit_multi = (not args.scan) and len(args.files) > 1
    if args.scan or explicit_multi:
        from src.exporters import (
            build_pr_comment_markdown,
            make_shields_badge,
            render_html_repo_report,
            scan_results_to_speedscope,
        )
        from src.history import (
            append_history,
            compare_baseline,
            load_baseline,
            load_history,
            save_baseline,
            summarize_scan,
        )

        scan_root = args.scan if args.scan else os.getcwd()
        files = _collect_py_files(args.scan) if args.scan else [p for p in args.files if p.endswith(".py") and os.path.isfile(p)]
        threshold = _rank_class(args.fail_above) if args.fail_above else 99
        results = []
        failed = []
        fix_previews = []
        for fp in files:
            try:
                with open(fp, "r", encoding="utf-8-sig") as f:
                    src = f.read()
                rep = analyze_code(src, model, lm=None, include_auto_fix=args.fix_all_preview)
                rel = os.path.relpath(fp, scan_root)
                row = {
                    "file": rel,
                    "big_o": rep["big_o"],
                    "alpha": rep["runtime_exponent_alpha"],
                    "beta": rep["memory_exponent_beta"],
                    "risk": rep["risk_level"],
                    "mi": rep["static_metrics"]["maintainability_index"],
                    "cc": rep["static_metrics"]["cyclomatic"],
                }
                results.append(row)
                if _rank_class(rep["big_o"]) > threshold:
                    failed.append(row)
                if args.fix_all_preview and rep.get("auto_fix", {}).get("changed"):
                    fix_previews.append((rel, rep["auto_fix"]))
            except Exception as exc:
                results.append({"file": fp, "error": str(exc)})

        snapshot = summarize_scan(results)
        if args.save_baseline:
            save_baseline(snapshot, args.save_baseline)
        if args.append_history:
            append_history(snapshot, args.append_history)
        diff_report = None
        if args.compare_baseline:
            if os.path.exists(args.compare_baseline):
                diff_report = compare_baseline(load_baseline(args.compare_baseline), snapshot)
            else:
                print(f"[WARN] Baseline file not found: {args.compare_baseline}", file=sys.stderr)
        if args.export_html:
            hist = load_history(args.append_history) if args.append_history else []
            html_doc = render_html_repo_report(results, history=hist)
            os.makedirs(os.path.dirname(os.path.abspath(args.export_html)), exist_ok=True)
            with open(args.export_html, "w", encoding="utf-8") as hf:
                hf.write(html_doc)

        if args.badge:
            print(make_shields_badge(snapshot["worst_big_o"], passing=(len(failed) == 0))["markdown"])
        elif args.fix_all_preview:
            print(f"CliffNet Auto-Fix Preview ({len(fix_previews)} file(s) with safe optimizations):")
            for rel, af in fix_previews:
                print(f"\n=== {rel} ({', '.join(af.get('applied_fixes', []))}) ===")
                if af.get("diff"):
                    print(af["diff"])
        elif args.format == "sarif":
            sarif = {
                "version": "2.1.0",
                "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
                "runs": [{
                    "tool": {"driver": {"name": "CliffNet AI", "version": "4.3.0", "informationUri": "https://tarang18.github.io/cliffnet-ai/"}},
                    "results": [
                        {
                            "ruleId": f"cliffnet/{r['big_o']}",
                            "level": "error" if r in failed else "warning",
                            "message": {"text": f"{r['file']}: predicted {r['big_o']} (alpha={r['alpha']:.2f}, beta={r['beta']:.2f}, CC={r['cc']}, MI={r['mi']})"},
                            "locations": [{"physicalLocation": {"artifactLocation": {"uri": r["file"].replace("\\", "/")}, "region": {"startLine": 1}}}],
                        }
                        for r in results if "error" not in r and (r in failed or _rank_class(r["big_o"]) >= 4)
                    ],
                }],
            }
            print(json.dumps(sarif, indent=2))
        elif args.format == "speedscope":
            print(json.dumps(scan_results_to_speedscope(results, profile_name=f"cliffnet:{args.scan}"), indent=2))
        elif args.format == "markdown":
            print(build_pr_comment_markdown(results, failed, fail_above=args.fail_above, diff_report=diff_report))
        elif args.json or args.format == "json":
            payload = {"scanned": len(results), "failed": len(failed), "summary": snapshot, "results": results}
            if diff_report:
                payload["diff"] = diff_report
            print(json.dumps(payload, indent=2))
        else:
            print(f"CliffNet CI Scan ({len(results)} files):")
            for r in results:
                if "error" in r:
                    print(f"  [ERR]  {r['file']}: {r['error']}")
                else:
                    flag = "FAIL" if r in failed else "PASS"
                    print(f"  [{flag}] {r['file']:<36} {r['big_o']:<10} a={r['alpha']:.2f} b={r['beta']:.2f} CC={r['cc']} MI={r['mi']}")
            if diff_report:
                print(f"  [DIFF] regressions={len(diff_report['regressions'])} improvements={len(diff_report['improvements'])}")
        if failed or (args.fail_on_regression and diff_report and diff_report["has_regression"]):
            sys.exit(1)
        return

    single_file = args.files[0] if args.files else None
    if single_file:
        with open(single_file, "r", encoding="utf-8-sig") as f:
            source = f.read()
    else:
        source = sys.stdin.read().lstrip("\ufeff")

    if not source.strip():
        parser.error("No Python source code provided.")

    report = analyze_code(source, model, lm=lm)

    if args.format == "sarif":
        target_uri = (single_file or "stdin.py").replace("\\", "/")
        top_line = int(report["hotspot_lines"][0]["line"]) if report.get("hotspot_lines") else 1
        sarif = {
            "version": "2.1.0",
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [{
                "tool": {"driver": {"name": "CliffNet AI", "version": "4.3.0", "informationUri": "https://tarang18.github.io/cliffnet-ai/"}},
                "results": [{
                    "ruleId": f"cliffnet/{report['big_o']}",
                    "level": "error" if report["risk_level"] in {"high", "critical"} else "warning",
                    "message": {
                        "text": (
                            f"{target_uri}: predicted {report['big_o']} "
                            f"(alpha={report['runtime_exponent_alpha']:.2f}, beta={report['memory_exponent_beta']:.2f}, "
                            f"CC={report['static_metrics']['cyclomatic']}, MI={report['static_metrics']['maintainability_index']})"
                        )
                    },
                    "locations": [{"physicalLocation": {"artifactLocation": {"uri": target_uri}, "region": {"startLine": top_line}}}],
                }],
            }],
        }
        print(json.dumps(sarif, indent=2))
        return

    if args.format == "markdown":
        from src.exporters import build_pr_comment_markdown
        row = {
            "file": single_file or "stdin.py",
            "big_o": report["big_o"],
            "alpha": report["runtime_exponent_alpha"],
            "beta": report["memory_exponent_beta"],
            "risk": report["risk_level"],
            "mi": report["static_metrics"]["maintainability_index"],
            "cc": report["static_metrics"]["cyclomatic"],
        }
        failed_single = [row] if args.fail_above and _rank_class(report["big_o"]) > _rank_class(args.fail_above) else []
        print(build_pr_comment_markdown([row], failed_single, fail_above=args.fail_above))
        return

    if args.format == "speedscope":
        from src.exporters import contract_to_speedscope
        fake_contract = {
            "time": {"class": report["big_o"]},
            "space": {"class": "O(n)" if report["memory_exponent_beta"] >= 0.4 else "O(1)"},
            "blame": [
                {"line": h["line"], "role": "dominant" if i == 0 else "contributing", "resource": "time", "class": report["big_o"], "share": h["attention"]}
                for i, h in enumerate(report["hotspot_lines"])
            ],
        }
        print(json.dumps(contract_to_speedscope(fake_contract, profile_name=single_file or "stdin"), indent=2))
        return

    if args.json or args.format == "json":
        print(json.dumps(report, indent=2))
        return

    lo_a, hi_a = report["alpha_90_interval"]
    lo_b, hi_b = report["beta_90_interval"]
    sm = report["static_metrics"]
    print("=" * 68)
    print(f"CliffNet AI v2  |  Risk: {report['risk_level'].upper()}  |  Trust: {report['trust_tier'].upper()}  |  {report['inference_ms']} ms")
    print("=" * 68)
    print(f"Predicted Big-O    : {report['big_o']}  ({report['calibrated_confidence'] * 100:.1f}% calibrated conf, entropy={report['predictive_entropy']:.2f})")
    print(f"Runtime exponent α : {report['runtime_exponent_alpha']:.2f}  (90% band: [{lo_a:.2f}, {hi_a:.2f}])")
    print(f"Memory exponent β  : {report['memory_exponent_beta']:.2f}  (90% band: [{lo_b:.2f}, {hi_b:.2f}])")
    print(f"Code Metrics       : CC={sm['cyclomatic']} ({sm['cyclomatic_grade']}) | Cognitive={sm['cognitive']} | MI={sm['maintainability_index']} ({sm['maintainability_grade']}) | Halstead={sm['halstead_volume']}")
    if report.get("reasoning"):
        print(f"\nCliffLM <think>    : {report['reasoning']['think']}")
        print(f"CliffLM <answer>   : {report['reasoning']['answer']}")
    print("\nTimeout Cliffs (predicted input size N*):")
    for budget, vals in report["timeout_cliffs"].items():
        print(
            f"  {budget:>5} SLA  ->  median {_fmt_n(vals['median_n']):>9}  "
            f"(conservative {_fmt_n(vals['conservative_n'])}, optimistic {_fmt_n(vals['optimistic_n'])})"
        )
    print("\nTop Hotspot Lines (Attention Attribution):")
    for h in report["hotspot_lines"][:3]:
        print(f"  L{h['line']:<3} ({h['attention'] * 100:5.1f}%)  {h['code']}")
    if report.get("auto_fix", {}).get("changed"):
        af = report["auto_fix"]
        sp = f"  (~{af['speedup_at_10k']}x faster at N=10K)" if af.get("speedup_at_10k") else ""
        print(f"\nAuto-Fix Available : {report['big_o']} -> {af.get('after_big_o', '?')}{sp}")
        for fx in af["applied_fixes"]:
            print(f"  • {fx}")
        if args.diff_fix and af.get("diff"):
            print("\n" + af["diff"])
    if report["optimization_hints"]:
        print("\nOptimization Hints:")
        for hint in report["optimization_hints"]:
            print(f"  [{hint['severity'].upper()}] L{hint['line']}: {hint['message']}")
    print("=" * 68)

    if args.fail_above and _rank_class(report["big_o"]) > _rank_class(args.fail_above):
        sys.exit(1)


if __name__ == "__main__":
    main()
