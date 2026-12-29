"""Unit tests for v4.2/v5 features: Speedscope, HTML report, PR bot Markdown, badges, profilers, history & Ollama bridge."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from src.exporters import (
    build_pr_comment_markdown,
    contract_to_speedscope,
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
from src.model.ollama_bridge import _validate_local_url, check_ollama_available
from src.profiler_ext import profile_native_vs_python, profile_threads


class TestExportersAndProfilers(unittest.TestCase):
    def test_contract_speedscope(self) -> None:
        contract = {
            "time": {"class": "O(n**2)"},
            "space": {"class": "O(n)"},
            "blame": [
                {"line": 4, "role": "dominant", "resource": "time", "class": "O(n**2)", "share": 0.72},
                {"line": 5, "role": "contributing", "resource": "time", "class": "O(n)", "share": 0.28},
            ],
        }
        sc = contract_to_speedscope(contract, profile_name="demo:f")
        self.assertEqual(sc["version"], "0.1.0")
        self.assertEqual(len(sc["shared"]["frames"]), 3)
        self.assertEqual(len(sc["profiles"][0]["samples"]), 2)
        self.assertAlmostEqual(sc["profiles"][0]["endValue"], 1000.0, delta=0.5)

    def test_scan_speedscope_and_html_and_badge(self) -> None:
        rows = [
            {"file": "a/foo.py", "big_o": "O(n)", "alpha": 1.0, "beta": 0.5, "cc": 2, "mi": 88.0, "risk": "low"},
            {"file": "b/<bad>.py", "big_o": "O(n^2)", "alpha": 2.0, "beta": 1.0, "cc": 5, "mi": 62.0, "risk": "high"},
        ]
        sc = scan_results_to_speedscope(rows)
        self.assertEqual(sc["version"], "0.1.0")
        self.assertEqual(len(sc["profiles"][0]["weights"]), 2)

        badge = make_shields_badge("O(n log n)", passing=True)
        self.assertIn("img.shields.io", badge["url"])
        self.assertTrue(badge["markdown"].startswith("[![CliffNet Complexity]"))

        html_out = render_html_repo_report(rows, history=[{"commit": "abc1234", "avg_alpha": 1.5}])
        self.assertIn("<!doctype html>", html_out.lower())
        self.assertIn("&lt;bad&gt;.py", html_out)
        self.assertNotIn("<bad>.py", html_out)

    def test_pr_comment_markdown(self) -> None:
        rows = [{"file": "x.py", "big_o": "O(n^2)", "alpha": 2.0, "beta": 1.0, "cc": 4, "mi": 70.0, "risk": "high"}]
        diff = {"regressions": [{"file": "x.py", "before": "O(n)", "after": "O(n^2)", "delta_alpha": 1.0}], "improvements": []}
        md = build_pr_comment_markdown(rows, rows, fail_above="O(n log n)", diff_report=diff)
        self.assertIn("<!-- cliffnet-ai-bot -->", md)
        self.assertIn("FAILED", md)
        self.assertIn("Regressions vs Baseline", md)

    def test_history_baseline_roundtrip_and_diff(self) -> None:
        rows_before = [
            {"file": "mod.py", "big_o": "O(n)", "alpha": 1.0, "beta": 0.4, "cc": 2},
            {"file": "fast.py", "big_o": "O(n^2)", "alpha": 2.0, "beta": 1.0, "cc": 4},
        ]
        rows_after = [
            {"file": "mod.py", "big_o": "O(n^2)", "alpha": 2.0, "beta": 0.9, "cc": 3},
            {"file": "fast.py", "big_o": "O(n)", "alpha": 1.0, "beta": 0.9, "cc": 3},
        ]
        s0 = summarize_scan(rows_before, commit="1111111")
        s1 = summarize_scan(rows_after, commit="2222222")
        diff = compare_baseline(s0, s1)
        self.assertTrue(diff["has_regression"])
        self.assertEqual(diff["regressions"][0]["file"], "mod.py")
        self.assertEqual(diff["improvements"][0]["file"], "fast.py")

        with tempfile.TemporaryDirectory() as td:
            bp = os.path.join(td, "baseline.json")
            hp = os.path.join(td, "history.jsonl")
            save_baseline(s0, bp)
            self.assertEqual(load_baseline(bp)["commit"], "1111111")
            append_history(s0, hp)
            append_history(s1, hp)
            hist = load_history(hp)
            self.assertEqual(len(hist), 2)
            self.assertNotIn("files", hist[0])

    def test_native_and_thread_profilers(self) -> None:
        def work(xs: list[int]) -> int:
            return sum(sorted(xs))

        data = list(range(1500, 0, -1))
        nat = profile_native_vs_python(work, data)
        self.assertAlmostEqual(nat["native_share"] + nat["python_share"], 1.0, delta=0.01)
        self.assertIn("top_native_calls", nat)

        thr = profile_threads(lambda xs: sum(xs), (data,), n_threads=2, repeats=1)
        self.assertIn(thr["verdict"], {"parallel_scaling", "moderate_contention", "gil_or_lock_bound"})
        self.assertGreaterEqual(thr["contention_score"], 0.0)
        self.assertLessEqual(thr["contention_score"], 1.0)

    def test_ollama_loopback_guard(self) -> None:
        with self.assertRaises(ValueError):
            _validate_local_url("https://example.com:11434")
        self.assertEqual(_validate_local_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        res = check_ollama_available("http://127.0.0.1:1", timeout_s=0.3)
        self.assertFalse(res["available"])


if __name__ == "__main__":
    unittest.main()
