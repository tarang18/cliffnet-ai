"""End-to-end tests for src/ pipeline: NNLS, schema, calibration, dedup, repo split, oracle repeatability, CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

import numpy as np

from src.calibration import measure_host_ops_per_sec, ops_coef_to_seconds_coef
from src.data.dedup_split import ast_hash
from src.model.baselines import StaticRulesAdapter
from src.oracle.nnls import nnls, select_class_nnls
from src.schema import emit_contract_json, validate_contract

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCliffNetSrcPipeline(unittest.TestCase):
    def test_nnls_and_basis_selection(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        x_true = np.array([0.0, 2.5])
        x_hat, resid = nnls(A, A @ x_true)
        self.assertLess(resid, 1e-10)
        self.assertTrue(np.allclose(x_hat, x_true, atol=1e-9))

        ns = [16, 40, 100, 240]
        self.assertEqual(select_class_nnls(ns, [2 * n * n + 5 for n in ns])["class"], "O(n**2)")
        self.assertEqual(select_class_nnls(ns, [500, 420, 390, 380], abs_flat_floor=200.0)["class"], "O(1)")

    def test_schema_contract_and_abstention(self):
        raw, obj = emit_contract_json(
            size_parameter="n", time_class="O(n**2)", coef_ops=3.1, time_r2=0.99,
            space_class="O(n)", coef_bytes=36.0, space_r2=0.98, budget="1s",
            ops_per_sec=1e7, blame_items=[{"line": 14, "role": "dominant", "resource": "time", "class": "O(n**2)", "share": 0.87, "confidence": 0.91}],
            confidence=0.83, abstain_threshold=0.5,
        )
        ok, errs = validate_contract(json.loads(raw))
        self.assertTrue(ok, errs)
        self.assertFalse(obj["abstain"])
        _, abst = emit_contract_json(
            size_parameter="n", time_class="O(n)", coef_ops=1.0, time_r2=0.2,
            space_class="O(1)", coef_bytes=64.0, space_r2=0.2, confidence=0.2, abstain_threshold=0.45,
        )
        self.assertTrue(abst["abstain"])
        self.assertFalse(validate_contract({"size_parameter": "n"})[0])

    def test_calibration_kernel_positive(self):
        ops = measure_host_ops_per_sec(iterations=10_000, trials=3)
        self.assertGreater(ops, 1e4)
        self.assertGreater(ops_coef_to_seconds_coef(10.0, ops), 0.0)

    def test_ast_hash_normalizes_names_and_docs(self):
        s1 = "def foo(a):\n    '''hi'''\n    x = 0\n    for i in a:\n        x += i\n    return x\n"
        s2 = "def bar(arr):\n    total = 0\n    for v in arr:\n        total += v\n    return total\n"
        self.assertEqual(ast_hash(s1), ast_hash(s2))

    def test_static_adapter_contract(self):
        _, obj = StaticRulesAdapter().predict("def f(arr):\n    return sorted(arr)\n", "arr", budget="1s")
        ok, errs = validate_contract(obj)
        self.assertTrue(ok, errs)

    def test_splits_zero_repo_leakage_and_results_budget(self):
        sp_path = os.path.join(ROOT_DIR, "data", "v4", "splits.json")
        res_path = os.path.join(ROOT_DIR, "results", "results.json")
        if not (os.path.exists(sp_path) and os.path.exists(res_path)):
            self.skipTest("Run scripts/reproduce.py first")
        with open(sp_path, "r", encoding="utf-8") as f:
            sp = json.load(f)
        rs = sp["repos_per_split"]
        for a in ("train", "val", "cal"):
            self.assertEqual(len(set(rs[a]) & set(rs["test"])), 0)
        with open(res_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        for row in res["rows"]:
            if row.get("status") == "measured":
                self.assertEqual(row["schema_valid_rate"], 1.0)
                self.assertLessEqual(row["latency_p95_ms"], 2000.0)
                self.assertLessEqual(row["peak_rss_mb"], 2048.0)
                self.assertGreater(row["peak_rss_mb"], 0.0)

    def test_cli_predict_stdout_strict_json(self):
        sample = os.path.join(ROOT_DIR, "cliffnet", "optimizer.py")
        proc = subprocess.run(
            [sys.executable, "-m", "src.cli", sample, "--func", "auto_optimize_python", "--n-arg", "source", "--budget", "1s", "--backend", "static"],
            capture_output=True, text=True, cwd=ROOT_DIR, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        obj = json.loads(proc.stdout.strip())
        ok, errs = validate_contract(obj)
        self.assertTrue(ok, errs)


if __name__ == "__main__":
    unittest.main()
