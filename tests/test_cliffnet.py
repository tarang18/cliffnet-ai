"""Unit tests for CliffNet AST parser, analytical gradients, model, API & cliff solver."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

from cliffnet.api import app
from cliffnet.model import CliffNetModel, finite_difference_grad_check
from cliffnet.parser import NODE_FEAT_DIM, parse_python_code
from cliffnet.predict import analyze_code, compute_timeout_cliff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_NPZ = os.path.join(ROOT, "weights", "cliffnet_v1.npz")
WEIGHTS_JSON = os.path.join(ROOT, "weights", "cliffnet_v1.json")


class TestCliffNet(unittest.TestCase):
    def test_gradient_check_exact(self):
        res = finite_difference_grad_check(seed=7)
        self.assertLess(res["max_relative_error"], 1e-5, f"Bad analytical gradient: {res}")

    def test_parser_detects_hidden_traps_and_memoization(self):
        trap = "def f(arr):\n    seen = []\n    for x in arr:\n        if x not in seen:\n            seen.append(x)\n"
        parsed_trap = parse_python_code(trap)
        self.assertEqual(len(parsed_trap.features[0]), NODE_FEAT_DIM)
        self.assertTrue(any(h["code"] == "linear_membership_in_loop" for h in parsed_trap.hints))

        memo = "from functools import lru_cache\ndef fib(k):\n    @lru_cache\n    def go(n):\n        return n if n<=1 else go(n-1)+go(n-2)\n    return go(k)\n"
        parsed_memo = parse_python_code(memo)
        self.assertTrue(parsed_memo.summary["has_memoized_recursion"])
        self.assertFalse(parsed_memo.summary["has_branching_recursion"])

    def test_timeout_cliff_solver(self):
        # T(n) = 1e-6 * n^2 => hits 1s at n = 1000
        self.assertEqual(compute_timeout_cliff(2.0, -6.0, 1.0), 1000)
        self.assertIsNone(compute_timeout_cliff(0.02, -5.0, 1.0))

    def test_trained_model_predictions_and_json_export(self):
        if not os.path.exists(WEIGHTS_NPZ):
            self.skipTest("Weights not trained yet")
        model = CliffNetModel.load_npz(WEIGHTS_NPZ)

        r_const = analyze_code("def f(a):\n    return a[0] + a[-1]\n", model)
        r_quad = analyze_code("def f(a):\n    s = 0\n    for i in range(len(a)):\n        for j in range(len(a)):\n            s += a[i]+a[j]\n    return s\n", model)
        r_trap = analyze_code("def f(a):\n    seen = []\n    for x in a:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)\n", model)
        r_exp = analyze_code("def f(a):\n    def fib(k):\n        if k <= 1:\n            return k\n        return fib(k-1) + fib(k-2)\n    return fib(len(a))\n", model)

        self.assertLess(r_const["runtime_exponent_alpha"], 0.6)
        self.assertGreater(r_quad["runtime_exponent_alpha"], 1.5)
        self.assertGreater(r_trap["runtime_exponent_alpha"], 1.5)
        self.assertGreater(r_exp["runtime_exponent_alpha"], 2.7)

        # Verify JSON export matches NPZ weights shape & format
        with open(WEIGHTS_JSON, "r", encoding="utf-8") as f:
            js_w = json.load(f)
        self.assertEqual(js_w["format"], "cliffnet-js-v1")
        self.assertEqual(len(js_w["feat_mean"]), NODE_FEAT_DIM)

    def test_flask_api_endpoints_and_guards(self):
        if not os.path.exists(WEIGHTS_NPZ):
            self.skipTest("Weights not trained yet")
        client = app.test_client()
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.headers.get("X-Content-Type-Options"), "nosniff")

        bad = client.post("/predict", json={"code": "def broken(:"})
        self.assertEqual(bad.status_code, 400)

        ok = client.post("/predict", json={"code": "def f(a):\n    return sorted(a)\n"})
        self.assertEqual(ok.status_code, 200)
        data = ok.get_json()
        self.assertIn("runtime_exponent_alpha", data)
        self.assertIn("timeout_cliffs", data)


if __name__ == "__main__":
    unittest.main()
