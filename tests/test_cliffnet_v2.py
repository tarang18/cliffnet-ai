"""Unit tests for CliffNet v2 calibration, CliffLM causal Transformer, metrics & auto-optimizer."""

from __future__ import annotations

import os
import unittest

from cliffnet.lm import CliffLM, build_reasoning_prompt_tokens, finite_difference_lm_grad_check
from cliffnet.metrics import compute_code_metrics
from cliffnet.model import CliffNetModel
from cliffnet.optimizer import auto_optimize_python, estimate_speedup
from cliffnet.predict import analyze_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_NPZ = os.path.join(ROOT, "weights", "cliffnet_v1.npz")
LM_NPZ = os.path.join(ROOT, "weights", "clifflm_v1.npz")


class TestCliffNetV2(unittest.TestCase):
    def test_clifflm_causal_gradient_check_exact(self):
        max_rel = finite_difference_lm_grad_check(seed=11)
        self.assertLess(max_rel, 1e-5, f"CliffLM grad check failed: {max_rel}")

    def test_static_metrics_compute_cc_cognitive_mi_halstead(self):
        code = "def f(a):\n    s = 0\n    for x in a:\n        if x > 0:\n            s += x\n    return s\n"
        m = compute_code_metrics(code)
        self.assertGreaterEqual(m["cyclomatic"], 3)
        self.assertGreaterEqual(m["cognitive"], 3)
        self.assertTrue(0 <= m["maintainability_index"] <= 100)
        self.assertGreater(m["halstead_volume"], 0)

    def test_auto_optimizer_rewrites_traps_and_estimates_speedup(self):
        trap = "def dedup(items):\n    seen = []\n    for x in items:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)\n"
        opt = auto_optimize_python(trap)
        self.assertTrue(opt["changed"])
        self.assertIn("set()", opt["optimized_code"])
        self.assertIn("seen.add(", opt["optimized_code"])

        sp = estimate_speedup(2.0, -6.0, 1.0, -6.0, n=10_000)
        self.assertEqual(sp, 10000.0)

    def test_end_to_end_v2_prediction_with_clifflm_reasoning(self):
        if not (os.path.exists(WEIGHTS_NPZ) and os.path.exists(LM_NPZ)):
            self.skipTest("v2 checkpoints not trained yet")
        model = CliffNetModel.load_npz(WEIGHTS_NPZ)
        lm = CliffLM.load_npz(LM_NPZ)
        rep = analyze_code(
            "def dedup(items):\n    seen = []\n    for x in items:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)\n",
            model,
            lm=lm,
        )
        self.assertEqual(rep["big_o"], "O(n^2)")
        self.assertIn("predictive_entropy", rep)
        self.assertIn("trust_tier", rep)
        self.assertIn("static_metrics", rep)
        self.assertTrue(rep["auto_fix"]["changed"])
        self.assertGreater(len(rep["reasoning"]["think"]), 10)
        self.assertGreater(len(rep["reasoning"]["answer"]), 10)


if __name__ == "__main__":
    unittest.main()
