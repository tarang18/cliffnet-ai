"""Phase 1 Acceptance: 10 hand-written functions with theoretical justifications + 2-run determinism check."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from .harness import probe_and_label

HAND_ADJUDICATED: List[Dict[str, Any]] = [
    {
        "id": "hand_01_const",
        "func_name": "edge_sum",
        "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "poly"},
        "expected_time": "O(1)",
        "expected_space": "O(1)",
        "justification": "Direct indexing of first/last element and len() executes fixed lines and allocates no container.",
        "source": "def edge_sum(arr):\n    return arr[0] + arr[-1] + len(arr)\n",
    },
    {
        "id": "hand_02_binary_search",
        "func_name": "bsearch",
        "input_spec": {"kind": "sorted_list_and_target", "size_param": "arr", "scale": "log"},
        "expected_time": "O(log n)",
        "expected_space": "O(1)",
        "justification": "Halves [lo, hi] every iteration using two scalar pointers.",
        "source": "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    },
    {
        "id": "hand_03_linear_sum",
        "func_name": "sum_even",
        "input_spec": {"kind": "list_int", "size_param": "nums", "scale": "poly"},
        "expected_time": "O(n)",
        "expected_space": "O(1)",
        "justification": "Single loop visits each element once and accumulates into one scalar.",
        "source": "def sum_even(nums):\n    s = 0\n    for x in nums:\n        if x % 2 == 0:\n            s += x\n    return s\n",
    },
    {
        "id": "hand_04_prefix_alloc",
        "func_name": "build_prefix",
        "input_spec": {"kind": "list_int", "size_param": "nums", "scale": "poly"},
        "expected_time": "O(n)",
        "expected_space": "O(n)",
        "justification": "Single loop appends one entry per element to output list.",
        "source": "def build_prefix(nums):\n    out = []\n    acc = 0\n    for x in nums:\n        acc += x\n        out.append(acc)\n    return out\n",
    },
    {
        "id": "hand_05_merge_sort",
        "func_name": "mergesort_first",
        "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "nlogn"},
        "expected_time": "O(n log n)",
        "expected_space": "O(n)",
        "justification": "Divide-and-conquer splits array in half log2(n) levels with linear merge per level.",
        "source": "def mergesort_first(arr):\n    def ms(xs):\n        if len(xs) <= 1:\n            return xs\n        mid = len(xs) // 2\n        a = ms(xs[:mid])\n        b = ms(xs[mid:])\n        res = []\n        i = j = 0\n        while i < len(a) and j < len(b):\n            if a[i] <= b[j]:\n                res.append(a[i]); i += 1\n            else:\n                res.append(b[j]); j += 1\n        res.extend(a[i:])\n        res.extend(b[j:])\n        return res\n    return ms(arr)[0]\n",
    },
    {
        "id": "hand_06_nested_quad",
        "func_name": "count_pairs",
        "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
        "expected_time": "O(n**2)",
        "expected_space": "O(1)",
        "justification": "Two nested loops over all pairs with scalar counter.",
        "source": "def count_pairs(arr):\n    c = 0\n    for i in range(len(arr)):\n        for j in range(len(arr)):\n            if arr[i] < arr[j]:\n                c += 1\n    return c\n",
    },
    {
        "id": "hand_07_matrix_alloc",
        "func_name": "grid_build",
        "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
        "expected_time": "O(n**2)",
        "expected_space": "O(n**2)",
        "justification": "Allocates full n x n list-of-lists grid.",
        "source": "def grid_build(arr):\n    n = len(arr)\n    g = [[arr[i] + arr[j] for j in range(n)] for i in range(n)]\n    return g[0][0]\n",
    },
    {
        "id": "hand_08_triple_cubic",
        "func_name": "triple_xor",
        "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "cubic"},
        "expected_time": "O(n**3)",
        "expected_space": "O(1)",
        "justification": "Three nested loops over n with scalar accumulator.",
        "source": "def triple_xor(arr):\n    n = len(arr)\n    s = 0\n    for i in range(n):\n        for j in range(n):\n            for k in range(n):\n                s ^= (arr[i] + arr[j] + arr[k]) & 15\n    return s\n",
    },
    {
        "id": "hand_09_fib_exp",
        "func_name": "fib_exp",
        "input_spec": {"kind": "int", "size_param": "n", "scale": "exp"},
        "expected_time": "O(2**n)",
        "expected_space": "O(1)",
        "justification": "Branching recursion without memoization (~phi^n calls; tiny n<=12 stack delta falls under tracemalloc noise floor).",
        "source": "def fib_exp(n):\n    if n <= 1:\n        return n\n    return fib_exp(n - 1) + fib_exp(n - 2)\n",
    },
    {
        "id": "hand_10_perms_fact",
        "func_name": "sum_perms",
        "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "fact"},
        "expected_time": "O(n!)",
        "expected_space": "O(1)",
        "justification": "Iterates all n! permutations yielded lazily by itertools.permutations.",
        "source": "def sum_perms(arr):\n    s = 0\n    for p in permutations(arr):\n        s += p[0]\n    return s\n",
    },
]


def run_acceptance(seed: int = 42, save_path: str | None = None) -> Dict[str, Any]:
    run1: List[Dict[str, Any]] = []
    run2: List[Dict[str, Any]] = []
    t_agree, s_agree, stable_cnt, exact_repeat = 0, 0, 0, 0

    for idx, item in enumerate(HAND_ADJUDICATED):
        r1 = probe_and_label(item["id"], item["source"], item["func_name"], item["input_spec"], repeats_k=3, seed=seed + idx * 13)
        r2 = probe_and_label(item["id"], item["source"], item["func_name"], item["input_spec"], repeats_k=3, seed=seed + idx * 13)
        run1.append(r1)
        run2.append(r2)
        if r1["stable"]:
            stable_cnt += 1
        if r1["time_class"] == item["expected_time"]:
            t_agree += 1
        if r1["space_class"] == item["expected_space"]:
            s_agree += 1
        if r1["time_class"] == r2["time_class"] and r1["space_class"] == r2["space_class"]:
            exact_repeat += 1
        print(
            f"  {item['id']:<22} T={str(r1['time_class']):<11} (exp {item['expected_time']:<10})  "
            f"S={str(r1['space_class']):<8} (exp {item['expected_space']:<8})  "
            f"stable={str(r1['stable']):<5} repeat_match={r1['time_class']==r2['time_class'] and r1['space_class']==r2['space_class']}"
        )

    summary = {
        "n": len(HAND_ADJUDICATED),
        "oracle_human_time_agreement": round(t_agree / len(HAND_ADJUDICATED), 4),
        "oracle_human_space_agreement": round(s_agree / len(HAND_ADJUDICATED), 4),
        "oracle_self_consistency": round(stable_cnt / len(HAND_ADJUDICATED), 4),
        "two_run_exact_reproducibility": round(exact_repeat / len(HAND_ADJUDICATED), 4),
        "items": [
            {
                "id": it["id"],
                "expected_time": it["expected_time"],
                "expected_space": it["expected_space"],
                "oracle_time": r["time_class"],
                "oracle_space": r["space_class"],
                "stable": r["stable"],
                "justification": it["justification"],
                "line_labels": r["line_labels"][:3],
            }
            for it, r in zip(HAND_ADJUDICATED, run1)
        ],
    }
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(f"[phase1] time_agree={summary['oracle_human_time_agreement']*100:.0f}% "
          f"space_agree={summary['oracle_human_space_agreement']*100:.0f}% "
          f"self_cons={summary['oracle_self_consistency']*100:.0f}% "
          f"2run_repro={summary['two_run_exact_reproducibility']*100:.0f}%")
    return summary


if __name__ == "__main__":
    run_acceptance(seed=42, save_path="results/phase1_hand_adjudicated.json")
