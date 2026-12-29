# CliffNet Scale Results (`results/RESULTS.md`)

- **Python:** `3.14.5` (`sys.monitoring` + `tracemalloc`) | **Seed:** `42` | **Host Calibration:** `8,062,728 ops/s`
- **Splits (strictly by repo, never by function):** `train=192`, `val=10`, `cal=6`, **`test=187`**
- **Repos per split:** `{'train': ['adversarial_seeds', 'thealgorithms'], 'val': ['more_itertools'], 'cal': ['boltons'], 'test': ['algorithms', 'stdlib_lib']}`
- **Phase 1 Hand-Adjudicated (`n=10`):** Time `1.0`, Space `0.9`, Self-Consistency `1.0`, 2-Run Exact Repro `1.0`
- **Inference Budget:** `<= 2000 ms` p95, `<= 2048 MB` RSS, `100%` schema-validated JSON | **Abstain Threshold:** `0.45`

## Headline Verdict
`gbdt_ast_probe` All@1 = **0.658** vs `static_rules` **0.380** vs `probe_only` **0.647** vs `gbdt_no_probe` **0.417**. Empirical probe + learned GBDT **beats** static rules and probe-only.

## Held-Out Repo Split — All Mandatory Baselines & Ablations

| Model | Status | Time F1 | Space F1 | All@1 | Coef Err (T/S) | Knee Bucket | Knee log10 Err | Blame T1/T3 (Strict) | Blame T1/T3 (LoopNest) | Dom F1 (Strict/Nest) | ECE (All) | Abstain | Params | Artifact | p50/p95 ms | RSS MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_O(n)` | measured | 0.086 | 0.053 | 0.150 | 0.22/0.77 | 0.316 | 0.45 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.050 | 0.00 | 0 | 0.0 KB | 0.98/2.21 | 52.1 |
| `static_rules` | measured | 0.284 | 0.317 | 0.380 | 0.30/0.56 | 0.503 | 0.41 | 0.316/0.604 | 0.781/0.888 | 0.222/0.727 | 0.300 | 0.00 | 0 | 1.0 KB | 1.07/2.25 | 52.1 |
| `probe_only` | measured | 0.627 | 0.510 | 0.647 | 0.00/0.50 | 0.845 | 0.00 | 0.882/0.947 | 0.920/0.963 | 0.735/0.833 | 0.333 | 0.00 | 0 | 0.0 KB | 0.09/0.13 | 52.1 |
| `gbdt_no_probe` | measured | 0.404 | 0.353 | 0.417 | 0.32/0.44 | 0.583 | 0.31 | 0.267/0.642 | 0.316/0.824 | 0.217/0.268 | 0.318 | 0.00 | 5,745 | 125.0 KB | 4.28/5.61 | 52.1 |
| `gbdt_ast_probe` | measured | 0.559 | 0.438 | 0.658 | 0.19/0.10 | 0.727 | 0.17 | 0.898/0.963 | 0.925/0.968 | 0.751/0.834 | 0.143 | 0.00 | 5,784 | 142.9 KB | 4.38/5.62 | 52.1 |
| `encoder_no_probe` | measured | 0.272 | 0.253 | 0.396 | 0.33/0.44 | 0.529 | 0.32 | 0.433/0.733 | 0.759/0.877 | 0.333/0.688 | 0.421 | 0.01 | 4,800 | 40.4 KB | 1.20/2.18 | 52.1 |
| `encoder_ast_probe` | measured | 0.504 | 0.542 | 0.583 | 0.36/0.41 | 0.652 | 0.31 | 0.872/0.957 | 0.925/0.979 | 0.727/0.839 | 0.208 | 0.04 | 5,232 | 43.7 KB | 1.31/2.43 | 52.1 |
| `zero_shot_llm` | blocked_no_local_llm_runtime | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lora_tuned_llm` | blocked_no_local_llm_runtime | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

> **Blame Tolerance Definition:** `Strict` = predicted line equals oracle dominant line; `LoopNest` = predicted line equals oracle dominant line OR sits inside the exact same innermost `For`/`While`/comprehension AST node. `zero_shot_llm` and `lora_tuned_llm` are honestly marked `blocked_no_local_llm_runtime` (never fabricated).

## Risk–Coverage Curve (`gbdt_ast_probe`)

| Coverage | Threshold | Selective Accuracy | Selective Risk |
|---:|---:|---:|---:|
| 1.000 | 0.506 | 0.658 | 0.342 |
| 0.898 | 0.618 | 0.691 | 0.309 |
| 0.802 | 0.670 | 0.727 | 0.273 |
| 0.701 | 0.711 | 0.779 | 0.221 |
| 0.599 | 0.776 | 0.848 | 0.152 |
| 0.503 | 0.794 | 0.862 | 0.138 |
| 0.401 | 0.813 | 0.867 | 0.133 |
| 0.251 | 0.821 | 0.872 | 0.128 |

## Unstable / Failed Hard Examples (Excluded From Training, Showing First 25 of 80)

- `adv_mem_grid` (`adversarial_seeds`): repeats={'time': ['O(n**2)', 'O(n**2)', 'O(n**2)'], 'space': ['O(n**2)', 'O(n**3)', 'O(n**3)']} errors=[]
- `adv_memo_grid` (`adversarial_seeds`): repeats={'time': ['O(n*m)', 'O(n*m)', 'O(n*m)'], 'space': ['O(n*m)', 'O(log n)', 'O(log n)']} errors=[]
- `algorithms__garage__garage` (`algorithms`): repeats=None errors=['r0:sorted:IndexError: list index out of range', 'r0:reverse_sorted:IndexError: list index out of range']
- `algorithms__trimmean__trimmean` (`algorithms`): repeats=None errors=['r0:sorted:ZeroDivisionError: division by zero', 'r0:reverse_sorted:ZeroDivisionError: division by zero']
- `algorithms__two_sum__two_sum` (`algorithms`): repeats={'time': ['O(n)', 'O(n)', 'O(n)'], 'space': ['O(1)', 'O(n)', 'O(n)']} errors=[]
- `algorithms__letter_combination__letter_combinations` (`algorithms`): repeats=None errors=["r0:sorted:KeyError: 'a'", "r0:reverse_sorted:KeyError: 'z'"]
- `algorithms__palindrome_partitioning__palindromic_substrings` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__permute__permute` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__permute_unique__permute_unique` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__subsets__subsets_v2` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__gray_code__gray_code` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__subsets__subsets` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__lzw_compression__lzw_decode` (`algorithms`): repeats=None errors=['r0:sorted:ValueError: dictionary update sequence element #0 has length 1; 2 is required', 'r0:reverse_sorted:ValueError: dictionary update sequence element #0 has length 1; 2 is required']
- `algorithms__rle_compression__decode_rle` (`algorithms`): repeats=None errors=["r0:sorted:ValueError: invalid literal for int() with base 10: ''", "r0:reverse_sorted:ValueError: invalid literal for int() with base 10: ''"]
- `algorithms__bitmask__tsp` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__count_paths_dp__count_paths_recursive` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__count_paths_dp__count_paths_memo` (`algorithms`): repeats={'time': ['O(n**2)', 'O(n**2)', 'O(n**2)'], 'space': ['O(1)', 'O(n**2 log n)', 'O(1)']} errors=[]
- `algorithms__fib__fib_recursive` (`algorithms`): repeats=None errors=['r0:sorted:too_few_pts', 'r0:reverse_sorted:too_few_pts']
- `algorithms__hosoya_triangle__hosoya` (`algorithms`): repeats=None errors=['subprocess_timeout']
- `algorithms__longest_increasing__longest_increasing_subsequence` (`algorithms`): repeats={'time': ['O(n**2)', 'O(n**2)', 'O(n**2)'], 'space': ['O(n)', 'O(n)', 'O(1)']} errors=[]
- `algorithms__num_decodings__num_decodings` (`algorithms`): repeats=None errors=["r0:sorted:ValueError: invalid literal for int() with base 10: 'ab'", "r0:reverse_sorted:ValueError: invalid literal for int() with base 10: 'zy'"]
- `algorithms__num_decodings__num_decodings2` (`algorithms`): repeats=None errors=["r0:sorted:ValueError: invalid literal for int() with base 10: 'ab'", "r0:reverse_sorted:ValueError: invalid literal for int() with base 10: 'zy'"]
- `algorithms__all_pairs_shortest_path__all_pairs_shortest_path` (`algorithms`): repeats=None errors=['r0:sorted:too_few_pts', 'r0:reverse_sorted:too_few_pts']
- `algorithms__find_all_cliques__find_all_cliques` (`algorithms`): repeats=None errors=["r0:sorted:AttributeError: 'str' object has no attribute 'keys'", "r0:reverse_sorted:AttributeError: 'str' object has no attribute 'keys'"]
- `algorithms__gale_shapley__gale_shapley` (`algorithms`): repeats=None errors=["r0:sorted:TypeError: 'int' object is not subscriptable", "r0:reverse_sorted:TypeError: 'int' object is not subscriptable"]
