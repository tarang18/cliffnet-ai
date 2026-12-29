# CliffNet v1.0 Model Card

## Model Overview
- **Name:** CliffNet (`cliffnet-ai` v1.0)
- **Author:** `tarang18`
- **Architecture:** Multi-Task AST Self-Attention Neural Network (`d_model=28`, `7,907` parameters, pure NumPy)
- **License:** MIT
- **Primary Task:** Predicting continuous runtime scaling exponent ($\alpha$), peak memory growth exponent ($\beta$), SLA timeout cliffs ($N^*$), 7-class Big-O distribution, and line-level hotspot attribution from static Python source code.

## Intended Use
- Pre-commit / code-review performance triage for Python functions.
- Catching hidden quadratic traps (`x in list`, `list.pop(0)`, string `+=`, loop slicing, unmemoized recursion).
- Interactive educational visualization of scaling laws and conformal uncertainty bands.

## Out-of-Scope & Limitations
1. **Conformal Coverage Under Distribution Shift:** Split-conformal calibration achieved `90.3%` coverage on held-out ID test samples (`n=62`) but `53.6%` on unseen OOD program families (`n=56`). Users should treat intervals on unusual multi-function codebases as approximate lower bounds until calibrated on their own repository's timings.
2. **Hardware Constant $c$ Portability:** Scaling exponents ($\alpha, \beta$) are broadly CPU-independent, whereas the latency intercept $\log_{10}(c)$ reflects the profiling CPU (`Intel i5-9300H`, CPython 3.11). Absolute millisecond estimates can shift 2×–5× across CPUs or Python versions (3.11 vs 3.13 / PyPy).
3. **Static Scope:** CliffNet analyzes single-file AST structures without executing arbitrary user code. External C-extensions (`numpy`, `pandas`, SQL queries), network I/O, or data-dependent worst cases beyond visible loops are not modeled.
4. **Browser Extractor Approximation:** The offline web demo (`docs/app.js`) runs the **exact** trained neural weights in JS using a lightweight line-based Python structural cue extractor (mirroring `cliffnet/parser.py`). For maximum AST fidelity, use the Python CLI or Flask API.

## Training Data & Reproducibility
- Generated dynamically by `cliffnet/dataset_gen.py` across `39` canonical algorithmic and real-world anti-pattern families (`490` structurally augmented samples: `train=279`, `val=62`, `cal=31`, `test=62`, `ood_test=56`).
- Ground-truth $\alpha$ and $\beta$ are fitted by log-log OLS regression on real `time.perf_counter_ns()` and `tracemalloc` measurements.
- `ood_test` holds out `8` **entire program families** never seen in training (`const_math_sum`, `rec_binary_search`, `linear_comp`, `merge_sort_rec`, `hidden_index_in_loop`, `slice_sum_in_loop`, `triple_matrix_naive`, `climb_stairs_exp`).
