# CliffNet v2.0 & CliffLM v1.0 Model Card

## Model Overview
- **Author:** `tarang18` · **License:** MIT
- **CliffNet v2.0:** Multi-Task AST Self-Attention Neural Network (`d_model=28`, `7,907` parameters, pure NumPy). Predicts continuous runtime scaling exponent (α), peak memory growth exponent (β), SLA timeout cliffs (N\*), temperature-scaled 7-class Big-O probabilities, predictive entropy, OOD trust tier, and line-level hotspot attribution.
- **CliffLM v1.0:** Specialized 1-layer 4-head causal decoder-only Transformer micro-LLM (`d_model=48`, `vocab_size=189`, `max_len=56`, `39,933` parameters, pure NumPy; `47,840` combined). Generates autoregressive `<think>...</think> <answer>...</answer>` scaling-law reasoning traces offline in both Python and browser JS.

## Intended Use
- Pre-commit / CI pull-request complexity gating (`python -m cliffnet.cli --scan <dir> --fail-above <Big-O>`).
- Catching hidden quadratic/exponential traps (`x in list`, `list.pop(0)`, string `+=` loops, loop slicing, `.index()`, unmemoized branching recursion) with safe auto-fix diffs.
- Interactive education and rapid performance triage in the offline browser studio.

## Honest Scope & Limitations
1. **CliffLM Is a Domain Micro-LLM (Not a General Chatbot):** `CliffLM v1.0` (`39,933` params) is trained solely on structured diagnostic tokens emitted by `CliffNet` (`CLS_*`, `ALP_*`, `MEM_*`, `TRAP_*`, `RISK_*`, `CONF_*`) to generate concise, grounded `<think>`/`<answer>` explanations offline without external APIs. It cannot answer arbitrary open-ended coding prompts, and its `100.0%` validation exact match reflects a compact, structured diagnostic grammar (`train=45`, `val=9`).
2. **Conformal Coverage Under Distribution Shift:** Split-conformal calibration achieved `91.9%` coverage on held-out ID test samples (`n=62`, target `90%`), but dropped to `41.1%` on completely unseen OOD program families (`n=56`). Treat intervals on novel multi-function codebases as approximate lower bounds until calibrated locally.
3. **Temperature Scaling & Calibration:** Post-hoc temperature scaling (`T=0.5`) lowered validation Expected Calibration Error (`ECE`) from `0.0011` to `0.0` on the calibration split; confidence can still be overconfident on out-of-distribution structures, which is why the pooled-embedding centroid distance (`ood_dist_p95=6.4185`) surfaces an explicit `HIGH`/`MODERATE`/`LOW` trust tier.
4. **Hardware Constant Portability:** Exponents (α, β) generalize across CPUs, while `log10(c)` reflects the profiling host (`Intel i5-9300H`, CPython 3.11). Use `--calibrate-snippet` or the Live Studio's CPU calibration override (`α`, `log10(c)`) to align millisecond SLA cliffs with your own machine.
5. **Static Scope & Multi-Language Browser Mode:** Python uses the full `ast` extractor (`cliffnet/parser.py`). Browser JS/Java/C++ modes run the **exact** trained neural weights over a lightweight line-based structural cue extractor (`docs/app.js`). C-extensions (`numpy`, `pandas`, SQL/network I/O) are outside static modeling scope.

## Training Data & Reproducibility
- **CliffNet Dataset:** `490` empirically profiled Python variants across `39` canonical algorithmic & anti-pattern families (`train=279`, `val=62`, `cal=31`, `test=62`, `ood_test=56`). Ground-truth α and β come from log-log OLS fits on real `time.perf_counter_ns()` and `tracemalloc` measurements.
- **Gradient Verification:**
  - `CliffNet v2.0`: central finite-difference `max_relative_error = 4.53e-08`
  - `CliffLM v1.0`: central finite-difference `max_relative_error = 1.09e-07`
- **Reproduce:** `python -m cliffnet.train`, `python -m cliffnet.train_lm`, `python -m unittest discover -s tests -v`.
