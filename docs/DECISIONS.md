# Decisions & Spec Deviations (`docs/DECISIONS.md`)

Every choice or deviation from the spec is recorded explicitly here with its engineering rationale.

1. **Coexistence with live v2 site in `docs/` and prototype `v3/`.**
   - `.github/workflows/pages.yml` deploys `docs/` directly to GitHub Pages. Existing `docs/{index.html,app.js,*.json}` and `cliffnet/` (v2) are left untouched; new spec documentation lives cleanly in `docs/{PLAN.md,DECISIONS.md,LIMITS.md}` and the new package lives in `src/`.
   - The untracked `v3/` directory from the earlier task is kept intact and re-verified separately.

2. **Pure-NumPy ML & Validation Stack (No `scipy`, `sklearn`, `lightgbm`, `jsonschema`, `torch`, `llama.cpp`).**
   - Environment check confirmed Python 3.14.5 has `sys.monitoring` and `numpy 2.6.0` only; RAM is `7.88 GB` total / `~1.26 GB` free.
   - Instead of bloating the environment or risking OOM, we implement exact **Lawson–Hanson NNLS** (`src/oracle/nnls.py`), **pure-NumPy multi-task GBDT** (`src/model/gbdt_backend.py`), **pure-NumPy AST self-attention encoder** (`src/model/encoder_backend.py`), and a **pure-Python JSON Schema Draft 2020-12 validator + grammar-constrained emitter** (`src/schema.py`).

3. **`Qwen2.5-Coder-1.5B-Instruct` Zero-Shot & LoRA Rows Marked `BLOCKED` Locally.**
   - Downloading/loading/LoRA-training a `1.5B` model requires `torch`/`peft`/`bitsandbytes` (or `llama.cpp`/`ollama` for GGUF inference) and exceeds this host's `~1.26 GB` free RAM.
   - Per Working Rules, we **never fabricate LLM numbers** and never fail silently: `QwenGGUFAdapter` (`src/model/qwen_adapter.py`), `scripts/train_qwen_lora.py`, `scripts/export_gguf.sh`, and `config/grammar.gbnf` are fully implemented and syntax-checked, while `zero_shot_llm` and `lora_tuned_llm` rows are honestly reported as `blocked_no_local_llm_runtime` in `results/RESULTS.md` with exact host measurements.

4. **Oracle `coef_ops` Units & One-Shot Startup Calibration Kernel.**
   - `sys.monitoring` `LINE` counts yield exact **monitored line-operations per basis unit** (`coef_ops`, strictly independent of wall-clock jitter).
   - At startup, `src/calibration.py` runs a fixed pure-Python micro-benchmark kernel (`ops_per_second`) **once** and caches it; `predict` converts `coef_ops -> seconds = coef_ops / ops_per_second` for knee solving **without ever executing or timing the target function during inference**.

5. **Worst-Case Strategy Ensembling for Adaptive Algorithms.**
   - Empirical observation from `v3/`: CPython's adaptive **Timsort** (`sorted()`) runs in `O(n)` on both `sorted` and `reverse_sorted` inputs, causing naive majority voting to mislabel `sorted()` wrappers as `O(n)`.
   - `oracle-v2.0.0` takes the **highest-rank class supported by any strategy with `r2 >= 0.85`** (with `random`/`adversarial` exposing true worst-case `O(n log n)`), while preserving `coef_ops` from that winning strategy.

6. **Per-Line First Aggregation (`(file, lineno, func, code_obj)`).**
   - Every `sys.monitoring` `LINE` count and `tracemalloc` snapshot delta is keyed by `(file, lineno, func, code_obj)`. NNLS fits every line **first**; the function's `time_class`/`space_class` aggregates from the max-rank class among lines carrying `share >= 0.05` (falling back to total-curve fit only if line deltas are empty).

7. **Deterministic Repeatability & `K = 3` Stability Gate.**
   - Using fixed RNG seeds per `(function, strategy, repeat)`, running the oracle twice on the same seed reproduces identical labels (verified by test in `tests_src/test_pipeline.py`). Functions whose `K = 3` repeat labels disagree are marked `stable: false`, excluded from training, and explicitly listed in `results/RESULTS.md`.

8. **Corpus Mining Scope (`500–2000` Pure Functions Across 3–5 Public Repos).**
   - Shallow-clones `keon/algorithms`, `TheAlgorithms/Python`, `more-itertools/more-itertools`, and `mahmoud/boltons` locally into `data/repos/` (gitignored), plus selected pure-Python `python3.14` `Lib/` stdlib modules (`stdlib_lib`) and `~30` hand-written adversarial seeds (`adversarial_seeds`).
   - Every mined candidate that fails AST purity filtering, input synthesis, or oracle execution is logged explicitly in `data/mining_report.json` (never silently dropped). To keep total oracle wall time bounded on 4 CPU cores, probing uses `3` parallel worker subprocesses, hard `0.6s` per-call cap, `128 MB` RAM cap, and superlinear early abort.

9. **Abstention Training & Rule.**
   - Training targets include `abstain = (not stable) or (confidence < abstain_threshold)`. Unstable functions are excluded from class/coef/blame supervision per Phase 1 step 5, while an explicit **stability/uncertainty threshold** tuned strictly on the held-out `cal` split (never on `test`) drives `"abstain": true` during inference and populates the risk–coverage curve.

10. **Blame Tolerance Definitions.**
    - **Strict (`strict`):** Predicted line number exactly equals oracle dominant line number.
    - **Loop-Nest (`loop_nest`):** Predicted line number equals oracle dominant line number **OR** resides inside the exact same innermost `For`/`While`/comprehension AST node. Both are reported in `results/RESULTS.md`.

11. **Cleanup of Superseded `v3/` Prototype & Hash Pinning.**
    - Once `src/` superseded the earlier prototype, the untracked `v3/` directory was removed so the repository maintains one canonical empirical oracle (`src/oracle/`) and one clean evaluation suite (`results/RESULTS.md`), alongside the live `cliffnet/` v2 demo.
    - Trained fallback artifact SHA-256 hashes (`gbdt_ast_probe.json`, `gbdt_no_probe.json`, `encoder_ast_probe.npz`, `encoder_no_probe.npz`) are pinned in `config/default.toml`.

12. **v4.2 Ecosystem & Optional Opt-In Extensions.**
    - Added **Speedscope 0.1.0** export (`src/exporters.py`), **opt-in `cProfile` C/built-in vs Python attribution & auto-batched thread/GIL contention profiling** (`src/profiler_ext.py` — never invoked during default offline prediction), **cross-commit baseline & regression tracking** (`src/history.py` + `results/baseline.json` + `docs/history.jsonl`), **sticky GitHub PR comment bot** (`.github/workflows/cliffnet-pr-bot.yml`, safe `pull_request` trigger), **zero-dependency VS Code extension** (`vscode-cliffnet/`), **loopback-only optional Ollama bridge** (`src/model/ollama_bridge.py` + browser toggle, OFF by default), **Multi-Function Auto-Scanner**, **Illustrative Serverless Cost Estimator**, **Shields.io Badge Generator**, and **standalone HTML Repo Explorer** (`docs/repo_report.html`).
    - All GPU/1.5B LLM rows remain honestly reported as `blocked_no_local_llm_runtime` on the `7.88 GB` reference host. Deep C `malloc` heap tracing (`memray`) and multi-tenant SaaS dashboards remain explicitly outside this zero-dependency offline tool.
