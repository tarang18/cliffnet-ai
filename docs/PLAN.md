# Phase 0 Plan — Empirical Scaling, Knee & Blame Predictor (`src/`)

> **Status:** Awaiting user approval (Phase 0 Plan Gate). No implementation files under `src/` have been created yet.

---

## 1. Environment Inspection (Verified)

| Property | Measured Value |
|---|---|
| OS | Windows 11 (`10.0.26300`) |
| CPU | `Intel(R) Core(TM) i5-9300H CPU @ 2.40GHz` (`4` physical cores / `8` logical) |
| RAM | **`7.88 GB` total / `1.26 GB` free** at inspection time |
| Disk (`C:`) | `82.55 GB` free |
| GPU | `NVIDIA GeForce GTX 1650` (`4 GB` VRAM) |
| Python ≥ 3.12 | **`Python 3.14.5`** (`sys.monitoring` = **`True`**, `numpy 2.6.0` installed) |
| Other Python | `Python 3.11.9` (`numpy`, `flask`; **no** `sys.monitoring` — not used for oracle) |
| Missing Python pkgs (`py3.14`) | `scipy`, `sklearn`, `lightgbm`, `xgboost`, `torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`, `jsonschema`, `llama_cpp`, `pytest`, `pydantic`, `flask` |
| Local LLM CLIs | `ollama = False`, `llama-cli = False`, `git = True` |
| Existing repo layout | `cliffnet/` (v2 live on GitHub Pages via `.github/workflows/pages.yml` publishing `docs/`), untracked `v3/` prototype from prior iteration |

---

## 2. Module Breakdown (`src/`)

Existing `cliffnet/` (v2) and live `docs/` web demo files (`index.html`, `app.js`, `*.json`) stay untouched so CI and GitHub Pages continue passing. All new work per this spec goes in `src/`, `config/`, `data/`, `results/`, `scripts/`, and `docs/`:

```
config/
  default.toml              # Pinned seeds, Python version, oracle caps, model hash pins, split ratios
  class_vocab.json          # Canonical class vocabulary + aliases + knee buckets
  output_schema.json        # Strict JSON Schema (Draft 2020-12) for output contract
  grammar.gbnf              # GBNF grammar for constrained decoding in llama.cpp / Ollama
  builtin_costs.json        # Static-rule baseline builtin cost table

src/
  __init__.py
  calibration.py            # One-shot startup host kernel converting coef_ops -> seconds (never probes target)
  schema.py                 # Pure-Python JSON Schema validator + grammar-constrained emitter + abstention

  oracle/                   # PHASE 1 — Label Oracle (zero wall-clock-only labels)
    __init__.py
    generators.py           # Strategies: sorted, reverse_sorted, random, all_equal, duplicated, adversarial; joint arg expansion
    nnls.py                 # Pure-NumPy Lawson-Hanson NNLS + simplicity-bias basis selector
    worker.py               # Subprocess worker: sys.monitoring LINE events + tracemalloc snapshot diffs keyed by (file, lineno, func, code_obj)
    sandbox.py              # Isolated subprocess runner, hard wall-time/RAM caps, superlinear early abort, determinism seed
    harness.py              # Per-line NNLS fit FIRST -> aggregate to function -> strategy ensemble -> K-repeat stability -> JSONL emitter
    hand_adjudicated.py     # 10 hand-written functions with written theoretical justifications for acceptance check

  data/                     # PHASE 2 — Corpus Mining, Dedup, Splits & Features
    __init__.py
    adversarial_seeds.py    # ~30 hand-written adversarial functions (all 10 required trap families)
    mine_repos.py           # Clones/mines 3-5 public pure-Python repos (500-2000 candidate pure functions), logs failures & unrunnable items
    dedup_split.py          # Normalized AST-hash deduplication + strict repo-level train/val/cal/test split
    features.py             # Compact numeric/structured serializer (oracle counts, line shares, AST nodes, loop depth, builtin hints) + `no_probe_features` variant

  model/                    # PHASE 3 — Unified Adapter Interface + Backends + Fallback
    __init__.py
    adapter.py              # Abstract ModelAdapter interface (predict -> validated JSON contract, abstention, latency/RSS metadata)
    baselines.py            # always-O(n), static rules + builtin cost table, probe-only (no learned model)
    gbdt_backend.py         # Non-neural fallback: GBDT (pure NumPy or LightGBM if installed) on AST + probe features (and no-probe variant)
    encoder_backend.py      # Fine-tuned small AST self-attention multi-task encoder (time, space, log-coef, line-pointer blame)
    qwen_adapter.py         # Qwen2.5-Coder-1.5B-Instruct backend (LoRA + 4-bit GGUF via llama.cpp/Ollama, GBNF grammar, SHA-256 hash check, graceful fallback)

  eval/                     # PHASE 4 — Evaluation Harness
    __init__.py
    metrics.py              # Macro-F1, All@1, median rel log coef err, knee bucket & log10 err, blame Top-1/Top-3/dominant-set F1 (explicit tolerance), ECE, risk-coverage, latency, peak RSS, artifact size
    run_eval.py             # Runs all 8 mandatory baselines on identical held-out repo split; emits results/RESULTS.md + results/*.json

  cli.py                    # PHASE 5 — `predict <file.py> --func f --n-arg n --budget 1s` -> strict JSON on stdout

scripts/
  reproduce.py              # Single command rebuilding dataset -> training -> evaluating -> rewriting results/RESULTS.md
  train_qwen_lora.py        # LoRA fine-tuning pipeline for Qwen2.5-Coder-1.5B-Instruct (GPU host >= 12 GB VRAM)
  export_gguf.sh            # Merge LoRA -> Q4_K_M 4-bit GGUF export + SHA-256 pin

docs/
  PLAN.md                   # This Phase 0 plan
  DECISIONS.md              # Every deviation from spec + rationale (created on approval)
  LIMITS.md                 # Plain-language limits (C extensions, IO, threading, amortization, recursion vs heap, budget->sec)
results/
  RESULTS.md                # Auto-generated final table + risk-coverage + hard/unstable examples list
```

> **Note on existing `v3/`:** Prior turn created an untracked `v3/` prototype. After approval, we can reuse tested low-level logic (`nnls.py`, `schema/validate.py`, Windows `K32GetProcessMemoryInfo` RSS counter) into `src/` cleanly and record whether `v3/` is left archived or removed in `docs/DECISIONS.md`.

---

## 3. Canonical Class Vocabulary & Argument Naming

Base vocabulary over `{1, log n, n, n log n, n^2, n^3, 2^n, n!}` plus common products:

| ID | Class | Basis `f(n, m)` | Notes |
|---:|---|---|---|
| 0 | `O(1)` | `1` | Constant execution count & allocation |
| 1 | `O(log n)` | `max(log2(n), 1)` | Halving loops, binary search, heap/bisect depth |
| 2 | `O(n)` | `n` | Linear scan, linear allocation, memoized DP |
| 3 | `O(n log n)` | `n * max(log2(n), 1)` | Divide-and-conquer, heapsort, comparison sorts |
| 4 | `O(n*m)` | `n * m` | Joint/independent two-argument product (DP grid, nested loops over distinct args) |
| 5 | `O(n**2)` | `n**2` | Nested loops, `x in list`, `list.insert(0, x)`, `str +=`, slice copies |
| 6 | `O(n**2 log n)` | `n**2 * max(log2(n), 1)` | Sort inside loop (product of `n` and `n log n`) |
| 7 | `O(n**3)` | `n**3` | Triple nested loops, naive matmul, Floyd-Warshall |
| 8 | `O(2**n)` | `2**n` | Unmemoized branching recursion, backtracking, subsets |
| 9 | `O(n!)` | `n!` | Permutations, brute-force combinatorial search |

- **Argument naming:** `n` = designated primary size arg (scalar int or `len(arg)`); `m` = optional secondary size arg when expanded jointly/independently.
- **Aggregation rule (per Phase 1 step 4):** Fit NNLS **per `(file, lineno, func, code_obj)`** first using `sys.monitoring` `LINE` counts (time) and `tracemalloc` snapshot deltas (space), selecting each line's class by `residual + simplicity bias`. Aggregate to the function's `time_class` and `space_class` via the max-rank class among lines with non-trivial growth contribution (`share >= 0.05`) and total line-sum NNLS verification. Wall-clock `perf_counter_ns` is logged inside `raw_measurements` for diagnostics only — **never** used alone as a label.
- **Strategy ensembling & stability:** Across `{sorted, reverse_sorted, random, all_equal, duplicated, adversarial}`, compute worst-case class across strategies (so adaptive algorithms like Timsort `sorted()` report worst-case `O(n log n)` from `random`/`adversarial` rather than `O(n)` from `sorted`), and repeat `K = 3` times; any function whose repeat labels disagree is marked `stable: false` and excluded from training (and listed explicitly in `results/`).
- **Dominant blame tolerance (explicit):** Primary metric = **strict exact line**; secondary metric = **same innermost loop/comprehension AST node**. Both reported consistently across every baseline in `results/RESULTS.md`.
- **Knee buckets:** `<1e2`, `1e2-1e3`, `1e3-1e4`, `1e4-1e5`, `1e5-1e6`, `1e6-1e7`, `>1e7`, `none`.

---

## 4. Target Public Repos for Phase 2 Corpus (500–2000 Pure Functions)

Shallow-cloned (`git clone --depth 1`) locally into `data/repos/` (gitignored) — split **strictly by repo**:

1. `keon/algorithms` — pure-Python algorithms across arrays, search, sort, DP, graph, math, strings.
2. `TheAlgorithms/Python` — broad pure-Python corpus across dozens of algorithmic families (main volume toward 500–2000 candidates).
3. `more-itertools/more-itertools` — pure-Python iterator/generator/windowing utilities.
4. `mahmoud/boltons` — pure-Python `iterutils`, `dictutils`, `strutils`, and `listutils` helpers.
5. `python/cpython` (`Lib/bisect.py`, `Lib/heapq.py`, `Lib/statistics.py`, `Lib/difflib.py`, `Lib/fnmatch.py`, `Lib/graphlib.py` — fetched individually or via lightweight sparse clone to avoid multi-GB history).

Plus **~30 hand-written adversarial seed functions** covering all 10 required families: quadratic nested loops, `O(n**2)` memory list-of-lists, `list.insert(0, x)`, `x in list`, string `+=` in loop, slicing copies, deep recursion, memoized recursion, `itertools`/generators, and exponential backtracking.

---

## 5. Mandatory Baselines (All 8 on Identical Held-Out Repo Split)

1. `always-O(n)`
2. `static rules + builtin cost table`
3. `probe-only` (no learned model — oracle fit on capped probes)
4. `GBDT (AST + probe)` — non-neural fallback backend
5. `GBDT (no-probe-features)` — ablation
6. `fine-tuned small encoder` (pure-NumPy AST self-attention multi-task encoder, + `no-probe-features` ablation)
7. `zero-shot LLM` (`Qwen2.5-Coder-1.5B-Instruct`, GBNF constrained JSON)
8. `LoRA fine-tuned LLM` (`Qwen2.5-Coder-1.5B-Instruct`, QLoRA → `Q4_K_M` 4-bit GGUF)

---

## 6. Key Risks & Mitigations

| Risk | Severity | Impact & Mitigation |
|---|---|---|
| **RAM/runtime gap for `Qwen2.5-Coder-1.5B-Instruct`** | **HIGH** | Host has **`1.26 GB` free RAM (`7.88 GB` total)**, `4 GB` VRAM, and **no** `torch`/`peft`/`bitsandbytes`/`llama.cpp`/`ollama`. LoRA fine-tuning a `1.5B` model locally will almost certainly OOM. Even `Q4_K_M` GGUF inference (`~1.1 GB` weights + KV cache) risks exceeding free RAM right now. **Mitigation:** Implement full `QwenGGUFAdapter`, `scripts/train_qwen_lora.py`, `scripts/export_gguf.sh`, and `grammar.gbnf` with pinned SHA-256 hash config; attempt local inference only if runtime is installed and free RAM supports `<= 2 GB` RSS, otherwise report `zero-shot LLM` and `LoRA LLM` **honestly as `BLOCKED` with exact measured reason** (never fabricated) and run the complete local benchmark across the other 6+ baselines (incl. `GBDT` fallback + `fine-tuned encoder` + `probe-only` + `no-probe-features`). |
| **Pure-function mining yield (`500–2000` candidates)** | MEDIUM | Many real repo functions depend on custom classes, external libs, or ambiguous arg types. **Mitigation:** AST filter for self-contained pure functions + type/name-based arg synthesis; log every skipped/unstable/failing function in `data/mining_report.json` and list hard examples in `results/RESULTS.md` — never silently drop them. |
| **Oracle runtime budget for 500–2000 functions** | MEDIUM | `6` strategies × `K=3` repeats × subprocess startup can take ~15–35 min if serial. **Mitigation:** Use hard per-call wall-time cap (`0.4s`), memory cap (`128 MB`), superlinear early abort, `3` parallel worker subprocesses on `4` cores, and content-addressed raw measurement caching keyed by `(ast_hash, oracle_version)`. |
| **Adaptive algorithms & Python runtime quirks** | MEDIUM | Adaptive Timsort (`sorted()` runs `O(n)` on `sorted`/`reverse_sorted`), Python arbitrary-precision `int` arithmetic (`fib` bigint ops), CPython refcount `str +=` optimization, and `tracemalloc` noise floor for tiny recursion stacks (`n <= 14`). **Mitigation:** Ensemble worst-case across strategies (so `random`/`adversarial` expose `O(n log n)` Timsort); document exact remaining discrepancies in `docs/LIMITS.md` and `oracle-human` audit. |
| **GitHub Pages `docs/` coexistence** | LOW | `.github/workflows/pages.yml` deploys `docs/` as the live v2 site. Adding `docs/{PLAN,DECISIONS,LIMITS}.md` does not break `docs/index.html`, and they become publicly readable static markdown files. Recorded in `docs/DECISIONS.md`. |
| **Budget-to-seconds calibration accuracy** | LOW | A one-shot startup calibration kernel measures a representative pure-Python op rate, so `coef_ops -> seconds` can still drift `2×–5×` for C-accelerated builtins (`sorted`, `sum`, `str.join`) vs Python loops. Stated plainly in `docs/LIMITS.md`. |
| **No `scipy`/`lightgbm`/`jsonschema` installed** | LOW | Either install lightweight CPU wheels (`lightgbm`/`scikit-learn`/`jsonschema`) if approved, **or** keep zero-bloat pure-NumPy implementations (exact Lawson–Hanson NNLS, GBDT, self-attention encoder, pure-Python JSON Schema validator) verified by unit tests. Defaulting to pure NumPy keeps install minimal and deterministic. |

---

## 7. Approval Checkpoint

Please confirm before Phase 1 implementation begins:
1. Approve this `src/` plan (keeping `cliffnet/` v2 and live `docs/index.html` intact)?
2. For **`Qwen2.5-Coder-1.5B-Instruct`**, confirm whether you want me to:
   - **(a) (Recommended on this 7.88 GB / 1.26 GB-free host)** Ship the runnable LoRA/GGUF scripts + `QwenGGUFAdapter` + pinned hash config, attempt `llama.cpp`/GGUF only if resources permit, and run all local baselines (`always-O(n)`, `static rules`, `probe-only`, `GBDT`, `fine-tuned encoder`, `no-probe-features`) with honest `BLOCKED` status for `zero-shot/LoRA LLM` if OOM/unavailable; **or**
   - **(b)** Attempt installing `llama.cpp` / downloading the ~1 GB `Q4_K_M` GGUF locally (warning: tight against `1.26 GB` free RAM).
3. Keep zero-extra-dependency pure NumPy (recommended) or install `lightgbm` + `jsonschema` + `pytest` on Python 3.14?
