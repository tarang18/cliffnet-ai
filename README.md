<div align="center">

# CliffNet AI

**Fully offline Python asymptotic scaling, budget-knee & line-level blame predictor — backed by a Python 3.12+ `sys.monitoring` + `tracemalloc` oracle, strict grammar-constrained JSON output, and pure-NumPy neural models.**

[![License: MIT](https://img.shields.io/badge/License-MIT-a3e635.svg)](LICENSE)
[![CI](https://github.com/tarang18/cliffnet-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/tarang18/cliffnet-ai/actions/workflows/ci.yml)
[![Pages](https://github.com/tarang18/cliffnet-ai/actions/workflows/pages.yml/badge.svg)](https://tarang18.github.io/cliffnet-ai/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B%20%7C%203.12%2B%20oracle-22d3ee.svg)](pyproject.toml)
[![CPU Only](https://img.shields.io/badge/Inference-CPU--Only%20Offline-34d399.svg)](docs/LIMITS.md)

**[Live AI Chat & Studio →](https://tarang18.github.io/cliffnet-ai/)** · **[Repo Explorer HTML →](https://tarang18.github.io/cliffnet-ai/repo_report.html)** · **[Full Results Table](results/RESULTS.md)** · **[Design Decisions](docs/DECISIONS.md)** · **[Known Limits](docs/LIMITS.md)** · **[Model Card](MODEL_CARD.md)**

</div>

---

## Why CliffNet AI?

Most complexity tools emit coarse Big-O guesses (`"O(n)"` vs `"O(n^2)"`) with no empirical grounding, no memory growth estimate, no input-size budget cliff, and no line-level blame. **CliffNet AI** combines two offline, zero-API-key systems in one clean MIT-licensed repository:

1. **`src/` (`v4.0.0`) — Empirical Oracle & Offline Scaling Predictor (`oracle-v2.0.0`)**
   - **Label oracle:** Python ≥3.12 `sys.monitoring` (`LINE | JUMP` — catches PEP 709 inlined single-line comprehensions) + `tracemalloc` snapshot diffs keyed by **`(file, lineno, func, code_obj)`** — zero wall-clock-only labels.
   - **6-strategy ensemble + stability gate:** `sorted`, `reverse_sorted`, `random`, `all_equal`, `duplicated`, `adversarial` + joint arg expansion; per-line Lawson–Hanson NNLS fit **first** → aggregate to function; `K = 3` repeats marking disagreeing functions `stable: false`.
   - **Unified `ModelAdapter`:** `GBDTAdapter` (pinned pure-NumPy fallback), `EncoderAdapter` (pure-NumPy AST self-attention multi-task encoder), `QwenGGUFAdapter` (`Qwen2.5-Coder-1.5B-Instruct` 4-bit GGUF + GBNF grammar + SHA-256 pin), plus `always-O(n)`, `static_rules`, and `probe_only` baselines.
   - **Exact JSON contract:** Draft 2020-12 schema + GBNF grammar + abstention (`abstain: true|false`) + one-shot startup host calibration kernel converting `coef_ops → seconds` without ever running the target function at inference.

2. **`cliffnet/` (`v2.0.0`) + `CliffLM v1.0` — Interactive AI Chat, Live Browser Studio, VS Code Ext & CI/PR Ecosystem**
   - **`AI Chat` default tab** (`docs/chat.js`): multi-turn offline chatbot with streaming replies, `localStorage` history, 11 quick-reply chips (ELI5, auto-fix rewrites, `N`-user forecasts, **illustrative cloud cost**, **data-structure cheatsheet**, **Speedscope export**, **README badge**, strict JSON, `.md` export), plus an **optional loopback-only Ollama toggle** (`127.0.0.1:11434`, OFF by default).
   - **Browser Studio & Multi-Function Ranker** (`docs/extras.js`): paste a multi-function file and rank every function slowest → fastest, click to focus, **Export `.speedscope.json`**, **Illustrative Serverless Cost Estimator**, **A/B Compare**, **Shareable `#s=` links**, **PNG Card export**, **Shields.io Badge Generator**, and **live Longitudinal Complexity Trend chart** from `history.jsonl`.
   - **Ecosystem Integrations:** **Speedscope 0.1.0** flamegraphs (`src/exporters.py`), **Native C vs Python & GIL/thread contention profilers** (`src/profiler_ext.py`), **Cross-commit Baseline & Regression Tracker** (`src/history.py`), **Standalone HTML Repo Explorer** (`docs/repo_report.html`), **Sticky GitHub PR Comment Bot** (`.github/workflows/cliffnet-pr-bot.yml`), **SARIF 2.1.0**, **`.pre-commit-hooks.yaml`**, **`src/pytest_helper.py`**, and **installable VS Code Extension** (`vscode-cliffnet/`).
   - **Hosting:** Live on GitHub Pages (free HTTPS CDN). Includes optional **`vercel.json` + `api/chat.js`** (`POST /api/chat`) for 1-click Vercel static + serverless hosting.

---

## Architecture

```text
  Public Python Repos (4 repos + stdlib + 30 adversarial seeds)
                            │
                            ▼
        AST Purity Filter + Normalized AST-Hash Dedup
                            │
                            ▼
    ┌───────────────────────────────────────────────────┐
    │  Label Oracle (src/oracle/, Python >= 3.12)       │
    │  • 6 strategies + joint arg expansion             │
    │  • Isolated subprocess (time/RAM caps + abort)    │
    │  • sys.monitoring (LINE|JUMP) + tracemalloc diff  │
    │  • Per-line NNLS fit -> aggregate -> K=3 gate     │
    └───────────────────────┬───────────────────────────┘
                            ▼
    Strict Repo-Level Split (train / val / cal / test)
    + Leak-free early-3-point probe & no-probe variants
                            │
                            ▼
    ModelAdapter (GBDT | Small Encoder | Qwen GGUF | Rules)
    + Startup Host Calibration Kernel (coef_ops -> seconds)
    + Grammar-Constrained JSON Validator + Abstention
```

---

## Verified Benchmark Results

### 1. Held-Out Repo Split (`src/` v4.0.0 · `n = 187` unseen functions in `algorithms` + `stdlib_lib`)

From [`results/RESULTS.md`](results/RESULTS.md) — Python `3.14.5`, seed `42`, host calibration `8,062,728 ops/s`, budget `<= 2,000 ms` p95 / `<= 2,048 MB` RSS, **`100%` schema-validated JSON**:

- **Phase 1 Hand-Adjudicated Acceptance (`n = 10`):** Time **`100%`**, Space **`90%`**, Self-Consistency **`100%`**, Exact 2-Run Repeatability **`100%`** ([details](results/phase1_hand_adjudicated.json)).
- **Corpus Mining:** `534` pure functions mined → `532` AST-deduped → **`395` stable (`74.2%`)**, `137` unstable/failed explicitly logged ([mining_report.json](data/v4/mining_report.json)).

| Model | Status | Time F1 | Space F1 | All@1 | Coef Err (T/S) | Knee Bucket | Blame T1/T3 (Strict) | Blame T1/T3 (LoopNest) | Dom F1 (S/N) | ECE | Abstain | Params | Artifact | p50/p95 ms | RSS MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_O(n)` | measured | 0.086 | 0.053 | 0.150 | 0.22/0.77 | 0.316 | 0.000/0.000 | 0.000/0.000 | 0.000/0.000 | 0.050 | 0.00 | 0 | 0.0 KB | 0.98/2.21 | 52.1 |
| `static_rules` | measured | 0.284 | 0.317 | 0.380 | 0.30/0.56 | 0.503 | 0.316/0.604 | 0.781/0.888 | 0.222/0.727 | 0.300 | 0.00 | 0 | 1.0 KB | 1.07/2.25 | 52.1 |
| `probe_only` | measured | **0.627** | 0.510 | 0.647 | **0.00**/0.50 | **0.845** | 0.882/0.947 | 0.920/0.963 | 0.735/0.833 | 0.333 | 0.00 | 0 | 0.0 KB | 0.09/0.13 | 52.1 |
| `gbdt_no_probe` | measured | 0.404 | 0.353 | 0.417 | 0.32/0.44 | 0.583 | 0.267/0.642 | 0.316/0.824 | 0.217/0.268 | 0.318 | 0.00 | 5,745 | 125.0 KB | 4.28/5.61 | 52.1 |
| **`gbdt_ast_probe`** | measured | 0.559 | 0.438 | **0.658** | 0.19/**0.10** | 0.727 | **0.898/0.963** | **0.925/0.968** | **0.751/0.834** | **0.143** | 0.00 | 5,784 | 142.9 KB | 4.38/5.62 | 52.1 |
| `encoder_no_probe` | measured | 0.272 | 0.253 | 0.396 | 0.33/0.44 | 0.529 | 0.433/0.733 | 0.759/0.877 | 0.333/0.688 | 0.421 | 0.01 | 4,800 | 40.4 KB | 1.20/2.18 | 52.1 |
| `encoder_ast_probe` | measured | 0.504 | **0.542** | 0.583 | 0.36/0.41 | 0.652 | 0.872/0.957 | 0.925/0.979 | 0.727/0.839 | 0.208 | 0.04 | 5,232 | 43.7 KB | 1.31/2.43 | 52.1 |
| `zero_shot_llm` | `blocked_no_local_llm_runtime` | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `lora_tuned_llm` | `blocked_no_local_llm_runtime` | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

> **Honest note on LLM rows:** On the reference build host (`7.88 GB` RAM / `~1.26 GB` free, no `torch`/`peft`/`llama-cli`/`ollama`), `Qwen2.5-Coder-1.5B-Instruct` zero-shot and LoRA evaluations are recorded as `blocked_no_local_llm_runtime` rather than fabricated. Runnable GPU/GGUF scripts are shipped in [`scripts/train_qwen_lora.py`](scripts/train_qwen_lora.py) and [`scripts/export_gguf.sh`](scripts/export_gguf.sh).

### 2. Risk–Coverage Curve (`gbdt_ast_probe`)

| Coverage | 1.000 | 0.898 | 0.802 | 0.701 | 0.599 | 0.503 | 0.401 | 0.251 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selective Accuracy** | 0.658 | 0.691 | 0.727 | 0.779 | 0.848 | 0.862 | 0.867 | **0.872** |
| **Selective Risk** | 0.342 | 0.309 | 0.273 | 0.221 | 0.152 | 0.138 | 0.133 | **0.128** |

### 3. Live Browser Studio (`cliffnet/` v2.0 + `CliffLM v1.0`)
- **`CliffNet v2.0` (`7,907` params, grad check `4.53e-08`):** ID `MAE(α)=0.0416`, `R²=0.9969`, `Big-O=100%`, `Hotspot±1=100%`, `ECE 0.0011 → 0.0`; OOD unseen families `MAE(α)=0.1229`, `Big-O=100%`, `Hotspot±1=87.5%`.
- **`CliffLM v1.0` (`39,933` params, 4 causal heads, grad check `1.09e-07`):** `val_exact_match = 100.0%`, specialized purely on structured `<think>`/`<answer>` scaling-law traces (not a general-purpose cloud chatbot).

---

## Quick Start

### Install
```bash
git clone https://github.com/tarang18/cliffnet-ai.git
cd cliffnet-ai
pip install -r requirements.txt
```

### 1. Strict JSON Prediction CLI (`src.cli`, offline CPU-only)
```bash
python -m src.cli path/to/file.py --func my_func --n-arg n --budget 1s
```
Example output:
```json
{"size_parameter":"source","time":{"class":"O(n**2)","coef_ops":3.798,"r2":0.7},"space":{"class":"O(n)","coef_bytes":26.28,"r2":0.65},"knee":{"resource":"time","budget":"1s","n_crit":1460.0,"n_crit_bucket":"1e3-1e4"},"blame":[{"line":105,"role":"dominant","resource":"time","class":"O(n**2)","share":0.2795,"confidence":0.5232}],"confidence":0.5686,"abstain":false}
```

### 2. Regenerate Every Number From Scratch (Python 3.12+)
```bash
python scripts/reproduce.py --seed 42
```

### 3. Speedscope, Native/GIL Profilers, Baseline History, PR Bot, HTML Report & Badge
```bash
# Auto-Fix diff, batch preview, SARIF, Speedscope, HTML explorer & PR baseline
python -m cliffnet.cli path/to/script.py --diff-fix
python -m cliffnet.cli --scan src/ --fix-all-preview
python -m cliffnet.cli --scan src/ --fail-above "O(n^2)" --format sarif > cliffnet.sarif
python -m cliffnet.cli --scan src/ --format speedscope > repo.speedscope.json
python -m cliffnet.cli --scan src/ --export-html report.html
python -m cliffnet.cli --scan src/ --save-baseline results/baseline.json --append-history results/history.jsonl
python -m cliffnet.cli --scan src/ --compare-baseline results/baseline.json --fail-on-regression
python -m cliffnet.cli --scan src/ --badge

# v4 strict JSON / Speedscope + opt-in native C vs Python & thread/GIL profiling + optional local Ollama
python -m src.cli file.py --func f --n-arg n --format speedscope > blame.speedscope.json
python -m src.cli file.py --func f --n-arg n --profile-native --profile-threads 4 --sample-n 1000
python -m src.cli file.py --func f --n-arg n --ollama
```
Pre-commit hook (`.pre-commit-config.yaml`):
```yaml
repos:
  - repo: https://github.com/tarang18/cliffnet-ai
    rev: main
    hooks:
      - id: cliffnet-complexity-gate
```
Pytest assertion (`Python 3.12+` oracle):
```python
from src.pytest_helper import assert_complexity
assert_complexity(my_fn, {"kind": "list_int", "size_param": "arr", "scale": "poly"}, max_time="O(n log n)")
```

### 4. Hosting (Live + Optional Vercel Serverless)
- **Live now (GitHub Pages):** `https://tarang18.github.io/cliffnet-ai/` (free HTTPS CDN, runs entirely client-side).
- **Optional Vercel deploy:** Import this repository into Vercel — `vercel.json` serves `docs/` and exposes `POST /api/chat` (`api/chat.js`, zero external API keys required).

### 5. Run Test Suites
```bash
python -m unittest discover -s tests -v        # v2 + CliffLM (Python 3.11+)
python -m unittest discover -s tests_src -v    # v4 empirical oracle & predictor (Python 3.12+)
```

---

## Competitive Comparison (GitHub Ecosystem)

| Tool | Primary Focus | Time & Space Big-O | Budget Knee (`n*`) | Line Blame | Speedscope / Native / Threads | Longitudinal CI & PR Bot | VS Code / Browser Chat |
|---|---|---|---|---|---|---|---|
| **`CliffNet AI` (this repo)** | Scaling laws, knee `n*`, blame & offline chat | **Yes (both)** | **Yes** | **Yes** (`sys.monitoring` + attention) | **Yes** (Speedscope 0.1.0, `cProfile` C/Py split, GIL check) | **Yes** (SARIF, baseline, PR bot, pre-commit, pytest, HTML report) | **Yes** (`vscode-cliffnet/` + live chat + optional Ollama) |
| `pberkes/big_O` | Runtime curve fitting | Time only | No | No | No (runs code) | Library only | No |
| `plasma-umass/scalene` | CPU/GPU/memory profiler | No (absolute profile) | No | Yes (runtime + native C) | No | CLI/HTML | No |
| `bloomberg/memray` + `pytest-memray` | Native/Python heap profiler | No (peak/alloc traces) | No | Yes (alloc stacks) | No | `pytest-memray` | No |
| `P403n1x87/austin` | Frame-stack sampling profiler | No | No | Yes (threads/sampling) | No | CLI/TUI | No |
| `rohaquinlop/complexipy` | Cognitive complexity linter | No | No | Function-level | Yes (Rust AST) | CLI / CI / SARIF-style | No |
| `radon` / `flake8-mccabe` | Cyclomatic / MI / Halstead | No | No | Function-level | Yes | CLI / flake8 | No |
| `CodSpeedHQ/action` (`pytest-codspeed`) | Continuous perf regression CI | No (relative delta) | No | Flamegraph diff | No | GitHub PR bot | No |
| `pyinstrument` / `pytest-benchmark` | Call-tree timing / microbench | No | No | Call stacks | No | pytest | No |
| `facebookresearch/BigOBench` / `CodeComplex` | Research datasets & benchmarks | Big-O labels | No | No (function-level) | Benchmark corpora | N/A | No |

> **Remaining honest hardware limits:** Deep native C/Rust heap allocation tracing (`memray`'s C `malloc` interceptor) and hosted multi-tenant SaaS dashboards (`CodSpeed` cloud) remain outside a zero-dependency Python/browser tool. Local `Qwen2.5-Coder-1.5B-Instruct` QLoRA training/evaluation stays honestly marked `blocked_no_local_llm_runtime` on the `7.88 GB` reference host; users with a local Ollama server can connect straight via `--ollama` or the `Local LLM` toggle in `AI Chat`.

---

## Repository Structure

```text
vscode-cliffnet/  # Zero-dependency VS Code extension (CodeLens, hover, diagnostics, Studio link)
api/              # Optional Vercel serverless POST /api/chat endpoint (zero API key)
config/           # Pinned default.toml (SHA-256 hashes), class_vocab, output_schema, grammar.gbnf, builtin_costs
.pre-commit-hooks.yaml  # Pre-commit complexity gate hook
vercel.json       # Optional 1-click Vercel hosting config
src/              # v4.0.0 empirical oracle, dataset miner, unified adapters, evaluator & predict CLI
  oracle/         # sys.monitoring (LINE|JUMP) + tracemalloc + Lawson-Hanson NNLS + K=3 stability
  data/           # 4-repo miner, 30 adversarial seeds, AST-hash dedup, repo-level split, features
  model/          # ModelAdapter + GBDT + AST Encoder + QwenGGUFAdapter + baselines
  eval/           # Macro-F1, All@1, coef/knee err, blame strict & loop-nest, ECE, risk-coverage, RSS/latency
data/v4/          # dataset.jsonl, no_probe_dataset.jsonl, splits.json, mining_report.json
models/           # Frozen SHA-256-pinned GBDT & encoder artifacts (352 KB total)
results/          # RESULTS.md, results.json, phase1_hand_adjudicated.json
scripts/          # reproduce.py, train_qwen_lora.py, export_gguf.sh
cliffnet/         # v2.0.0 AST Self-Attention, CliffLM v1, static metrics, auto-optimizer, CI scanner, API
docs/             # Live GitHub Pages studio + PLAN.md, DECISIONS.md, LIMITS.md
tests/            # v2 + CliffLM tests
tests_src/        # v4 pipeline, schema, dedup, zero-leakage & CLI tests
```

---

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before opening a pull request or reporting sandbox issues.
- See [CHANGELOG.md](CHANGELOG.md) for release notes and [docs/LIMITS.md](docs/LIMITS.md) for an honest breakdown of what the tool cannot measure.

---

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 `tarang18`.
