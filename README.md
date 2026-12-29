# CliffNet AI v2 + CliffLM v1

**Two from-scratch pure-NumPy neural models running together offline in `< 1 ms` in Python and directly in any browser:**

1. **`CliffNet v2.0`** (`7,907` params) — Multi-Task AST Self-Attention Neural Network predicting continuous empirical runtime scaling exponents (α), peak memory growth (β), exact SLA timeout cliffs (N\*), temperature-scaled confidence & predictive entropy, OOD trust tier, and line-level hotspot attribution.
2. **`CliffLM v1.0`** (`39,933` params) — Specialized 4-head causal decoder-only Transformer micro-LLM trained from scratch in pure NumPy generating autoregressive `<think>...</think> <answer>...</answer>` chain-of-thought reasoning traces over CliffNet's structural diagnosis.

> **Live Interactive Studio (zero backend, zero API key):** https://tarang18.github.io/cliffnet-ai/
>
> **Honest Scope:** `CliffLM` is a compact domain-specific causal Transformer micro-LLM (`39,933` params; `47,840` combined with `CliffNet`) trained exclusively on structured scaling-law reasoning traces — **not** a general-purpose cloud chatbot. Zero PyTorch, zero GPU, zero external LLM APIs.

---

## What's New in v2.0

Inspired by real gaps across open-source complexity & profiling tools (empirical curve fitting, per-line CPU/memory profiling, Halstead/Cyclomatic/Cognitive metrics, CI PR gates, and calibrated complexity classification — all implemented from scratch here):

- **`CliffLM v1.0` Causal Transformer Micro-LLM** (`cliffnet/lm.py`, `cliffnet/train_lm.py`) — pure-NumPy 1-layer 4-head masked self-attention decoder with analytical backprop (`grad check 1.09e-07`), exported directly to `docs/lm_weights.json` for streaming token generation in JS.
- **Confidence Calibration & Trust Tier** — temperature scaling (`T = 0.5`, `ECE: 0.0011 → 0.0`), predictive Shannon entropy, and pooled-embedding centroid OOD distance (`ood_dist_p95 = 6.4185`) classifying outputs as `HIGH`, `MODERATE`, or `LOW` trust.
- **Static Complexity Suite** (`cliffnet/metrics.py`) — McCabe Cyclomatic Complexity (`A–F`), Cognitive Complexity, Halstead (`volume`, `difficulty`, `effort`), and Maintainability Index (`0–100`, `A–C`).
- **Auto-Optimizer with Unified Diff & Speedup Proof** (`cliffnet/optimizer.py`) — safe rewrites for `x in list` → `set`, `list.pop(0)` → `deque.popleft()`, string `+=` loops → list + `''.join()`, `.index()` lookups, and unmemoized branching recursion → `@lru_cache`, with live before→after CliffNet re-analysis (`~1,105.5× faster at N=10K` on the `dedup` trap in Python AST mode).
- **CI Repo Gate CLI** (`cliffnet/cli.py`) — `--scan <dir>`, `--fail-above <Big-O>`, `--diff-fix`, `--calibrate-snippet`, and UTF-8 BOM safe parsing.
- **Multi-Language Live Studio** (`docs/`) — interactive 3-tab web app (`Analyze & Reason`, `CI Gate & CLI`, `Benchmarks & Model Card`) supporting `Python (AST)`, `JavaScript`, `Java`, and `C++`, streaming `<think>`/`<answer>` reasoning, `Apply Fix` live refactoring, custom CPU `(α, log10(c))` calibration override, and live JSON benchmark loading.

---

## Architecture

```
Source Code (Python AST / JS / Java / C++ cues)
    │
    ▼
Node Feature Extractor  (cliffnet/parser.py, L × 36 features)
  • Control flow, loop coupling, path-aware recursion (IfExp-safe)
  • Container alias tracking (list vs set/dict/str), hidden O(n) stdlib traps
    │
    ▼
CliffNet v2.0 (7,907 params, Pure NumPy, d_model = 28)
  • Linear + GELU + LayerNorm -> Scaled Dot-Product Self-Attention -> FFN
  • Supervised Attention Pooling -> Line-Level Hotspot Heatmap
  • Heads: Runtime α, Latency log10(c), Memory β, Temp-Scaled 7-Class Big-O
  • Post-hoc: Split-Conformal 90% bands, Temp Scaling (ECE), OOD Centroid Trust
    │
    ▼  (structured diagnostic tokens: CLS_*, ALP_*, MEM_*, TRAP_*, RISK_*, CONF_*)
CliffLM v1.0 (39,933 params, 4-Head Causal Transformer, vocab = 189, d_model = 48)
  • Masked causal self-attention decoder with autoregressive token generation
  • Streams <think> ... </think> <answer> ... </answer> offline in Python & JS
```

---

## Real Measured Benchmarks

All numbers below are loaded directly from [`benchmarks/report.json`](benchmarks/report.json) / [`docs/report_v2.json`](docs/report_v2.json) and [`benchmarks/lm_report.json`](benchmarks/lm_report.json).

### 1. CliffNet v2.0 (`7,907` params · CPU train `17.43s` · Grad check `4.53e-08`)

Calibration (`cal`, `n = 31`): `alpha_q90 = 0.0969`, `beta_q90 = 0.0804`, `logc_q90 = 0.1116`, `temperature = 0.5`, `ECE = 0.0011 → 0.0`, `ood_dist_p95 = 6.4185`.

#### In-Distribution Held-Out Test (`n = 62`)

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot (±1 ln) ↑ | 90% Cov (α) | Median Infer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CliffNet_Full (Attention)** | **0.0416** | **0.9969** | **0.0366** | **100.0%** | **1.000** | **100.0%** | **91.9%** | **0.291 ms** |
| Ablation_NoAttention | 0.0771 | 0.9826 | 0.0600 | 100.0% | 1.000 | 64.5% | 91.9% | 0.201 ms |
| Baseline_Ridge | 0.3519 | 0.7583 | 0.3163 | — | — | — | — | — |
| Baseline_LoopDepthHeuristic | 0.1602 | 0.9080 | — | 74.2% | 0.810 | — | — | — |

#### Out-of-Distribution — Completely Unseen Program Families (`n = 56`)

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot (±1 ln) ↑ | 90% Cov (α) | Median Infer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CliffNet_Full (Attention)** | **0.1229** | **0.9835** | **0.1387** | **100.0%** | **1.000** | **87.5%** | 41.1%\* | 0.300 ms |
| Ablation_NoAttention | 0.1490 | 0.9776 | 0.1484 | 100.0% | 1.000 | 73.2% | 69.6% | 0.211 ms |
| Baseline_Ridge | 0.5058 | 0.7272 | 0.3053 | — | — | — | — | — |
| Baseline_LoopDepthHeuristic | 0.2660 | 0.8506 | — | 62.5% | 0.595 | — | — | — |

*\*Split-conformal intervals guarantee nominal 90% coverage only on exchangeable (ID) data — under unseen OOD family shift, residuals widen as expected. See [MODEL_CARD.md](MODEL_CARD.md).*

### 2. CliffLM v1.0 (`39,933` params · CPU train `8.68s` · Grad check `1.09e-07`)

| Metric | Value |
|---|---:|
| Architecture | 1-layer 4-head causal decoder-only Transformer (`d_model=48`, `max_len=56`) |
| Vocabulary | `189` tokens (structured diagnostic + `<think>`/`<answer>` reasoning) |
| Train Loss (epoch 1 → 65) | `3.9802 → 0.0016` |
| Val Loss (epoch 1 → 65) | `2.5822 → 0.0044` |
| Val Exact Match | **`100.0%`** |
| Val Token Accuracy | **`100.0%`** |

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/tarang18/cliffnet-ai.git
cd cliffnet-ai
pip install -r requirements.txt
```

### 2. Analyze Any File, Print Auto-Fix Diff, or Run CI Gate
```bash
# Single file + CliffLM <think>/<answer> reasoning + auto-optimizer diff
python -m cliffnet.cli path/to/script.py --diff-fix

# Scan an entire repository and fail CI above O(n^2)
python -m cliffnet.cli --scan src/ --fail-above O(n^2)

# Print CPU self-calibration snippet to measure your hardware's (alpha, log10_c)
python -m cliffnet.cli --calibrate-snippet

# Raw JSON output
python -m cliffnet.cli path/to/script.py --json
```

### 3. Run the REST API Server
```bash
python -m cliffnet.api
curl -X POST http://127.0.0.1:5055/predict \
  -H "Content-Type: application/json" \
  -d '{"code": "def dedup(a):\n    seen = []\n    for x in a:\n        if x not in seen:\n            seen.append(x)\n    return seen"}'
```

### 4. Retrain Both Models & Verify Tests
```bash
python -m cliffnet.train
python -m cliffnet.train_lm
python -m unittest discover -s tests -v
```

---

## Repository Structure

```
cliffnet/
  parser.py       # Python AST + dataflow + path-aware recursion extractor (BOM-safe)
  dataset_gen.py  # Real perf_counter_ns + tracemalloc benchmark generator
  model.py        # CliffNet v2 pure-NumPy Self-Attention + Temp Scaling + OOD centroid
  lm.py           # CliffLM v1 pure-NumPy 4-head causal decoder-only Transformer
  metrics.py      # Cyclomatic, Cognitive, Halstead & Maintainability Index
  optimizer.py    # Safe auto-rewrites, unified diff & live speedup estimator
  predict.py      # Timeout-cliff solver, reasoning integration & custom CPU override
  train.py        # CliffNet training, calibration, ablation & baseline pipeline
  train_lm.py     # CliffLM training, gradient check & JS weight export
  cli.py          # Single-file, --scan CI gate, --diff-fix & --calibrate-snippet
  api.py          # Hardened Flask REST API serving CliffNet + CliffLM
weights/          # cliffnet_v1.{npz,json} & clifflm_v1.{npz,json}
benchmarks/       # report.json, lm_report.json, results_table.md & grad_check.json
docs/             # Zero-dependency live browser studio (GitHub Pages)
tests/            # Gradient checks, parser, metrics, optimizer, LM & API tests
MODEL_CARD.md     # Honest scope, limitations & intended use
RESEARCH.md       # Problem formulation, ablations & OOD discoveries
```

---

## License

MIT License — Copyright (c) 2026 `tarang18`
