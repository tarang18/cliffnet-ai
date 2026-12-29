# CliffNet AI

**A from-scratch pure-NumPy AST Self-Attention Neural Network that predicts continuous empirical runtime scaling exponents ($\alpha$), peak memory growth ($\beta$), exact SLA timeout cliffs ($N^*$), and bottleneck source lines — running offline in `< 0.5 ms` in Python and directly in any browser.**

> **Live Interactive Demo (zero backend, zero API key):** https://tarang18.github.io/cliffnet-ai/

---

## Why CliffNet Is Different

Existing code-complexity tools (`CodeComplex`, `MECO`, `CoRCoD`) treat complexity as a **discrete text-classification bucket** (`O(n)` vs `O(n^2)`). That leaves developers guessing when a function will actually hurt in production.

**CliffNet** jointly learns four continuous & interpretable targets directly from **real profiled wall-clock timings (`perf_counter_ns`) and `tracemalloc` peak heap measurements**:

1. **Continuous runtime exponent $\hat{\alpha}$** ($T(n) \approx c \cdot n^\alpha$) with a **90% split-conformal prediction interval**
2. **Continuous peak memory exponent $\hat{\beta}$** ($M(n) \approx d \cdot n^\beta$) with a **90% conformal interval**
3. **Timeout Cliff Solver $N^*$** — *"At what input size $N$ will this function breach `100ms`, `1s`, or `10s`?"* (median, conservative, and optimistic bounds)
4. **Line-Level Attention Hotspot Attribution** — supervised self-attention pooling highlights the exact offending AST line (catching hidden traps like `x in list`, `list.pop(0)`, string `+=` in loops, `slice` copies, and unmemoized branching recursion while distinguishing mutually exclusive ternary binary search!)

Everything runs **100% locally** (`7,907` trained parameters, pure NumPy in Python and pure JavaScript in the browser — **zero PyTorch, zero GPU, zero paid API keys**).

---

## Architecture

```
Python Source
    │
    ▼
AST + Dataflow Node Extractor  (cliffnet/parser.py, L × 36 features)
  • Control flow, loop-bound coupling, path-aware recursion analysis
  • Container alias tracking (list vs set/dict/str), hidden O(n) stdlib traps
    │
    ▼
Linear Projection + GELU + LayerNorm
    │
    ▼
Scaled Dot-Product Self-Attention + Residual + LayerNorm   (d_model = 28)
    │
    ▼
Residual FFN (28 → 56 → 28, GELU) + LayerNorm
    │
    ▼
Supervised Attention Pooling  ──►  Line-Level Hotspot Heatmap
    │
    ├──► Head 1: Runtime Exponent α   (Huber loss + Split-Conformal 90% band)
    ├──► Head 2: Latency Intercept log₁₀(c)  ──►  Timeout Cliff N*
    ├──► Head 3: Memory Exponent β    (Huber loss + Split-Conformal 90% band)
    └──► Head 4: 7-Class Big-O Probs  (Cross-Entropy)
```

Every backward-pass gradient is **hand-derived in pure NumPy** and verified against central finite differences:
- **`max_relative_error = 4.53 × 10⁻⁸`** (`benchmarks/grad_check.json`)

---

## Real Measured Benchmarks

Trained from scratch on CPU in **`14.58s`** across **`490` empirically profiled Python variants** (`39` algorithmic & anti-pattern families, strictly split into `train` / `val` / `cal` / `test` / **`ood_test` unseen program families**):

### In-Distribution Held-Out Test (`n = 62`)

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot (±1 ln) ↑ | 90% Cov (α) | Median Infer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CliffNet Full (Attention)** | **0.0406** | **0.9964** | **0.0359** | **100.0%** | **1.000** | **100.0%** | **90.3%** | **0.294 ms** |
| Ablation: No Attention (Mean Pool) | 0.0740 | 0.9837 | 0.0622 | 100.0% | 1.000 | 64.5% | 91.9% | 0.197 ms |
| Baseline: Ridge Regression | 0.3597 | 0.7526 | 0.3159 | — | — | — | — | — |
| Baseline: Max-Loop-Depth Heuristic | 0.1504 | 0.9152 | — | 74.2% | 0.810 | — | — | — |

### Out-of-Distribution — Completely Unseen Program Families (`n = 56`)

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot (±1 ln) ↑ | 90% Cov (α) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CliffNet Full (Attention)** | **0.1052** | **0.9869** | **0.1060** | **100.0%** | **1.000** | **87.5%** | 53.6%* |
| Ablation: No Attention (Mean Pool) | 0.1151 | 0.9823 | 0.1479 | 100.0% | 1.000 | 73.2% | 85.7% |
| Baseline: Ridge Regression | 0.5072 | 0.7252 | 0.3053 | — | — | — | — |
| Baseline: Max-Loop-Depth Heuristic | 0.2725 | 0.8454 | — | 62.5% | 0.595 | — | — |

*\*Split-conformal intervals guarantee nominal 90% coverage only under exchangeable (ID) data — under OOD family shift, residuals widen as expected. See [MODEL_CARD.md](MODEL_CARD.md) for full scientific analysis.*

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/tarang18/cliffnet-ai.git
cd cliffnet-ai
pip install -r requirements.txt
```

### 2. Analyze Any Python File (CLI)
```bash
python -m cliffnet.cli path/to/script.py
python -m cliffnet.cli path/to/script.py --json
```

### 3. Run the REST API Server
```bash
python -m cliffnet.api
curl -X POST http://127.0.0.1:5055/predict \
  -H "Content-Type: application/json" \
  -d '{"code": "def dedup(a):\n    seen = []\n    for x in a:\n        if x not in seen:\n            seen.append(x)\n    return seen"}'
```

### 4. Retrain From Scratch & Verify Gradients
```bash
python -m cliffnet.train
python -m unittest discover -s tests -v
```

---

## Repository Structure

```
cliffnet/
  parser.py       # Python AST + dataflow + path-aware recursion feature extractor
  dataset_gen.py  # Real perf_counter_ns + tracemalloc empirical benchmark generator
  model.py        # Pure-NumPy Self-Attention Neural Net + exact backprop + AdamW + conformal
  predict.py      # Timeout-cliff solver, scaling curve & line-attribution API
  train.py        # Training, gradient check, ablation & baseline evaluation pipeline
  cli.py          # Command-line analyzer
  api.py          # Hardened Flask REST API (64 KB code cap, security headers)
weights/          # Trained cliffnet_v1.npz & cliffnet_v1.json checkpoints
benchmarks/       # Real report.json, results_table.md & grad_check.json
docs/             # Zero-dependency live browser demo (GitHub Pages)
tests/            # Gradient check, parser, cliff solver, model & API tests
MODEL_CARD.md     # Limitations, assumptions & intended use
RESEARCH.md       # Problem formulation, ablations & OOD discoveries
```

---

## License

MIT License — Copyright (c) 2026 `tarang18`
