<div align="center">

<a href="https://tarang18.github.io/cliffnet-ai/">
  <img src="assets/banner.png" alt="CliffNet AI — Offline AI that finds the cliff before code falls off it" width="100%" />
</a>

<br/>

<img src="assets/logo.svg" alt="CliffNet AI Logo" width="60" height="60" />

# CliffNet AI

**Predict when any Python, JS, Java, or C++ function slows down, breaches your SLA budget (`N*`), and which exact line is guilty — 100% offline, zero API keys.**

[![Try Live Studio](https://img.shields.io/badge/▶_Try_Live_Offline_Studio-5df2a8?style=for-the-badge&logoColor=05110b)](https://tarang18.github.io/cliffnet-ai/)
[![Repo Explorer](https://img.shields.io/badge/📊_Repo_Complexity_Explorer-22d3ee?style=for-the-badge&logoColor=080c12)](https://tarang18.github.io/cliffnet-ai/repo_report.html)
[![Release](https://img.shields.io/badge/Release-v4.3.0-34d399?style=for-the-badge)](https://github.com/tarang18/cliffnet-ai/releases)

[![GitHub Stars](https://img.shields.io/github/stars/tarang18/cliffnet-ai?style=flat-square&color=a3e635)](https://github.com/tarang18/cliffnet-ai/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/tarang18/cliffnet-ai?style=flat-square&color=22d3ee)](https://github.com/tarang18/cliffnet-ai/network/members)
[![License: MIT](https://img.shields.io/badge/License-MIT-a3e635?style=flat-square)](LICENSE)
[![CI](https://github.com/tarang18/cliffnet-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/tarang18/cliffnet-ai/actions/workflows/ci.yml)
[![Pages](https://github.com/tarang18/cliffnet-ai/actions/workflows/pages.yml/badge.svg)](https://tarang18.github.io/cliffnet-ai/)
[![Python 3.11+ | 3.12+ oracle](https://img.shields.io/badge/Python-3.11%2B%20%7C%203.12%2B%20oracle-22d3ee?style=flat-square)](pyproject.toml)
[![CPU Only · Zero API Key](https://img.shields.io/badge/Inference-Offline%20CPU--Only-34d399?style=flat-square)](docs/LIMITS.md)

**[Live App](https://tarang18.github.io/cliffnet-ai/)** · **[Quick Start](#-quick-start)** · **[Screenshots](#-product-tour)** · **[Benchmarks](#-verified-benchmarks)** · **[VS Code Extension](vscode-cliffnet/)** · **[PR Bot](.github/workflows/cliffnet-pr-bot.yml)** · **[Limits](docs/LIMITS.md)**

</div>

---

## ⚡ Why Developers Use CliffNet AI

A function passes unit tests in `0.2 ms` with 20 items — then **freezes production** at 20,000 users because of one innocent-looking `if x not in seen:` inside a loop.

Traditional tools either guess Big-O with no data, or force you to profile prod traffic after the outage. **CliffNet AI** stops that in one offline workflow:

| What you get | How it works |
|---|---|
| **Time & Space Big-O** | Empirical Python `3.12+` `sys.monitoring` (`LINE \| JUMP`) + `tracemalloc` oracle — zero wall-clock-only labels |
| **SLA Breaking Point (`N*`)** | Tells you *exactly* when you cross `100ms`, `1s`, `10s`, or `256 MB` RAM budgets |
| **Exact Culprit Line** | Line-level blame (`89.8%` Top-1 strict / `92.5%` loop-nest) + attention heatmap |
| **Before → After Fix + Speedup** | Safe auto-optimizer rewrites (`list`→`set`, `pop(0)`→`deque`, `+=`→`join`, `@lru_cache`) with diff & cloud-cost delta |
| **Strict Schema JSON + Abstention** | Draft 2020-12 contract + GBNF grammar + calibrated confidence (`abstain: true` when unsure) |
| **Whole Ecosystem** | Browser AI Chat, CLI, Speedscope `0.1.0`, SARIF `2.1.0`, GitHub PR Bot, pre-commit, pytest, VS Code extension & optional Ollama |

```python
# Passes tests in 0.1 ms — crashes SLAs in production!
def dedup(items):
    seen = []                  # <- L2: CliffNet flags O(n^2) trap
    for x in items:
        if x not in seen:      # <- L4: Dominant hotspot (linear scan)
            seen.append(x)
    return len(seen)
```
```json
{"size_parameter":"items","time":{"class":"O(n**2)","coef_ops":0.00639,"r2":0.92},"space":{"class":"O(n)","coef_bytes":86.5,"r2":0.88},"knee":{"resource":"time","budget":"1s","n_crit":275000.0,"n_crit_bucket":"1e5-1e6"},"blame":[{"line":4,"role":"dominant","resource":"time","class":"O(n**2)","share":0.74,"confidence":0.91}],"confidence":0.83,"abstain":false}
```
> Switching `seen = []` → `seen = set()` drops scaling from **`O(n^2)` → `O(n)`** (`~234×` faster projected at `N = 10,000`).

---

## 🖼 Product Tour

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://tarang18.github.io/cliffnet-ai/"><img src="assets/screenshot-hero.png" alt="CliffNet AI Hero & Live Circuit Grid" /></a>
      <p align="center"><strong>1. Live Offline Hero &amp; Circuit Canvas</strong><br/>Animated circuit-grid canvas, drifting aurora, geometric cliff-cut logo &amp; live <code>OFFLINE / ONLINE</code> theme toggle.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://tarang18.github.io/cliffnet-ai/"><img src="assets/screenshot-studio.png" alt="CliffNet AI Analysis Console & CliffLM Reasoning" /></a>
      <p align="center"><strong>2. Analysis Console &amp; CliffLM Reasoning</strong><br/>Line-level attention heatmap, 4-head causal <code>&lt;think&gt; → &lt;answer&gt;</code> token stream, calibrated confidence, entropy &amp; trust tier.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://tarang18.github.io/cliffnet-ai/"><img src="assets/screenshot-pred.png" alt="Log-Log Runtime Curve & Big-O Probability Bars" /></a>
      <p align="center"><strong>3. Scaling Curve &amp; Probability Distribution</strong><br/>Log-log runtime curve with 90% conformal band, <code>N*</code> timeout cliff marker &amp; temperature-scaled class probabilities.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://tarang18.github.io/cliffnet-ai/"><img src="assets/screenshot-ci.png" alt="CLI Auto-Fix Diffs, Repo Gate & GitHub Actions" /></a>
      <p align="center"><strong>4. CLI, Auto-Fix Diffs &amp; CI Gate</strong><br/>Tabbed <code>--diff-fix</code>, <code>--scan</code>, GitHub Actions YAML &amp; Python <code>3.12+</code> oracle snippets with one-click copy.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://tarang18.github.io/cliffnet-ai/"><img src="assets/screenshot-online.png" alt="Online Mode Toggle & Cloud Add-Ons Drawer" /></a>
      <p align="center"><strong>5. Optional Online Mode (Violet Theme)</strong><br/>Shifts the live canvas &amp; UI accent to violet and opens the optional cloud add-ons panel while analysis stays local.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://tarang18.github.io/cliffnet-ai/"><img src="assets/screenshot-bench.png" alt="Live Verified Benchmarks from report_v2.json" /></a>
      <p align="center"><strong>6. Live Verified Benchmarks</strong><br/>Fetches real metrics directly from <code>docs/report_v2.json</code> &amp; <code>docs/lm_report.json</code> (100% Big-O acc, 91.9% coverage).</p>
    </td>
  </tr>
</table>

---

## 🚀 Quick Start

### Option A — Use Instantly in Browser (Zero Install)
Open **[tarang18.github.io/cliffnet-ai](https://tarang18.github.io/cliffnet-ai/)** — runs `CliffNet v2` (`7,907` params) + `CliffLM v1` (`39,933` params) completely inside your browser. Zero accounts, zero API keys, zero code sent to any server.

### Option B — CLI & Offline Predictor
```bash
git clone https://github.com/tarang18/cliffnet-ai.git
cd cliffnet-ai
pip install -r requirements.txt

# Strict v4 JSON contract (offline, CPU-only, <= 6 ms p95)
python -m src.cli path/to/file.py --func my_func --n-arg n --budget 1s

# Export Speedscope 0.1.0 flamegraph (drag-and-drop into speedscope.app)
python -m src.cli path/to/file.py --func my_func --n-arg n --format speedscope > blame.speedscope.json

# Auto-fix diff, batch preview, repo explorer HTML & baseline regression gate
python -m cliffnet.cli path/to/script.py --diff-fix
python -m cliffnet.cli --scan src/ --fix-all-preview
python -m cliffnet.cli --scan src/ --export-html report.html
python -m cliffnet.cli --scan src/ --save-baseline results/baseline.json --append-history results/history.jsonl
python -m cliffnet.cli --scan src/ --compare-baseline results/baseline.json --fail-on-regression

# Opt-in native C vs Python attribution & GIL/thread contention check
python -m src.cli path/to/file.py --func my_func --n-arg n --profile-native --profile-threads 4 --sample-n 1000

# Optional local Ollama enhancement (strictly loopback 127.0.0.1)
python -m src.cli path/to/file.py --func my_func --n-arg n --ollama
```

### Option C — GitHub Actions PR Bot, SARIF & Pre-Commit
- Copy [`.github/workflows/cliffnet-pr-bot.yml`](.github/workflows/cliffnet-pr-bot.yml) for sticky `<!-- cliffnet-ai-bot -->` PR regression tables + SARIF 2.1.0 Code Scanning inline annotations.
- Add to `.pre-commit-config.yaml`:
```yaml
repos:
  - repo: https://github.com/tarang18/cliffnet-ai
    rev: main
    hooks:
      - id: cliffnet-complexity-gate
```
- Assert complexity right in `pytest` (`Python 3.12+` oracle):
```python
from src.pytest_helper import assert_complexity
assert_complexity(my_fn, {"kind": "list_int", "size_param": "arr", "scale": "poly"}, max_time="O(n log n)")
```

### Option D — VS Code Extension & Optional Vercel API
- **VS Code Extension ([`vscode-cliffnet/`](vscode-cliffnet/)):** Inline Big-O CodeLens, 1s knee hover cards & culprit squiggles for Python, JS/TS, Java & C++ (zero dependencies).
- **1-Click Vercel Hosting:** Import this repo into Vercel to serve `docs/` + `POST /api/chat` (`vercel.json` + `api/chat.js`, zero API keys required).

---

## ⚔️ How CliffNet AI Compares

| Tool | Primary Focus | Time & Space Big-O | Budget Knee (`N*`) | Line Blame | Speedscope / Native / Threads | Longitudinal CI & PR Bot | VS Code / Browser Chat |
|---|---|---|---|---|---|---|---|
| **`CliffNet AI`** | **Scaling laws, knee `N*`, blame & chat** | **Yes (both)** | **Yes** | **Yes** | **Yes** | **Yes** (SARIF, baseline, PR bot, HTML) | **Yes** (`vscode-cliffnet/` + live chat) |
| `pberkes/big_O` | Runtime curve fitting | Time only | No | No | No | Library only | No |
| `plasma-umass/scalene` | CPU/GPU/memory profiler | No | No | Yes (incl. native C) | Yes | CLI/HTML | No |
| `bloomberg/memray` | Native/Python heap profiler | No | No | Yes (alloc stacks) | Yes | `pytest-memray` | No |
| `P403n1x87/austin` | Frame-stack sampling profiler | No | No | Yes | Threads | CLI/TUI | No |
| `rohaquinlop/complexipy` | Cognitive complexity linter | No | No | Function-level | No | CLI / CI | No |
| `radon` / `flake8-mccabe` | Cyclomatic / MI / Halstead | No | No | Function-level | No | CLI / flake8 | No |
| `CodSpeedHQ/action` | Continuous perf regression CI | No | No | Flamegraph diff | No | GitHub PR bot | No |
| `BigOBench` / `CodeComplex` | Research datasets | Big-O labels | No | No | No | N/A | No |

---

## 📊 Verified Benchmarks

> **No fake numbers, ever.** Every number below is regenerated from one command (`python scripts/reproduce.py --seed 42`) and committed in [`results/RESULTS.md`](results/RESULTS.md).

- **Phase 1 Hand-Adjudicated Oracle (`n = 10`):** Time **`100%`**, Space **`90%`**, Self-Consistency **`100%`**, Exact 2-Run Repeatability **`100%`**
- **Corpus Mining:** `534` pure functions across `algorithms`, `thealgorithms`, `more_itertools`, `boltons`, stdlib & `30` adversarial seeds → `532` AST-deduped → **`395` stable (`74.2%`)** (`137` unstable explicitly logged)
- **Held-Out Repo Split (`n = 187` unseen functions):** `gbdt_ast_probe` achieves **`All@1 = 0.658`**, **Blame T1/T3 = `0.898/0.963` (strict) & `0.925/0.968` (loop-nest)**, **`ECE = 0.143`**, **`5.62 ms` p95 latency**, **`52.1 MB` RSS**, **`100%` valid JSON schema**.

<details>
<summary><strong>Click to expand full v4.0 ablation table & risk–coverage curve</strong></summary>

| Model | Status | Time F1 | Space F1 | All@1 | Coef Err (T/S) | Knee Bucket | Blame T1/T3 (S) | Blame T1/T3 (N) | ECE | p50/p95 ms | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_O(n)` | measured | 0.086 | 0.053 | 0.150 | 0.22/0.77 | 0.316 | 0.000/0.000 | 0.000/0.000 | 0.050 | 0.98/2.21 | 0.0 KB |
| `static_rules` | measured | 0.284 | 0.317 | 0.380 | 0.30/0.56 | 0.503 | 0.316/0.604 | 0.781/0.888 | 0.300 | 1.07/2.25 | 1.0 KB |
| `probe_only` | measured | **0.627** | 0.510 | 0.647 | **0.00**/0.50 | **0.845** | 0.882/0.947 | 0.920/0.963 | 0.333 | 0.09/0.13 | 0.0 KB |
| `gbdt_no_probe` | measured | 0.404 | 0.353 | 0.417 | 0.32/0.44 | 0.583 | 0.267/0.642 | 0.316/0.824 | 0.318 | 4.28/5.61 | 125.0 KB |
| **`gbdt_ast_probe`** | measured | 0.559 | 0.438 | **0.658** | 0.19/**0.10** | 0.727 | **0.898/0.963** | **0.925/0.968** | **0.143** | 4.38/5.62 | 142.9 KB |
| `encoder_no_probe` | measured | 0.272 | 0.253 | 0.396 | 0.33/0.44 | 0.529 | 0.433/0.733 | 0.759/0.877 | 0.421 | 1.20/2.18 | 40.4 KB |
| `encoder_ast_probe` | measured | 0.504 | **0.542** | 0.583 | 0.36/0.41 | 0.652 | 0.872/0.957 | 0.925/0.979 | 0.208 | 1.31/2.43 | 43.7 KB |
| `zero_shot_llm` | `blocked_no_local_llm_runtime` | — | — | — | — | — | — | — | — | — | — |
| `lora_tuned_llm` | `blocked_no_local_llm_runtime` | — | — | — | — | — | — | — | — | — | — |

| Coverage | 1.000 | 0.898 | 0.802 | 0.701 | 0.599 | 0.503 | 0.401 | 0.251 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selective Accuracy (`gbdt_ast_probe`)** | 0.658 | 0.691 | 0.727 | 0.779 | 0.848 | 0.862 | 0.867 | **0.872** |

> `Qwen2.5-Coder-1.5B-Instruct` zero-shot & LoRA scripts ship in [`scripts/train_qwen_lora.py`](scripts/train_qwen_lora.py) and [`scripts/export_gguf.sh`](scripts/export_gguf.sh) and remain honestly marked `blocked_no_local_llm_runtime` on the `7.88 GB` RAM reference host.

</details>

<details>
<summary><strong>Click to expand Architecture & Repository Layout</strong></summary>

```text
assets/           # Geometric cliff-cut logo (SVG/PNG), hero banner, OG card & live v4.3 UI screenshots
src/              # v4.x empirical oracle, miners, GBDT/encoder/Qwen/Ollama, exporters, profilers & history
  oracle/         # Python >=3.12 sys.monitoring (LINE|JUMP) + tracemalloc + Lawson-Hanson NNLS
  data/           # 4-repo miner, 30 adversarial seeds, AST-hash dedup, repo-level split
  model/          # ModelAdapter + GBDT + AST Encoder + QwenGGUFAdapter + Ollama loopback bridge
  eval/           # Macro-F1, All@1, knee error, blame strict/loop-nest, ECE, risk-coverage, RSS
cliffnet/         # v2.0 AST Self-Attention, CliffLM v1, auto-optimizer, CI/SARIF/Speedscope/HTML scanner
vscode-cliffnet/  # Zero-dependency VS Code extension (CodeLens, hover, diagnostics, Studio link)
api/              # Optional Vercel serverless POST /api/chat endpoint (zero API keys)
docs/             # Live GitHub Pages AI Chat, Studio, history.jsonl, repo_report.html & design docs
config/           # Pinned default.toml (SHA-256 hashes), output_schema.json, grammar.gbnf
results/          # RESULTS.md, baseline.json, history.jsonl & phase1_hand_adjudicated.json
tests/ tests_src/ # Full unit test suites (22+ checks across Python 3.11 & 3.14)
```

</details>

---

## ⭐ Support, Cite & Contribute

If CliffNet AI helped you catch a slow loop before production — **please give it a ⭐ star** so more engineers discover it!

- **Run all tests:** `python -m unittest discover -s tests -q` & `python -m unittest discover -s tests_src -q`
- **Contribute:** See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md)
- **Known limits (plain English):** [docs/LIMITS.md](docs/LIMITS.md) · **Design decisions:** [docs/DECISIONS.md](docs/DECISIONS.md)
- **Cite this repo:** GitHub's **"Cite this repository"** sidebar button reads [`CITATION.cff`](CITATION.cff)

<div align="center">

<a href="https://star-history.com/#tarang18/cliffnet-ai&Date">
  <img src="https://api.star-history.com/svg?repos=tarang18/cliffnet-ai&type=Date" alt="Star History Chart" width="600" />
</a>

<br/><br/>

**Released under the [MIT License](LICENSE) — Copyright © 2026 [tarang18](https://github.com/tarang18)**

</div>
