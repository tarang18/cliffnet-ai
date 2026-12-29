# Changelog

## [4.2.0] — 2026-12-29
### Added (Full Competitive Roadmap + Extra Features)
- **Speedscope 0.1.0 Exporter (`src/exporters.py`)**: Export flamegraphs from `src.cli --format speedscope`, `cliffnet.cli --format speedscope`, and one-click `Export Speedscope` in the live Studio.
- **Native C vs Python & Thread/GIL Contention Profilers (`src/profiler_ext.py`)**: Opt-in `--profile-native` (`cProfile`, filtering `_lsprof.Profiler` overhead) and `--profile-threads N` (auto-batched for Windows `thread_time_ns` resolution).
- **Cross-Commit Longitudinal Tracker & PR Bot (`src/history.py`, `.github/workflows/cliffnet-pr-bot.yml`)**: `--save-baseline`, `--append-history`, `--compare-baseline --fail-on-regression`, sticky `<!-- cliffnet-ai-bot -->` PR comments, real baseline/history snapshots committed in `results/` & `docs/history.jsonl`, and live trend chart in Benchmarks tab.
- **Standalone HTML Repo Explorer (`--export-html`) & Batch Auto-Fix Preview (`--fix-all-preview`)**: Live report published at `docs/repo_report.html`.
- **VS Code Extension (`vscode-cliffnet/`)**: Zero-dependency CodeLens, hover knees, culprit warnings & Studio link for Python/JS/TS/Java/C++.
- **Optional Loopback Ollama Bridge (`src/model/ollama_bridge.py` + `AI Chat` toggle)**: Strictly loopback-only (`127.0.0.1`/`localhost`) enhancement with zero remote calls and graceful fallback.
- **Studio Extra Features**: Multi-Function Auto-Scanner (slowest → fastest), Illustrative Serverless Cost Estimator, Shields.io README Badge Generator, new chat chips (cloud cost, Speedscope, badge, list-vs-set cheatsheet), and `?v=5` cache-busting.
- **Bug Fix**: Fixed substring regex bug in `docs/chat.js` where `/10/` falsely routed `"100K"` prompts into ELI5 mode (now word-bounded).

## [4.1.0] — 2026-12-29
### Added (`AI Chat`, Competitive CI Integrations & Optional Hosting)
- **Interactive AI Chat (`docs/chat.js`)**: New default tab powered locally by `CliffNet v2` + `CliffLM v1` + auto-optimizer (`localStorage` history, streaming replies, suggestion chips, ELI5 mode, `N`-user scale forecasts, strict v4 JSON output, `.md` export, Studio code sync, `?v=4` cache-busting).
- **Share-link tab routing**: Opening `#s=` links now auto-switches to the `Analyze & Reason` tab.
- **CI & Testing Integrations**: Added `--format sarif` (SARIF 2.1.0 for GitHub Code Scanning PR annotations) to `cliffnet/cli.py`, `.pre-commit-hooks.yaml`, and `src/pytest_helper.py` (`assert_complexity`).
- **Optional Vercel Hosting**: Added `vercel.json` + CommonJS `api/chat.js` (`POST /api/chat`, indent-aware loop depth tracking, `405`/`400` guards, zero external API keys) alongside existing live GitHub Pages deployment.
- **Docs**: Added competitive landscape comparison matrix and honest roadmap gaps to `README.md`.

## [4.0.0] — 2026-12-29
### Added (`src/` Empirical Oracle & Offline Scaling Predictor)
- **Phase 1 Oracle (`oracle-v2.0.0`)**: Python ≥3.12 `sys.monitoring` (`LINE | JUMP` for PEP 709 comprehensions) + `tracemalloc` snapshot diffs keyed by `(file, lineno, func, code_obj)`, `6` strategies (`sorted`, `reverse_sorted`, `random`, `all_equal`, `duplicated`, `adversarial`), joint arg expansion, per-function batch subprocess sandbox with hard time/memory caps & early abort, pure-NumPy Lawson–Hanson NNLS per-line-first aggregation, worst-case time ensemble, `K=3` stability gate.
- **Hand-Adjudicated Acceptance (`n=10`)**: `100%` time agreement, `90%` space agreement, `100%` self-consistency, `100%` exact 2-run repeatability.
- **Phase 2 Corpus**: `534` mined pure functions across `4` public repos (`algorithms`, `thealgorithms`, `more_itertools`, `boltons`), Python stdlib, and `30` adversarial seeds → `532` AST-deduped → `395` stable / `137` unstable explicitly logged; strict repo-level split (`train=192`, `val=10`, `cal=6`, `test=187`); leak-free early-3-point probe summary + `no_probe_dataset.jsonl`.
- **Phase 3–5**: Unified `ModelAdapter` (`GBDTAdapter`, `EncoderAdapter`, `QwenGGUFAdapter`, baselines), strict Draft 2020-12 JSON schema + GBNF grammar + abstention, one-shot startup host calibration kernel, CLI `src.cli` (`predict`), `scripts/reproduce.py`, QLoRA/GGUF scripts, `config/default.toml` with pinned SHA-256 hashes, `docs/{PLAN,DECISIONS,LIMITS}.md`, and `results/RESULTS.md`.
- **Repo Standards**: Added `pyproject.toml`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, GitHub issue templates, and dual-version CI (`Python 3.11` + `3.13`).

## [2.0.0] — 2026-12-29
### Added (`cliffnet/` + `CliffLM v1` Live Studio)
- `CliffLM v1.0`: `39,933`-param pure-NumPy 4-head causal decoder-only Transformer (`grad check 1.09e-07`, `val_exact_match=100%`) streaming `<think>...</think> <answer>...</answer>` offline in Python and browser JS.
- Temperature scaling (`ECE 0.0011 → 0.0`), Shannon entropy, OOD centroid trust tier, static metrics (`CC`, `Cognitive`, `Halstead`, `MI`), auto-optimizer diff/speedup, CI `--scan` gate, UTF-8 BOM safety, 3-tab multi-language GitHub Pages studio.

## [1.0.0] — 2026-12-29
### Added
- Initial pure-NumPy AST Self-Attention scaling-law AI (`7,907` params, `4.53e-08` gradient check), timeout-cliff solver, Flask API, and zero-backend GitHub Pages demo.
