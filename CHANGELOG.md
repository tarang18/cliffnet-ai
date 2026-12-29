# Changelog

## [4.3.0] — 2026-12-29
### Added (Studio Redesign, Live Animated Canvas, Brand Mark & Node 24 CI)
- **Live Browser Studio Redesign (`docs/index.html`, `docs/site.css`, `docs/app.js` `?v=10`)**: Full offline-first studio matching Linear/Grafana/Vercel aesthetics with interactive `triple_sum` / `dedup` / `drain` / `lower_bound` snippets, real in-browser `CliffNet v2` + `CliffLM v1` forward passes, log-log curve with 90% conformal band & `N*` cliff pill, temperature-scaled Big-O probability bars, tabbed CLI/CI reference, and live `report_v2.json` / `lm_report.json` benchmarks.
- **Live Animated Circuit-Grid Background**: Fixed viewport stacking and added an interactive `#bgCanvas` layer (glowing grid nodes, traveling comet pulses, radar scan band, floating twinkling motes, drifting dual aurora) plus top-edge console beam sweep, staggered `.code-row.enter` / `.ptok` entrances, streaming caret, curve draw-in, red `N*` radar halo, and scroll reveals (respects `prefers-reduced-motion` and pauses when tab is hidden).
- **`OFFLINE / ONLINE` Mode Toggle & Cloud Overlay**: Header toggle dynamically re-tints the entire live canvas, aurora, beams, and accents between mint (`#5df2a8`) and violet (`#a78bfa`), revealing the optional `#cloudPanel` drawer (`Model weight updates`, `Cloud sync of reports`, `Shareable analysis links`).
- **Minimal Geometric Brand Identity**: Replaced the gradient chart icon with a crisp 2-path cliff-cut SVG mark (`logo.svg` matte tile + `logo-mark.svg` bare header/footer mark + 512×512 `logo.png`), and regenerated `assets/banner.png`, `assets/social-preview.png`, `docs/social-preview.png`, and all 6 README tour screenshots.
- **Node 24-Native CI & Pages Pipelines**: Upgraded all GitHub Actions workflows to Node 24-native majors (`checkout@v7`, `setup-python@v7`, `setup-node@v7`, `configure-pages@v6`, `upload-pages-artifact@v5`, `deploy-pages@v5`, `github-script@v9`, `upload-sarif@v4`) with `docs/` relative asset link verification — 4/4 check runs green with `0` annotations.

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
