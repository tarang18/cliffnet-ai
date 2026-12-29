# Contributing to CliffNet AI

Thank you for contributing! Everything in this repo stays **reproducible, CPU-runnable, and honestly benchmarked**.

## Setup
```bash
git clone https://github.com/tarang18/cliffnet-ai.git
cd cliffnet-ai
pip install -r requirements.txt
```
- **Python 3.12+ (3.13/3.14 recommended)** is required for `src/oracle/` (`sys.monitoring` `LINE | JUMP` events).
- **Python 3.11+** runs `cliffnet/` (v2) and the Flask API.

## Before Opening a Pull Request
1. Run all test suites:
   ```bash
   python -m unittest discover -s tests -v
   python3.13 -m unittest discover -s tests_src -v   # or python 3.12+/3.14
   ```
2. If modifying the oracle, dataset, or models, regenerate `results/RESULTS.md` and commit updated SHA-256 hashes in `config/default.toml`:
   ```bash
   python scripts/reproduce.py --seed 42
   ```
3. Never tune hyperparameters on the held-out `test` repo split, never fabricate metrics for unavailable runtimes, and document every design deviation in `docs/DECISIONS.md`.
4. Add new adversarial trap functions to `src/data/adversarial_seeds.py` with clear justification.

## License
By submitting a pull request, you agree that your contributions are licensed under the [MIT License](LICENSE).
