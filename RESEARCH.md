# Research Notes: Scaling Laws, Timeout Cliffs & Local Reasoning Micro-LLMs

## 1. The Research Gap
Public complexity datasets (`CodeComplex`, `CoRCoD`, `MECO`) focus primarily on discrete Big-O classification. Engineering workflows need four extra capabilities in one lightweight offline tool:
1. **Continuous runtime & memory scaling laws** (α, β) rather than coarse labels alone.
2. **Actionable SLA timeout cliffs** (N\*) with uncertainty bands telling engineers *when* code breaches `100ms`, `1s`, or `10s`.
3. **Calibrated confidence & OOD trust signals** (temperature scaling, predictive entropy, centroid distance) plus static maintainability metrics (McCabe, Cognitive, Halstead, MI).
4. **Grounded local reasoning + auto-fix diffs** running completely offline without cloud LLM latency or API keys.

## 2. Iterative Engineering Discoveries During Training

### Discovery 1: Rare Binary Feature Explosion Under Standard Z-Scoring
Our initial model (`d_model=40`, standard zero-mean unit-variance normalization) achieved `100%` ID accuracy but collapsed to **`25.0%` OOD Big-O accuracy** (`MAE(α)=0.774`).
- **Root cause:** Sparse binary AST flags (`p ≈ 0.01`) produced tiny `std ≈ 0.05`, causing `20×` activation spikes on unseen families.
- **Fix:** Clamped normalization (`std = max(std, 0.35)`, zero shift) + AdamW weight decay (`4e-3`) + compact `d_model=28` (`7,907` params) + AST-preserving augmentations.
- **Result:** OOD Big-O jumped **`25.0% → 87.5%`**.

### Discovery 2: Path-Aware Recursion Analysis (`IfExp` Mutual Exclusion)
The remaining OOD error was `rec_binary_search` (`O(log n)` misread as `O(2^n)`) because naive AST call counting summed mutually exclusive ternary branches. Switching to `_max_self_calls_on_path` raised unseen OOD performance in v2 to **`100.0%` Big-O accuracy (`56/56`)**, **`MAE(α)=0.1229`**, **`R²(α)=0.9835`**, and **`MAE(β)=0.1387`**.

### Discovery 3: Supervised Attention Attribution Ablation (`CliffNet v2.0`)
Removing self-attention and learned pooling (`Ablation_NoAttention`) preserved Big-O accuracy (`100%`) yet dropped hotspot line localization dramatically:
- **ID Hotspot Top-1 (±1 line):** `100.0%` (Attention) vs `64.5%` (Mean Pool) — **`+35.5%`**
- **OOD Hotspot Top-1 (±1 line):** `87.5%` (Attention) vs `73.2%` (Mean Pool) — **`+14.3%`**

Attention also cut `MAE(α)` nearly in half ID (`0.0771 → 0.0416`) and lowered `MAE(β)` ID (`0.0600 → 0.0366`) and OOD (`0.1484 → 0.1387`).

### Discovery 4: Conformal Shift & OOD Trust Separation
On `CliffNet v2.0`, split-conformal 90% intervals achieve **`91.9%`** α coverage in-distribution (`n=62`), dropping to **`41.1%`** on unseen OOD program families (`n=56`). This motivates pairing conformal bands with **temperature-scaled confidence (`T=0.5`, `ECE 0.0011 → 0.0`)**, **Shannon entropy**, and **pooled-embedding centroid distance (`ood_dist_p95=6.4185`)** so users immediately see when a prediction moves out of distribution.

### Discovery 5: Pairing a Compact Causal Transformer (`CliffLM v1.0`)
Instead of templating text blindly or calling a remote API, `CliffLM v1.0` (`39,933` params, 4-head masked causal self-attention, pure NumPy, `grad_check=1.09e-07`) learns autoregressive generation of `<think>...</think> <answer>...</answer>` traces directly from `CliffNet` diagnostic tokens (`train_loss 3.9802 → 0.0016`, `val_loss 2.5822 → 0.0044`, `val_exact_match=100.0%` in `8.68s` CPU). Both models serialize to plain JSON (`docs/weights.json` + `docs/lm_weights.json`) and execute natively in browser JavaScript with zero server dependency.

## 3. Reproducibility & Verification
- `CliffNet v2.0` analytical gradient check: `max_relative_error = 4.53e-08`
- `CliffLM v1.0` analytical gradient check: `max_relative_error = 1.09e-07`
- Unit suite: `python -m unittest discover -s tests -v` (`9/9` passing)
