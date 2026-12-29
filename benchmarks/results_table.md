# CliffNet Benchmark Results

- **Architecture:** Multi-Task AST Self-Attention (`d_model=28`, `7,907` trainable parameters)
- **Gradient Check (finite-diff max rel error):** `4.53e-08`
- **Training Time (CPU only, pure NumPy):** `14.58s`
- **Dataset:** `490` empirically profiled Python programs across `39` algorithmic & anti-pattern families

## In-Distribution Held-Out Test Set

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot Loc (±1 ln) ↑ | 90% Interval Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| CliffNet_Full | 0.0406 | 0.9964 | 0.0359 | 1.0 | 1.0 | 1.0 | 0.9032 |
| Ablation_NoAttention | 0.074 | 0.9837 | 0.0622 | 1.0 | 1.0 | 0.6452 | 0.9194 |
| Baseline_Ridge | 0.3597 | 0.7526 | 0.3159 | — | — | — | — |
| Baseline_LoopDepthHeuristic | 0.1504 | 0.9152 | — | 0.7419 | 0.8099 | — | — |

## Out-of-Distribution (Unseen Program Families!)

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot Loc (±1 ln) ↑ | 90% Interval Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| CliffNet_Full | 0.1052 | 0.9869 | 0.106 | 1.0 | 1.0 | 0.875 | 0.5357 |
| Ablation_NoAttention | 0.1151 | 0.9823 | 0.1479 | 1.0 | 1.0 | 0.7321 | 0.8571 |
| Baseline_Ridge | 0.5072 | 0.7252 | 0.3053 | — | — | — | — |
| Baseline_LoopDepthHeuristic | 0.2725 | 0.8454 | — | 0.625 | 0.5952 | — | — |
