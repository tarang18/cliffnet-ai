# CliffNet Benchmark Results

- **Architecture:** Multi-Task AST Self-Attention (`d_model=28`, `7,907` trainable parameters)
- **Gradient Check (finite-diff max rel error):** `4.53e-08`
- **Training Time (CPU only, pure NumPy):** `17.43s`
- **Dataset:** `490` empirically profiled Python programs across `39` algorithmic & anti-pattern families

## In-Distribution Held-Out Test Set

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot Loc (±1 ln) ↑ | 90% Interval Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| CliffNet_Full | 0.0416 | 0.9969 | 0.0366 | 1.0 | 1.0 | 1.0 | 0.9194 |
| Ablation_NoAttention | 0.0771 | 0.9826 | 0.06 | 1.0 | 1.0 | 0.6452 | 0.9194 |
| Baseline_Ridge | 0.3519 | 0.7583 | 0.3163 | — | — | — | — |
| Baseline_LoopDepthHeuristic | 0.1602 | 0.908 | — | 0.7419 | 0.8099 | — | — |

## Out-of-Distribution (Unseen Program Families!)

| Model | MAE(α) ↓ | R²(α) ↑ | MAE(β mem) ↓ | Big-O Acc ↑ | Macro-F1 ↑ | Hotspot Loc (±1 ln) ↑ | 90% Interval Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| CliffNet_Full | 0.1229 | 0.9835 | 0.1387 | 1.0 | 1.0 | 0.875 | 0.4107 |
| Ablation_NoAttention | 0.149 | 0.9776 | 0.1484 | 1.0 | 1.0 | 0.7321 | 0.6964 |
| Baseline_Ridge | 0.5058 | 0.7272 | 0.3053 | — | — | — | — |
| Baseline_LoopDepthHeuristic | 0.266 | 0.8506 | — | 0.625 | 0.5952 | — | — |
