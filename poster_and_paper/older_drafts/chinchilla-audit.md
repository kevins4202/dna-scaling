# Chinchilla Scaling-Law Fit & Robustness Analysis (`gtdb-official-mup-grid-v1`)

## Key Verdict
- **In-box interpolation accuracy is high**, with preregistered 20-fit / 5-holdout RMSE = `1.065` milli-nats ($R^2 = 0.9925$) and 25-fold LOOCV RMSE = `1.584` milli-nats.
- **However, the 5-parameter Chinchilla coefficients $(E, A, B, \alpha, \beta)$ are NOT identifiable or robust on this 5M–26M × 50M–1B grid.** Do **not** report the fitted exponents or implied compute-optimal ratios as a universal DNA scaling law.
- **Root cause #1 (Concavity / acceleration at 1B $\Rightarrow E \to 0, \beta \to 0^+$):** For every width $\ge 10$M (`w320`–`w512`), the loss-drop rate $-\Delta L / \Delta \ln D$ *increases* from 250M→500M→1B (`w512`: `9.59` → `11.44` → `17.27` milli-nats/e-fold), whereas a positive power law $E + B D^{-\beta}$ must decelerate (be convex in $\ln D$). Consequently, the unconstrained fit drives $E$ all the way to its lower bound (`1e-4`) and $\beta \to 0.0086$ (the log-linear limit), with profile RMSE varying by `< 0.05` milli-nats across $E \in [10^{-4}, 0.8434]$.
- **Root cause #2 (Strong $N \times D$ non-additivity):** The `w512`–`w224` loss gap grows **14.5×** across data budgets (`-0.63` m-nats at 50M → `-2.70` at 100M → `-2.11` at 250M → `-3.56` at 500M → `-9.11` at 1B). Additive Chinchilla forces a constant $N$-gap across $D$, causing $\alpha$ to swing from `0.57` (OLS) to `1.32–2.06` (Huber $\delta=10^{-3}$) depending on how strongly the `1B` residuals are downweighted.

## Preregistered 20-Cell Fit vs. 5 Held-Out Cells
- Unconstrained 20-cell fit: `E=0.00942`, `alpha=2.045`, `beta=0.00863`, `hit_bounds=[]`
- Train20 RMSE: `1.488` m-nats | Holdout5 RMSE: `1.065` m-nats | Max abs holdout error: `1.582` m-nats

| Held-out cell | Observed NLL | Predicted NLL | Error (pred - obs, m-nats) |
|---|---:|---:|---:|
| `w224-d50m` | 1.263232 | 1.264505 | +1.273 |
| `w320-d250m` | 1.245980 | 1.244810 | -1.171 |
| `w384-d1000m` | 1.228140 | 1.229722 | +1.582 |
| `w448-d100m` | 1.253644 | 1.254037 | +0.392 |
| `w512-d500m` | 1.236630 | 1.236784 | +0.153 |

## Robustness Highlights
- **Unconstrained 25-cell refit:** `E=0.00116`, `alpha=1.315`, `beta=0.00859`, `RMSE=1.373` m-nats, `hit_bounds=[]`
- **Anchored at Evo2-7B val NLL (`E=0.8434`):** `alpha=1.427`, `beta=0.0265`, `RMSE=1.433` m-nats (20/5 holdout RMSE = `1.157` m-nats; Jacobian cond = `21766.5`)
- **Drop 1B budget (`50M–500M` only):** in-sample RMSE drops to `0.537` m-nats, while extrapolating to `1B` jumps to `3.647` m-nats error.
- **Unconstrained genome bootstrap (200 draws):** bound hit in `0.0%` of draws; `alpha` 95% CI = `[1.142, 2.175]`.
- **Anchored (`E=0.8434`) genome bootstrap (200 draws):** `alpha` 95% CI = `[1.272, 1.584]`, `beta` 95% CI = `[0.0259, 0.0272]`.

## Figures
- `chinchilla-surface-and-residuals.png`
- `chinchilla-robustness-diagnostics.png`

## Disclosures
- Reuses two LR-selected 100M endpoints (`w224-d100m`, `w512-d100m`).
- Shared per-width initialization and nested training prefixes; single training seed (`6200`).
- All 25 cells passed strict reload and `<1e-6` validation replay verification.
