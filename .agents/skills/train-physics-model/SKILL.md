---
name: train-physics-model
description: Train and evaluate baseline, soft-constraint, and gray-box physics-constrained MFC models under grouped cross-validation.
---
1. Read experiment configuration from `configs/` (seed, CV scheme, loss weights, OCV bounds).
2. Fit preprocessing (scaling, encoding) inside each training fold only; tune hyperparameters strictly on grouped inner CV.
3. Train required baselines (global median, per-substrate median, ridge, RF, XGBoost, SVR, MLP, physics-only) alongside the gray-box and soft-constraint models with masked physics losses.
4. Compute Task A (design-stage, no measured OCV/$R_{\text{int}}$) as headline and Task B (diagnostic) as sanity check; evaluate RMSE, MAE, $R^2$, $\Delta E$ with paper-bootstrap CIs, physical consistency, and ensemble uncertainty coverage.
5. Save config YAML, git commit hash, seed, split assignments, metrics JSON, and plots to `results/`.
6. Done when `pytest -q` passes (including physics layer and mask tests) and all reported numbers trace directly to saved files in `results/`.
