---
trigger: always_on
---
- Only human-verified experimental records may enter model training datasets.
- No train/test split may share a `paper_id` (or `lab_group` in lab-grouped CV). Include an assertion in every grouped split function and a pytest that fails if violated.
- Fit scalers, imputers, and encoders strictly inside each training fold; tune hyperparameters only via grouped inner CV.
- Report mean and spread across folds, per-paper error distributions, and bootstrap confidence intervals over papers.
- Always include required baselines: global median, per-substrate median, ridge regression, and the physics-only baseline ($P_{\max} = \text{OCV}^2 / (4 \cdot R_{\text{int}})$).
- Frame the model honestly as a physics-constrained tabular neural network (not a PDE-solving PINN), and mask missing physics terms so they contribute zero to constraint loss.
