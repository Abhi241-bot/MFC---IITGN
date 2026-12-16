---
name: grouped-validation
description: Build and verify paper-grouped, lab-grouped, and comparison random CV splits with strict anti-leakage assertions.
---
1. Load the verified dataset from `data/processed/` (or `data/interim/`).
2. Generate splits via `mfc.splits`: `GroupKFold` by `paper_id`, `StratifiedGroupKFold` where applicable, `GroupKFold` by `lab_group`, and `KFold` strictly labeled for measuring the generalization gap $\Delta E$.
3. Assert zero overlap of `paper_id` (and `lab_group` for lab splits) between train and test in every fold.
4. Save exact split assignments, seed, and config with the run artifacts in `results/`.
5. Done when all leakage tests pass and every fold can be independently reproduced from saved indices.
