---
name: harmonize-data
description: Harmonize verified raw MFC observations into consistent units in separate columns while preserving raw columns and separating power-density bases.
---
1. Read only human-verified records (from `data/raw/` or approved SQLite export) and `data/vocab/` mappings.
2. Never overwrite raw columns; write harmonized values to dedicated columns and record conversion justification.
3. Convert power density separately into `Pmax_mW_m2_anode`, `Pmax_mW_m2_cathode`, and `Pmax_W_m3_volume` only where geometry permits; leave unconvertible bases `null`.
4. Convert substrate concentration to `COD_mg_L` only where stoichiometrically defensible and flag converted rows.
5. Validate with `mfc.schema` and write `data/interim/dataset_v1.parquet` plus a data-quality report (rows, papers, labs, missingness, rows per paper/lab).
6. Done when all conversion unit tests pass against hand-calculated examples and the schema check succeeds.
