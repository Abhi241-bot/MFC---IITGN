# CLAUDE.md — MFC-PINN Project

> This file combines everything from `AGENTS.md`, `.agents/rules/*.md`, and `.agents/skills/*/SKILL.md`.
> Those files are the source of truth. When one of them changes, update this file to match.

## Project goal
Predict microbial fuel cell (MFC) maximum power density from design and operating conditions using a physics-constrained tabular neural network, and measure generalization to unseen papers and labs. The model is backed by an audited literature discovery and extraction pipeline.

## Stack
Python 3.12, pandas, scikit-learn, xgboost, PyTorch, shap, pandera, pydantic, pyyaml, pytest, ruff.

## Commands
- Tests: `pytest -q`
- Lint: `ruff check .`
- Validate schema: `python -m mfc.schema data/interim/dataset_v1.parquet`

## Non-negotiable research & data-integrity rules
1. **Never generate synthetic experimental observations or invent/estimate missing values.** Missing = `null`/blank + `reported=False`.
2. **Never use review papers as primary experimental observations.**
3. **Every data row and measurement must carry full source provenance:** `paper_id`, `DOI`, `page_number` / `source_location` (table/figure/text), `source_text`, `extractor`, and `verification_status`.
4. **Preserve raw values and units untouched.** Harmonized values go in separate columns; never overwrite raw extracted data.
5. **Do not mix power-density normalization bases.** Keep anode-area (`mW/m² anode`), cathode-area (`mW/m² cathode`), and reactor-volume (`W/m³`) strictly separate.
6. **Flag uncertain, ambiguous, or physically suspicious extractions for human review** instead of auto-correcting or auto-approving. Treat LLM confidence scores as metadata, not proof of correctness. Only human-verified records may enter model training.
7. **Respect API terms, publisher copyright, and PDF access restrictions.** Never bypass paywalls; store PDFs outside Git.
8. **No train/test leakage:** all primary validation splits are grouped by `paper_id` (and `lab_group` where stated). Random splits are used only to measure the generalization gap $\Delta E$, and must be labelled as such.
9. **Tune hyperparameters only on grouped inner CV.** Never touch the test fold for tuning, scaling, or encoder fitting.
10. **Reproducibility:** set seeds; save configs, git commit hash, metrics, and split assignments with every run; log design decisions in `docs/decisions.md`.
11. **Phase Git workflow:** after every completed phase passes `pytest -q` and `ruff check .`, commit changes and push to `origin main` (`https://github.com/Abhi241-bot/MFC---IITGN`).

## Rules

### Data integrity (always applies) — `.agents/rules/data-integrity.md`
- Never invent, estimate, or fill in missing literature values. Leave missing fields blank/`null` with `reported=False`.
- Never generate synthetic experimental observations or use review papers as primary experimental data.
- For every extracted value, retain raw value, raw unit, `paper_id`, `DOI`, page number, table/figure identifier, exact supporting source text/quote, extraction method (reported, calculated, or figure-digitized), confidence, and verification status.
- Flag any unit ambiguity, especially power density normalization (anode area vs. cathode area vs. reactor volume). Never mix bases or overwrite raw columns.
- Never merge rows from different papers unless verified as duplicates of one experiment.
- Flag suspicious or out-of-range values for human verification. Never auto-correct or auto-approve extracted records.
- Respect API terms, publisher copyright, and access restrictions. Never bypass paywalls, and keep PDFs outside Git.

### ML validation (always applies) — `.agents/rules/ml-validation.md`
- Only human-verified experimental records may enter model training datasets.
- No train/test split may share a `paper_id` (or `lab_group` in lab-grouped CV). Include an assertion in every grouped split function and a pytest that fails if this is violated.
- Fit scalers, imputers, and encoders strictly inside each training fold. Tune hyperparameters only via grouped inner CV.
- Report mean and spread across folds, per-paper error distributions, and bootstrap confidence intervals over papers.
- Always include the required baselines: global median, per-substrate median, ridge regression, and the physics-only baseline ($P_{\max} = \text{OCV}^2 / (4 \cdot R_{\text{int}})$).
- Describe the model honestly as a physics-constrained tabular neural network (not a PDE-solving PINN). Mask missing physics terms so they contribute zero to the constraint loss.

### Code style (applies to `**/*.py`) — `.agents/rules/code-style.md`
- Use Python type hints on function signatures, and docstrings on public modules, classes, and functions.
- Prefer small, single-purpose pure functions with explicit error handling.
- Put configuration, thresholds, paths, and model hyperparameters in YAML (`configs/`). Don't hardcode magic numbers in Python.
- Keep code formatted and lint-clean with `ruff`.

## Skills / workflows

### screen-papers
Use when merging, deduplicating, and formatting academic search exports or discovered metadata into the PRISMA screening log. Never auto-include papers by title.
1. Read `docs/protocol.md` and inspect candidate metadata in `data/raw/search/` or the discovery SQLite table.
2. Deduplicate records deterministically: by normalized DOI first, then by normalized title + year.
3. Write or update `docs/prisma_log.csv` with columns: `record_id, doi, title, year, source, status, exclusion_reason`.
4. Do NOT classify any paper as `included` based only on its title or automated rules. Leave screening decisions for human review (with a dual-screener Cohen's kappa check).
5. Done when PRISMA counts reconcile (`identified - duplicates = screened`) and all duplicates/exclusions use the protocol vocabulary.

### extract-paper
Use when given a PDF, parsed document, or DOI to extract MFC experiment rows into the project schema, with full provenance and no invented values.
1. Read `docs/protocol.md` (schema section) and the controlled vocabularies in `data/vocab/`.
2. Create one separate record for each reactor configuration or experimental condition in the paper.
3. For every field, record raw value, raw unit, `paper_id`, `DOI`, page number, table/figure identifier, and exact supporting source text.
4. Leave unreported fields `null`/blank (`reported=False`). Never estimate or fill in missing values.
5. Distinguish explicitly reported values, values calculated from reported measurements, and figure-digitized values (`figure_digitized_flag=True`).
6. Output raw extraction artifacts to `data/raw/` (or the provenance database) plus an ambiguity list for human verification. Do NOT write directly to `data/interim/` or `data/processed/`, and do NOT auto-approve records.
7. Done when every extracted value has complete source provenance and all unit/basis ambiguities are flagged for review.

### harmonize-data
Use to harmonize verified raw MFC observations into consistent units in separate columns, preserving raw columns and keeping power-density bases separate.
1. Read only human-verified records (from `data/raw/` or an approved SQLite export) and the `data/vocab/` mappings.
2. Never overwrite raw columns. Write harmonized values to dedicated columns and record the conversion justification.
3. Convert power density separately into `Pmax_mW_m2_anode`, `Pmax_mW_m2_cathode`, and `Pmax_W_m3_volume`, only where geometry permits. Leave unconvertible bases `null`.
4. Convert substrate concentration to `COD_mg_L` only where stoichiometrically defensible, and flag converted rows.
5. Validate with `mfc.schema` and write `data/interim/dataset_v1.parquet` plus a data-quality report (rows, papers, labs, missingness, rows per paper/lab).
6. Done when all conversion unit tests pass against hand-calculated examples and the schema check succeeds.

### grouped-validation
Use to build and verify paper-grouped, lab-grouped, and comparison random CV splits with strict anti-leakage assertions.
1. Load the verified dataset from `data/processed/` (or `data/interim/`).
2. Generate splits via `mfc.splits`: `GroupKFold` by `paper_id`, `StratifiedGroupKFold` where applicable, `GroupKFold` by `lab_group`, and `KFold` labelled strictly as measuring the generalization gap $\Delta E$.
3. Assert zero overlap of `paper_id` (and `lab_group` for lab splits) between train and test in every fold.
4. Save exact split assignments, seed, and config with the run artifacts in `results/`.
5. Done when all leakage tests pass and every fold can be reproduced independently from saved indices.

### train-physics-model
Use to train and evaluate baseline, soft-constraint, and gray-box physics-constrained MFC models under grouped cross-validation.
1. Read the experiment configuration from `configs/` (seed, CV scheme, loss weights, OCV bounds).
2. Fit preprocessing (scaling, encoding) inside each training fold only. Tune hyperparameters strictly on grouped inner CV.
3. Train the required baselines (global median, per-substrate median, ridge, RF, XGBoost, SVR, MLP, physics-only) alongside the gray-box and soft-constraint models with masked physics losses.
4. Compute Task A (design-stage, no measured OCV/$R_{\text{int}}$) as the headline result and Task B (diagnostic) as a sanity check. Evaluate RMSE, MAE, $R^2$, $\Delta E$ with paper-bootstrap CIs, physical consistency, and ensemble uncertainty coverage.
5. Save config YAML, git commit hash, seed, split assignments, metrics JSON, and plots to `results/`.
6. Done when `pytest -q` passes (including physics-layer and mask tests) and every reported number traces directly to saved files in `results/`.
