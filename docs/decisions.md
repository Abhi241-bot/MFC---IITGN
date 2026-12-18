# Design & Architecture Decisions

## 2026-12-16 — Phase 0: Repository & Dual-Pipeline Architecture
- **Repository root:** Initialized directly at `d:\IIT GN` so Antigravity discovers `AGENTS.md` and `.agents/` at the workspace root.
- **Python environment:** Local `.venv` on Python 3.12 (`uv` and `conda` not present on host).
- **Module layout:**
  - Core ML/physics-constrained modeling modules under `src/mfc/` (`schema.py`, `harmonize.py`, `splits.py`, `baselines.py`, `physics_model.py`, `train.py`, `explain.py`, `metrics.py`).
  - Literature discovery & extraction pipeline modules under `src/mfc/extraction/` (`paper_discovery.py`, `pdf_downloader.py`, `document_parser.py`, `llm_extractor.py`, `figure_extractor.py`, `data_validator.py`, `database.py`, `review_dashboard.py`, `pipeline.py`).
- **Dependency isolation:** Core tabular ML/validation packages are in default `pyproject.toml` dependencies; heavier document-parsing, LLM, and dashboard packages (`docling`, `streamlit`, `litellm`, etc.) are grouped under `[project.optional-dependencies] extraction`.
- **External PDF storage:** Configured to `../mfc-pdfs` (outside the Git repository) in `configs/default.yaml`; `.gitignore` also blocks `*.pdf` and `data/pdfs/`.
- **Human verification gate:** Only human-approved records exported from the extraction SQLite database (`data/processed/` or verified `data/raw/` exports) may be consumed by modeling pipelines.
- **Honest model framing:** Target model is framed as a physics-constrained tabular neural network (gray-box circuit layer + masked consistency loss), not a PDE-solving PINN.
- **Git remote & branch:** Configured `origin` to `https://github.com/Abhi241-bot/MFC---IITGN.git` on `main`, pushing after every verified phase.

## 2026-12-16 — Phase 1: Paper Discovery & SQLite Provenance Store
- **SQLite 5-table schema (`src/mfc/extraction/database.py`):** Separated `papers`, `experiments`, `measurements`, `extraction_provenance`, and `verification_records` with foreign-key constraints and `CHECK` constraints on screening statuses, verification statuses, extraction methods, and `pmax_basis`.
- **Verified-only export:** `export_verified_observations()` joins only `approved` experiments and `approved` measurements, exporting CSV/Parquet while keeping raw and harmonized columns distinct.
- **Multi-API discovery (`src/mfc/extraction/paper_discovery.py`):** Queries OpenAlex, Crossref, and Semantic Scholar with YAML-configured rate limiting and `tenacity` retries. Unauthenticated Semantic Scholar calls can hit HTTP 429; per-API failures are isolated and logged as warnings so OpenAlex/Crossref results still succeed cleanly.
- **Deduplication & screening guard:** Records deduplicate deterministically by normalized DOI first, then normalized title (never merging two distinct DOIs). Newly discovered papers always enter with `screening_status='identified'` and are never auto-classified as `included`.

## 2026-12-17 — Phase 2: Legal PDF Retrieval
- **External storage enforcement (`src/mfc/extraction/pdf_downloader.py`):** `ensure_outside_git()` enforces that PDFs cannot be written inside the Git repository tree; default storage is `../mfc-pdfs`.
- **Legal-only retrieval priority:** Checks (1) user-supplied institutional links (`data/raw/institutional_links.csv` or explicit dict), (2) OA PDF URLs from metadata providers, and (3) Unpaywall API when `UNPAYWALL_EMAIL` is configured.
- **No paywall bypass:** HTTP 401/403 responses or HTML landing/login pages (checked via `%PDF-` magic header) are recorded as `restricted` without attempting circumvention; missing links are recorded as `no_legal_link`.
- **Database tracking:** `update_paper_pdf_status()` persists `pdf_status`, `pdf_local_path`, and `pdf_source_url` on `papers`.

## 2026-12-17 — Phase 3: Document Parsing & Figure Preparation
- **Dual-backend PDF parser (`src/mfc/extraction/document_parser.py`):** Configured Docling (`docling`) as the preferred structured parser with automatic OCR detection (`detect_needs_ocr()` checking per-page text density) and a PyMuPDF (`pymupdf`) + RapidOCR fallback for speed/resilience and scanned documents.
- **Provenance preservation:** Extracts Abstract, Introduction, Materials & Methods, Experimental Conditions, Results, Tables, Figure captions, and relevant references while preserving `page_number`, `table_id`, `figure_id`, and `source_text`.
- **Figure preparation & separate digitization store (`src/mfc/extraction/figure_extractor.py`, `database.py`):** Identifies polarization, power-density, and V–I figures by caption keywords, saves extracted/rendered images and WebPlotDigitizer prep manifests outside Git (`../mfc-pdfs/figures`), and stores digitized X/Y points separately in the `digitized_figures` SQLite table with axis units, calibration, calculation method, and `verification_status='pending'`.

## 2026-12-17 — Phase 4: Configurable LLM Extraction & Provenance Guards
- **Configurable provider (`src/mfc/extraction/llm_extractor.py`):** Implemented `LiteLLMProvider` (configurable via `configs/default.yaml` `extraction.llm_model`) alongside `CallableLLMProvider` / `LLMProvider` protocol for deterministic testing and custom model wrappers.
- **18 canonical MFC fields:** Splits electrode areas into `anode_area` and `cathode_area` alongside `reactor_configuration`, `substrate`, `substrate_concentration`, `cod`, `anode_material`, `cathode_material`, `reactor_volume`, `temperature`, `ph`, `conductivity`, `external_resistance`, `ocv`, `internal_resistance`, `maximum_power_density`, `coulombic_efficiency`, and `cod_removal`.
- **Integrity guards:** Enforces `null` + `reported=False` for missing/"N/A" fields, drops `harmonized_value` lacking justification, blocks LLM self-approval (`approved` coerced to `pending`/`needs_review`), treats confidence strictly as metadata, and flags missing `source_text`, missing `pmax_basis`, low confidence (<0.7), and non-direct (`calculated`/`figure_digitized`) values for human review.

## 2026-12-17 — Phase 5: Non-Destructive Data Validation & Consistency Checks
- **Non-destructive validator (`src/mfc/extraction/data_validator.py`):** Checks unit consistency, missing critical fields & provenance completeness, within-paper and cross-paper duplicate experiments, physical bounds (areas, volume, resistance, temperature, pH, OCV), COD/CE ranges, `pmax_basis` vs unit alignment, and $V$–$I$–$P$ consistency against both $\text{OCV}^2 / (4 R_{\text{int}})$ and digitized polarization curve intercepts.
- **Preservation guarantee:** Raw values and units are never overwritten or auto-corrected; suspicious records are flagged (`is_flagged=True`, `flag_reason`, `verification_status='needs_review'`) via `apply_validation_flags()` in `database.py`.

## 2026-12-17 — Phase 6: Human Verification Dashboard & Audit Logging
- **Streamlit verification UI (`src/mfc/extraction/review_dashboard.py`):** Provides tabs for (1) discovered papers & PRISMA screening, (2) experiment/measurement comparison against source quotes & page/table IDs with inline editing and approve/reject controls, (3) unresolved issues queue, and (4) chronological `verification_records` audit trail, plus sidebar export of approved-only CSV/Parquet files.
- **Audit-logged edits (`database.py`):** `edit_measurement_value()` and `edit_experiment_metadata()` log JSON before/after snapshots to `verification_records` and reset measurement status to `pending` so edited values still require explicit human approval before export.

## 2026-12-17 — Phase 7: End-to-End Checkpointed Pipeline Orchestration
- **Checkpointing & resume (`src/mfc/extraction/pipeline.py`, `database.py`):** Added `pipeline_checkpoints` SQLite table plus `data/interim/pipeline_checkpoint.json` tracking per-paper stage progress (`discovered` -> `pdf_retrieved` -> `parsed` -> `extracted` -> `validated`). Resuming skips completed papers and retries failed/incomplete papers from their last incomplete stage.
- **Caching & incremental runs:** Parsed PDF outputs are cached as JSON under `data/interim/parsed/` (gitignored) so resumed runs avoid re-parsing; newly discovered papers process incrementally while already-validated and excluded papers are skipped.
- **Human verification gate before export:** `run_pipeline()` validates non-destructively and exports `verified_observations.csv`/`.parquet` containing **only** human-approved observations, reporting pending verification counts for `review_dashboard.py`.

## 2026-12-17 — Core Phase 2: Controlled Vocabularies & Pandera Dataset Schema
- **Controlled vocabularies (`data/vocab/*.csv`):** Defined canonical terms and alias mappings for `reactor_configurations`, `substrates` (with stoichiometric COD conversion factors where valid), `electrode_materials`, `pmax_bases`, `pmax_measurement_methods`, and `verification_statuses`.
- **Pandera schema & warning/error split (`src/mfc/schema.py`):** Enforces hard `SchemaErrors` for CE/COD removal outside `[0, 100]%`, pH outside `[0, 14]`, temperature outside `[0, 100] °C`, non-positive areas/volumes/`internal_resistance`/`pmax`, unknown vocab entries, duplicate `experiment_id`, and unapproved training rows (`require_approved=True`). Emits non-fatal `UserWarning`s for plausible `pmax_raw` and `ocv_v` outliers, computes physics-constraint coverage (`ocv_fraction`, `r_int_fraction`, `both_physics_fraction`), and bridges long-format `verified_observations` exports via `pivot_verified_long_to_wide()`.

## 2026-12-17 — Core Phase 3: Unit Harmonization & Data-Quality Reporting
- **Strict basis separation (`src/mfc/harmonize.py`):** Raw columns (`pmax_raw`, `pmax_unit`, `pmax_basis`, `anode_area_raw`, `internal_resistance_raw`, `cod_raw`, etc.) are preserved untouched. Harmonized outputs live in dedicated columns (`Pmax_mW_m2_anode`, `Pmax_W_m2_anode`, `log10_Pmax_mW_m2_anode`, `Pmax_mW_m2_cathode`, `Pmax_W_m3_volume`).
- **Geometry-gated conversions:** Cross-basis conversions (e.g. `W/m3` $\rightarrow$ `mW/m2 anode`) are computed only when the required reactor volume and electrode area are explicitly reported; otherwise target cells remain `NaN`.
- **Resistance & COD harmonization:** Computes `R_int_ohm` and `R_area_ohm_m2 = R_int_ohm * anode_area_m2` (plus `log_R_area_ohm_m2`). Stoichiometric substrate-to-COD conversion (`COD_mg_L`) runs only for chemically defined substrates with factors in `data/vocab/substrates.csv` and mass concentration units, marked with `cod_converted_flag=True`.

## 2026-12-17 — Core Phase 4: Grouped CV Splits, Metrics & Baselines
- **Anti-leakage CV (`src/mfc/splits.py`):** `grouped_splits()`, `paper_grouped_splits()`, and `lab_grouped_splits()` deterministically permute groups by seed, enforce `assert_no_leak()` on every fold (checking both sample indices and group labels), and save exact fold assignments. `random_comparison_splits()` is isolated strictly for $\Delta E$ measurement.
- **Baselines (`src/mfc/baselines.py`):** Implements all 8 required baselines (`global_median`, `per_substrate_median`, `ridge`, `random_forest`, `xgboost`, `svr`, `mlp`, `physics_only`) using fold-isolated `ColumnTransformer` preprocessing with median imputation + missingness indicators.
- **Metrics & CIs (`src/mfc/metrics.py`):** Reports RMSE, MAE, and $R^2$ in both $\log_{10}$ and original $\text{mW/m}^2$ spaces, per-paper error summaries, cluster-bootstrap CIs resampled over papers (`bootstrap_paper_ci`, `bootstrap_gap_ci`), and physical bound checks.

## 2026-12-17 — Core Phase 5: Physics-Constrained Tabular Neural Networks
- **Honest framing (`src/mfc/physics_model.py`):** Implemented four tabular NN variants: `PlainMLPMFC`, `SoftConstraintMLP`, `GrayBoxMFC`, and `GrayBoxMFC(..., use_residual=True)` (`gray_box_residual`). Framed as a physics-constrained tabular neural network rather than a PDE-solving PINN.
- **Circuit layer & unit exactness:** `circuit_power_from_ocv_and_log_r()` computes $P_{\text{area}} = \text{OCV}^2 / (4 R_{\text{area}})\;[\text{W/m}^2]$ and $\log_{10}(P_{\text{mW/m}^2}) = \log_{10}(250) + 2\log_{10}(\text{OCV}) - \ln R_{\text{area}} / \ln 10$.
- **Strict masking & fold isolation (`src/mfc/train.py`):** `compute_masked_physics_loss()` requires `torch.bool` masks so unreported OCV or $R_{\text{area}}$ rows contribute zero loss/gradient. Scalers/imputers/encoders fit strictly inside each training fold, early stopping uses a paper-grouped inner split, and `tune_physics_hyperparams()` runs grouped inner CV only.

## 2026-12-17 — Core Phase 6: Cross-Study Validation Runner
- **Multi-seed validation (`src/mfc/run_all.py`):** Runs all 8 baselines plus all 4 neural variants (`plain_mlp`, `soft_constraint`, `gray_box`, `gray_box_residual`) across `paper_grouped`, `lab_grouped` (when $\ge n_{\text{splits}}$ complete labs exist), and `random` (comparison-only) splits.
- **Reproducibility & gap CIs:** Persists `splits/*.csv`, `config_used.yaml`, `summary_metrics.json` (with `git_commit`), `results_table.csv`, `per_paper_errors.csv`, and comparison/gap plots. Fixed `bootstrap_gap_ci()` in `metrics.py` to filter non-finite rows (e.g., partial `physics_only` predictions) prior to paper-cluster resampling.

## 2026-12-17 — Core Phase 7: Explanations, Uncertainty Intervals & Physics Ablations
- **Held-out explainability (`src/mfc/explain.py`):** Computes `shap.TreeExplainer` values for `random_forest`/`xgboost` and `permutation_importance` across all models strictly on held-out paper-grouped test folds, with cross-fold stability measured via mean/std/CV and pairwise Spearman rank correlations (`compute_importance_stability`).
- **Uncertainty & coverage:** Evaluates prediction intervals (`mean +/- z * std`) for both `gray_box_ensemble` and `GaussianProcessRegressor` under paper-grouped CV (`evaluate_uncertainty_cv`, `compute_interval_coverage`).
- **Physics ablations:** `run_physics_ablations()` evaluates `plain_mlp`, `soft_constraint`, `gray_box`, and `gray_box_residual` on identical paper-grouped folds with physical bound and latent OCV/$R_{\text{area}}$ consistency metrics.

## 2026-12-17 — Core Phase 8: Honest Methods Draft & Results Templates
- **Manuscript draft (`docs/manuscript_draft.md`):** Documents the end-to-end literature pipeline, harmonization rules, grouped CV protocol, 8 baselines, and 4 physics-constrained neural variants strictly from implemented code/config. Leaves all empirical dataset counts and model metrics as `[PENDING]` placeholders until human-verified literature observations populate `data/processed/` and `results/`.

## 2026-12-18 — Code Audit Fixes (see `docs/code_audit_2026-12-18.md`)
- **Approval gate at every training entry point:** Added `mfc.schema.assert_training_rows_approved()`; `run_all.run_cross_study_validation`, `baselines.evaluate_baselines_cv`, and all `explain.py` CV entry points now refuse data lacking `verification_status` or containing any non-`approved` row (previously a dataset harmonized with `--allow-unapproved` could be trained on).
- **Verified export filter:** `export_verified_observations()` now excludes papers with `screening_status IN ('excluded', 'duplicate')` and papers whose `publication_type` contains `review`. Requiring `screening_status == 'included'` is left as an open human/PRISMA decision.
- **Re-approval after experiment edits:** `edit_experiment_metadata()` now resets the experiment to `pending` (mirroring `edit_measurement_value()`), so e.g. a changed `pmax_basis` cannot stay approved without a fresh human decision.
- **Non-primary papers flagged:** When the LLM reports `is_primary_experimental_study=false`, every extracted experiment is marked `needs_review` with an explicit ambiguity note.
- **Deduplication:** Title-fallback matching (in-memory and SQLite upsert) never merges two distinct DOIs or two different known publication years (DOI first, then title + year, per the screen-papers workflow).
- **Unit handling:** (a) the long→wide pivot only fills fixed-unit columns (`temperature_c`, `conductivity_ms_cm`, `external_resistance_ohm`, `ocv_v`) when the raw/harmonized unit is recognised, applying deterministic factors (kΩ, µS/cm, S/m, K, mV) and otherwise leaving null with a warning; (b) `MΩ` is disambiguated from `mΩ` before case-folding in harmonization and validation; (c) substrate concentrations already in COD units (`mg COD/L`) are taken as COD directly and never multiplied by a stoichiometric factor; (d) validator unit allow-lists are normalized like the tokens they are compared with; (e) decimal-comma strings such as `0,5` are left unparsed for review instead of being read as `5`.
- **Config, not code:** Baseline hyperparameters moved to `modeling.baselines` and the early-stopping inner split count to `modeling.training.early_stopping_n_splits` in `configs/default.yaml` (values unchanged).
- **Reproducibility:** `compute_explanations(output_dir=...)` now saves `config_used.yaml` and the git commit hash in `phase7_summary.json`.

## 2026-12-18 — Resolving audit items H1–H7
- **H1 Harmonization justification kept:** Added `measurements.harmonization_justification`; it is saved on extraction, exported, and cleared together with the harmonized value when the raw value is edited. Existing databases gain new columns via an additive `ALTER TABLE` migration in `initialize_database()` (no existing data changed).
- **H2 Export requires `included`:** `export_verified_observations()` now requires `screening_status == 'included'` (plus the existing approval and non-review filters), matching the PRISMA flow. Papers must be screened in before their approved rows can be used.
- **H3 Lab grouping kept and made usable:** Lab-grouped CV is part of the stated research question (generalization to unseen *labs*), so it is kept rather than removed. Added `papers.lab_group`, entered by a reviewer in the dashboard (`set_paper_lab_group`, audit-logged, never inferred). It flows through the export into the wide table. `run_all` still skips lab-grouped CV with a recorded reason until enough labs are assigned.
- **H4 Re-extraction respects human review:** `save_extracted_experiments()` skips any experiment or measurement with an entry in `verification_records` (approved, rejected, flagged or edited by a person) and reports `skipped_human_reviewed`.
- **H5 Stale harmonized values:** Editing a raw value/unit/number clears `harmonized_value`, `harmonized_unit`, and the justification unless the reviewer supplies new ones in the same edit.
- **H6 Tuning bias removed:** `tune_physics_hyperparams()` now early-stops on a separate paper-grouped split of each inner-training fold (`grouped_early_stopping_split`, shared with `train_ensemble_on_fold`), so the inner validation fold is used only to score candidates.
- **H7 Test output:** Removed `addopts = "-q"` from `pyproject.toml` so `pytest -q` prints its summary line.

## 2026-12-18 — Exponent-style units and values that are not one number
- **Shared unit parser (`src/mfc/units.py`):** `normalize_unit_string()` now backs the validator, harmonization, and the wide pivot. It maps exponent notation (`mW m-2`, `W m−2`, `mg L-1`, `mS cm-1`) to the slash form (`mw/m2`, `mg/l`, `ms/cm`). Before this, 13 of the 19 reported pilot Pmax values used exponent units and would have been left null by harmonization, and 25 validator flags were false "unrecognized unit" flags. COD aliases `mg O2/L` and `mg-COD/L`, and the volume unit `µL`, were added.
- **New `not_single_number` flag:** Reported numeric fields whose raw value is a range (`54.88 to 70.39`), a mean ± SD (`-369±97`), a list, or text (`ca. 400`) are flagged for a reviewer to choose, split, or reject. They used to pass silently because they could not be parsed for range checks. Raw values are unchanged.
- **Effect on the pilot (dry run on a copy, DB not modified):** the re-check gives 50 flags in 28/30 experiments, all real issues, instead of 99 mostly format-related flags. It now also catches Hemdan 2023 (256.4 and 91.5 mW cm-2) and Zhang 2024 (13.1 and 10.2 mW cm-2) as out of range. Those slipped through before because their units were not recognized.
