# Cross-Study Generalizable Physics-Constrained Tabular Neural Networks for Microbial Fuel Cell Power Density Prediction

> **Framing Statement:** The predictive models described in this manuscript are **physics-constrained tabular neural networks** (incorporating a gray-box equivalent-circuit layer and masked intermediate-variable supervision), **not** PDE-solving Physics-Informed Neural Networks (PINNs).

> **Execution Status:** `[PENDING: No human-verified experimental observations are in data/processed/ yet; per project integrity rules, zero performance metrics or dataset counts are fabricated]`

---

## Abstract

### Background
Data-driven prediction of microbial fuel cell (MFC) maximum power density ($P_{\max}$) from reactor design and operating conditions frequently relies on random row-level train/test splits, which leak shared experimental setups, reactor geometries, and laboratory protocols across folds and overstate real-world generalization to unseen studies. Furthermore, standard black-box regressors neither enforce physical circuit constraints nor handle the heterogeneous normalization bases (anode area, cathode area, reactor volume) and high missingness characteristic of MFC literature.

### Methods
We establish an audited, non-destructive literature discovery and extraction pipeline combining multi-API metadata search (`OpenAlex`, `Crossref`, `Semantic Scholar`), deterministic DOI/title deduplication, manual PRISMA screening, legal-only external PDF retrieval, layout-aware parsing (`Docling` with `PyMuPDF` + `RapidOCR` fallback), WebPlotDigitizer curve preparation, configurable LLM structured extraction (`LiteLLMProvider`), non-destructive rule validation, and a mandatory Streamlit human-verification gate before any observation enters modeling. Harmonized observations preserve raw values untouched, separate power-density normalization bases, and define the primary target as $\log_{10}(P_{\max,\text{anode}}\;[\text{mW/m}^2])$. Under strict paper-grouped and lab-grouped cross-validation (Task A: design-stage predictors excluding measured OCV and internal resistance; Task B: diagnostic sanity check), we benchmark eight baselines alongside four neural variants: an unconstrained MLP (`plain_mlp`), a soft-constraint MLP (`soft_constraint`), a gray-box circuit network predicting latent open-circuit voltage ($\text{OCV}$) and area-specific internal resistance ($R_{\text{area}}$) into $P_{\text{area}} = \text{OCV}^2 / (4 R_{\text{area}})$ (`gray_box`), and a residual-augmented variant (`gray_box_residual`) with strictly boolean-masked physics losses.

### Results
`[PENDING: Empirical corpus counts (papers, labs, experiments), physics-constraint coverage (fraction of approved rows reporting OCV and internal resistance), cross-study RMSE/MAE/R^2 across Task A and Task B, random-vs-grouped generalization gaps (Delta E with paper-cluster bootstrap 95% CIs), ablation deltas, prediction-interval coverage, and held-out SHAP/permutation rankings will be populated from results/summary_metrics.json and results/results_table.csv once human-verified observations are exported to data/processed/verified_observations.csv.]`

### Conclusions
`[PENDING: Conclusions regarding cross-study generalization gap, gray-box vs. soft-constraint vs. tree/linear baselines, physical bound compliance, and utility for pre-construction MFC design will be finalized strictly from verified empirical outputs.]`

---

## 1. Introduction & Task Definition

### 1.1 Honest Model Framing
Microbial fuel cell performance datasets extracted from peer-reviewed literature are tabular, heterogeneous, and sparse in mechanistic electrochemical descriptors. Rather than solving partial differential equations over continuous spatio-temporal domains (as in classical PDE-solving PINNs), this study develops **physics-constrained tabular neural networks** (`src/mfc/physics_model.py`). Physical structure is introduced through (i) an explicit equivalent-circuit output layer mapping predicted open-circuit voltage ($\text{OCV}$) and area-specific internal resistance ($R_{\text{area}}$) to maximum areal power density under matched-load linear polarization, and (ii) masked auxiliary supervision on $\text{OCV}$ and $\ln R_{\text{area}}$ wherever those quantities are experimentally reported.

### 1.2 Separation of Prediction Tasks
Conflating design-stage inputs with post-fabrication electrochemical measurements obscures model utility. We therefore separate evaluation into two strictly defined tasks configured in `configs/default.yaml`:

| Task | Feature Set | Purpose |
|---|---|---|
| **Task A (Design-stage, headline)** | Numeric: `anode_area_m2`, `cathode_area_m2`, `reactor_volume_m3`, `temperature_c`, `ph`, `conductivity_ms_cm`, `external_resistance_ohm`, `COD_mg_L`. Categorical: `reactor_configuration`, `substrate`, `anode_material`, `cathode_material`, `pmax_measurement_method`. **Excludes `ocv_v` and `log_R_area_ohm_m2`.** | Predict $P_{\max}$ before reactor construction and testing; headline cross-study benchmark. |
| **Task B (Diagnostic, sanity check)** | Task A features **plus** measured `ocv_v` and `log_R_area_ohm_m2`. | Verify consistency of the physics-constrained layer against direct circuit calculation. |

---

## 2. Methods

### 2.1 Literature Discovery, Deduplication & PRISMA Screening
Candidate literature metadata are retrieved programmatically via `src/mfc/extraction/paper_discovery.py` across three academic APIs (`OpenAlex`, `Crossref`, and `Semantic Scholar`) using six domain queries configured in `configs/default.yaml` under thread-safe rate limiting (`rate_limit_rps: 1.5`) and exponential backoff retries (`max_retries: 3`, timeout `30 s`). Per-API failures are isolated and logged as warnings so partial outages do not halt remaining providers.

Retrieved records are deduplicated deterministically by normalized DOI first (`normalize_doi`), followed by normalized title (`normalize_title`), explicitly prohibiting merges between records carrying two distinct DOIs. Deduplicated records are stored in the `papers` table of `data/interim/mfc_literature.sqlite` (`src/mfc/extraction/database.py`) and synchronized to `docs/prisma_log.csv`. In accordance with project integrity rules, newly discovered papers always enter with `screening_status = 'identified'` and are **never** auto-classified as `included` from titles alone. Manual screening uses the controlled status vocabulary (`identified`, `duplicate`, `screened`, `excluded`, `included`) and exclusion vocabulary (`review_paper`, `non_mfc`, `no_primary_experiment`, `no_quantitative_performance`, `full_text_unavailable`, `duplicate`) defined in `docs/protocol.md`. Review articles and simulation-only studies are excluded from primary experimental extraction.

### 2.2 Legal PDF Retrieval, Document Parsing & Figure Preparation

#### Legal PDF Retrieval (`src/mfc/extraction/pdf_downloader.py`)
All retrieved full-text PDFs are stored strictly outside the Git repository (`paths.pdf_dir: ../mfc-pdfs`), enforced programmatically at runtime by `ensure_outside_git()`. Retrieval follows a strict legal-access priority order:
1. User-supplied institutional links (`data/raw/institutional_links.csv`, keyed by `paper_id` or normalized DOI).
2. Open-access PDF URLs (`oa_pdf_url`) provided by discovery metadata APIs.
3. Unpaywall API queries (`https://api.unpaywall.org/v2`) when an email is configured via `UNPAYWALL_EMAIL`.

Paywall circumvention is strictly prohibited: HTTP `401`/`403` responses or HTML landing/login pages (detected via `%PDF-` magic-byte inspection via `is_valid_pdf_bytes()`) are recorded as `pdf_status = 'restricted'`, and papers without legal links are recorded as `'no_legal_link'`.

#### Document Parsing (`src/mfc/extraction/document_parser.py`)
PDF parsing defaults to `Docling` (`preferred_backend: "docling"`, `do_table_structure: True`) with automatic per-page text-density inspection (`detect_needs_ocr()`, threshold `min_chars_per_page_for_text: 50`) and a resilient `PyMuPDF` (`pymupdf`) + `RapidOCR` fallback (`ocr_dpi: 200`) for scanned documents or unsupported PDFs. Extracted content is partitioned into canonical sections (`abstract`, `introduction`, `materials_and_methods`, `experimental_conditions`, `results`, `references`, `other`), structured Markdown/cell tables, figure captions, and keyword-filtered references while preserving `page_number`, `table_id`, `figure_id`, and exact `source_text`. Parsed JSON representations are cached under `data/interim/parsed/` (gitignored).

#### Electrochemical Figure Preparation (`src/mfc/extraction/figure_extractor.py`)
Figure captions are screened against configurable keyword lists (`polarization_keywords`, `power_density_keywords`, `voltage_current_keywords`) to locate polarization, power-density, and $V$–$I$ plots. Relevant embedded images and full-page PNG renders (`render_dpi: 200`) are written outside Git (`../mfc-pdfs/figures`) alongside WebPlotDigitizer preparation manifests (`*_wpd_prep.json`). Digitized $(x, y)$ curves exported from WebPlotDigitizer are imported via `import_webplotdigitizer_csv()` into a separate `digitized_figures` SQLite table recording axis units, pixel calibration metadata, calculation method, and `verification_status = 'pending'`.

### 2.3 LLM Structured Extraction, Non-Destructive Validation & Human Verification Gate

#### Configurable LLM Extraction (`src/mfc/extraction/llm_extractor.py`)
Structured extraction uses a configurable `LLMProvider` interface (`LiteLLMProvider` backed by `configs/default.yaml` `extraction.llm_model`, `temperature: 0.0`, `max_tokens: 4096`, `max_retries: 3`, or `CallableLLMProvider`) to extract one `ExtractedExperiment` record per distinct reactor or operating condition across 18 canonical MFC parameters (`MFC_EXTRACTION_FIELDS`): `reactor_configuration`, `substrate`, `substrate_concentration`, `cod`, `anode_material`, `cathode_material`, `anode_area`, `cathode_area`, `reactor_volume`, `temperature`, `ph`, `conductivity`, `external_resistance`, `ocv`, `internal_resistance`, `maximum_power_density`, `coulombic_efficiency`, and `cod_removal`.

Hard integrity guards in `enforce_extraction_integrity()` enforce:
- Missing or placeholder strings (`"N/A"`, `"not reported"`, `"unknown"`, etc.) are coerced to `raw_value = null`, `raw_unit = null`, `harmonized_value = null`, and `reported = False`.
- Any `harmonized_value` lacking an explicit `harmonization_justification` is dropped.
- LLM self-approval is blocked (`_block_auto_approval` restricts LLM-emitted statuses to `'pending'` or `'needs_review'`).
- `extraction_confidence` is stored strictly as metadata; records with confidence `< 0.7` (`low_confidence_threshold`), missing `source_text`, missing `pmax_basis`, or `extraction_method` in `{'calculated', 'figure_digitized'}` are automatically flagged (`is_flagged = True`, `verification_status = 'needs_review'`).

#### Non-Destructive Validation (`src/mfc/extraction/data_validator.py`)
All extracted records pass through non-destructive validation (`validate_extracted_records()`), which never overwrites or auto-corrects raw values/units and instead attaches structured flags via `apply_validation_flags()` for:
- Missing critical fields (`maximum_power_density`, `substrate`, `reactor_configuration`), missing `paper_id`, or incomplete provenance (`source_text`, `page_number`/`table_or_figure_id`).
- Unit/basis mismatches (e.g., volumetric units assigned to `anode_area` or `cathode_area`, or area units assigned to `reactor_volume`).
- Physical and bounds checks configured in `configs/default.yaml`: strictly positive `anode_area`, `cathode_area`, `reactor_volume`, `internal_resistance`, and `maximum_power_density`; non-negative `external_resistance`, `conductivity`, `substrate_concentration`, and `cod`; temperature $\in [0.0, 100.0]\;^\circ\text{C}$; $\text{pH} \in [0.0, 14.0]$; Coulombic efficiency and COD removal $\in [0.0, 100.0]\%$; $\text{COD} \in [0.0, 200000.0]\;\text{mg/L}$; plausible $\text{OCV} \in [0.05, 1.5]\;\text{V}$; areal $P_{\max} \in [0.0, 50000.0]\;\text{mW/m}^2$; and volumetric $P_{\max} \in [0.0, 5000.0]\;\text{W/m}^3$.
- $V$–$I$–$P$ circuit consistency (`_check_vip_consistency()`): when OCV, internal resistance, and $P_{\max}$ are co-reported with compatible geometry, reported $P_{\max}$ is compared against $\text{OCV}^2 / (4 R_{\text{int}})$, flagging ratios $> 1 + 0.25$ (`vip_upper_tolerance`) or $< 0.05$ (`vip_lower_factor`), as well as mismatches against digitized polarization zero-current OCV intercepts (`_check_digitized_curve_consistency()`).
- Within-paper and cross-paper candidate duplicate detection (`_check_duplicates()`).

#### Checkpointed Orchestration & Human Verification Gate (`src/mfc/extraction/pipeline.py`, `review_dashboard.py`)
End-to-end execution is orchestrated by `run_pipeline()` with SQLite per-paper stage checkpoints (`discovered` $\rightarrow$ `pdf_retrieved` $\rightarrow$ `parsed` $\rightarrow$ `extracted` $\rightarrow$ `validated` in `pipeline_checkpoints` and `data/interim/pipeline_checkpoint.json`). Human review takes place in the four-tab Streamlit dashboard (`src/mfc/extraction/review_dashboard.py`), where reviewers inspect raw values side-by-side with exact `source_text`, `page_number`, and `table_or_figure_id`, log any edits to `verification_records` (which resets edited measurements to `'pending'`), and explicitly approve or reject experiments and measurements. `export_verified_observations()` enforces the human-only gate (`experiment_verification_status == 'approved'` AND `measurement_verification_status == 'approved'`) when writing `data/processed/verified_observations.csv` and `.parquet`.

### 2.4 Pandera Schema, Controlled Vocabularies & Unit Harmonization

#### Schema & Controlled Vocabularies (`src/mfc/schema.py`, `data/vocab/`)
Wide experiment-level records (pivoted from long verified exports via `pivot_verified_long_to_wide()`) are validated with `Pandera` (`build_experiment_schema()`) against six controlled vocabularies in `data/vocab/`:
- `reactor_configurations.csv` (`single_chamber`, `dual_chamber`, `tubular`, `stacked`, `benthic_sediment`, `microfluidic`, `other`),
- `substrates.csv` (13 canonical substrates including defined carbon sources with stoichiometric COD conversion factors and complex wastewaters),
- `electrode_materials.csv` (13 canonical anode/cathode materials),
- `pmax_bases.csv` (`anode_area`, `cathode_area`, `reactor_volume`),
- `pmax_measurement_methods.csv` (`polarization_curve`, `fixed_load_steady_state`, `linear_sweep_voltammetry`, `other`),
- `verification_statuses.csv` (`approved`, `pending`, `needs_review`, `rejected`).

Schema validation enforces hard `SchemaErrors` on invalid vocabulary entries, duplicate `experiment_id`, non-approved rows when `require_approved=True`, out-of-range percentages/pH/temperature, and non-positive areas, volumes, resistances, or $P_{\max}$, while emitting non-fatal `UserWarning`s for plausible-range outliers in `pmax_raw` and `ocv_v` (`collect_plausible_warnings()`). Constraint availability is quantified via `compute_physics_coverage()` (`ocv_fraction`, `r_int_fraction`, `both_physics_fraction`, `pmax_fraction`).

#### Unit Harmonization (`src/mfc/harmonize.py`)
`harmonize_dataset()` preserves all raw columns untouched and writes harmonized values exclusively into dedicated columns:
- **Geometry:** `anode_area_m2`, `cathode_area_m2`, and `reactor_volume_m3`.
- **Separated Power-Density Bases:** `Pmax_mW_m2_anode`, `Pmax_W_m2_anode`, `log10_Pmax_mW_m2_anode` (primary modeling target), `Pmax_mW_m2_cathode`, `Pmax_W_m3_volume`, and `pmax_anode_conversion_source`. Cross-basis conversions (e.g., $\text{W/m}^3 \rightarrow \text{mW/m}^2\;\text{anode}$) are computed **only** when total power can be recovered from explicitly reported reactor volume or cathode area alongside reported anode area; otherwise unconvertible targets remain `NaN`.
- **Internal Resistance:** `R_int_ohm` and area-specific resistance `R_area_ohm_m2 = R_int_ohm * anode_area_m2` (or direct conversion from $\Omega\cdot\text{m}^2$ / $\Omega\cdot\text{cm}^2$), plus `log_R_area_ohm_m2 = ln(R_area_ohm_m2)`.
- **Defensible COD:** `COD_mg_L` uses direct COD measurements where reported; stoichiometric conversion from `substrate_concentration` (`cod_converted_flag = True`) is performed only for chemically defined substrates with stoichiometric factors in `data/vocab/substrates.csv` and mass-concentration units (`mg/L`, `g/L`).

### 2.5 Cross-Study Validation, Fold-Isolated Preprocessing & Baselines

#### Grouped & Comparison Validation (`src/mfc/splits.py`)
To evaluate true cross-study generalization without data leakage, `paper_grouped_splits()` partitions folds strictly by `paper_id` (`n_splits = 5`), and `lab_grouped_splits()` partitions strictly by `lab_group` (defined from corresponding-author surname plus institution), asserting zero overlap in both `lab_group` and `paper_id`. Every grouped iterator invokes `assert_no_leak()` on every fold to verify zero sample-index and zero group overlap. A non-grouped `random_comparison_splits()` (`KFold`) is retained **solely** to quantify the optimistic leakage gap:
$$\Delta E = E_{\text{grouped}} - E_{\text{random}}.$$
All split indices and group IDs are persisted via `save_split_assignments()` across 5 repeated seeds.

#### Fold-Isolated Preprocessing & Baselines (`src/mfc/baselines.py`, `src/mfc/metrics.py`)
All scalers, imputers, and encoders are fit strictly inside each training fold using `build_preprocessor()` (`ColumnTransformer`: numeric median imputation with `add_indicator=True` followed by `StandardScaler`; categorical constant `"missing"` imputation followed by `OneHotEncoder(handle_unknown="ignore")`). Targets (`log10_Pmax_mW_m2_anode`) are never imputed.

Eight required baselines are evaluated under identical splits (`REQUIRED_BASELINES`):
1. `global_median` (`DummyRegressor(strategy="median")`),
2. `per_substrate_median` (`PerSubstrateMedianRegressor` with training-median fallback),
3. `ridge` (`Ridge(alpha=1.0)`),
4. `random_forest` (`RandomForestRegressor`, `n_estimators=200`),
5. `xgboost` (`XGBRegressor`, `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`),
6. `svr` (`SVR(kernel="rbf", C=1.0)`),
7. `mlp` (scikit-learn `MLPRegressor`, `hidden_layer_sizes=(64, 32)`, `max_iter=500`),
8. `physics_only` (`PhysicsOnlyMFCBaseline`: evaluates $P_{\text{area}} = \text{OCV}^2 / (4 R_{\text{area}})$ directly on rows with both reported $\text{OCV}$ and $R_{\text{area}}$).

Metrics (`src/mfc/metrics.py`) report RMSE, MAE, and $R^2$ in both $\log_{10}$ space and original $\text{mW/m}^2$ space, per-paper error distributions (`per_paper_error_summary()`), cluster-bootstrap 95% confidence intervals resampled over unique papers (`bootstrap_paper_ci()`, `bootstrap_gap_ci()`, `bootstrap_resamples: 500`), and physical bound violation rates (`physical_consistency_metrics()`).

### 2.6 Physics-Constrained Neural Architecture, Masked Losses & Uncertainty

#### Model Variants (`src/mfc/physics_model.py`)
Four PyTorch tabular neural architectures are compared on identical fold-isolated preprocessed inputs (`hidden_dim=64`, `GELU` activations, `dropout=0.1` unless tuned):
1. **`plain_mlp` (`PlainMLPMFC`):** Two-hidden-layer MLP mapping design features directly to $\log_{10}(P_{\max})$.
2. **`soft_constraint` (`SoftConstraintMLP`):** Shared trunk with three heads predicting $\hat{y} = \log_{10}(P_{\max})$, bounded $\widehat{\text{OCV}} \in [0.3, 1.2]\;\text{V}$ via scaled sigmoid, and $\widehat{\ln R}_{\text{area}}$, trained with a soft consistency penalty against the circuit relation.
3. **`gray_box` (`GrayBoxMFC(..., use_residual=False)`):** Main physics-constrained architecture. The network predicts only latent electrochemical quantities $(\widehat{\text{OCV}}, \widehat{\ln R}_{\text{area}})$, and a fixed equivalent-circuit layer (`circuit_power_from_ocv_and_log_r()`) computes areal power density at matched load assuming linear polarization:
   $$P_{\text{area}} = \frac{\widehat{\text{OCV}}^2}{4 R_{\text{area}}}\;\;[\text{W/m}^2], \qquad \log_{10}(P_{\text{phys, mW/m}^2}) = \log_{10}(250) + 2\log_{10}(\widehat{\text{OCV}}) - \frac{\widehat{\ln R}_{\text{area}}}{\ln 10},$$
   using $1\;\text{W/m}^2 = 1000\;\text{mW/m}^2$.
4. **`gray_box_residual` (`GrayBoxMFC(..., use_residual=True)`):** Adds a learned additive log-space residual $\hat{r}(x)$ such that $\hat{y} = \log_{10}(P_{\text{phys, mW/m}^2}) + \hat{r}(x)$, regularized by $L_2$ penalty to capture systematic deviations from linear polarization (activation overpotentials, concentration losses, and power overshoot).

#### Masked Physics Losses & Training Protocol (`src/mfc/train.py`)
`compute_masked_physics_loss()` enforces strict `torch.bool` masking (`ocv_mask`, `log_r_mask`) so rows missing $\text{OCV}$ or $R_{\text{area}}$ contribute zero to auxiliary physics loss and gradient:
$$\mathcal{L} = \text{MSE}(\hat{y}, y) + w_{\text{ocv}}\,\text{MSE}_{m_{\text{ocv}}}(\widehat{\text{OCV}}, \text{OCV}) + w_{R}\,\text{MSE}_{m_{R}}(\widehat{\ln R}_{\text{area}}, \ln R_{\text{area}}) + w_{\text{cons}}\,\mathcal{L}_{\text{cons}} + w_{\text{res}}\,\overline{\hat{r}^2},$$
with default YAML weights $w_{\text{ocv}}=0.3$, $w_{R}=0.3$, $w_{\text{cons}}=0.2$ (applied only to `SoftConstraintMLP`), and $w_{\text{res}}=0.01$ (applied only to `GrayBoxMFC(..., use_residual=True)`).

Models optimize with `AdamW` (`lr=0.003`, `weight_decay=0.0001`, `batch_size=32`, `max_epochs=200`), deterministic RNG seeding (`set_seed()`), and early stopping (`patience=20`) monitored on a paper-grouped inner validation split inside `train_df`—never touching `test_df`. When enabled, `tune_physics_hyperparams()` searches `hidden_dim` $\in \{32, 64\}$, `learning_rate` $\in \{0.001, 0.003\}$, and `w_ocv` $\in \{0.1, 0.3\}$ strictly over 3-fold paper-grouped inner CV. Each run snapshots `config_used.yaml`, `git_commit`, `seed`, and `metrics.json` via `save_run_metadata()`.

#### Uncertainty, Explainability & Cross-Study Orchestration (`src/mfc/explain.py`, `src/mfc/run_all.py`)
Epistemic prediction uncertainty is quantified via deep ensembles (`train_ensemble_on_fold()`, `n_ensemble_seeds: 5`, yielding `pred_mean` and `pred_std` across ensemble members) and a `GaussianProcessRegressor` (`ConstantKernel * Matern(nu=2.5) + WhiteKernel`) under `evaluate_uncertainty_cv()`, reporting empirical prediction-interval coverage via `compute_interval_coverage()`. Model interpretability uses `shap.TreeExplainer` for tree baselines (`compute_heldout_shap()`) and `permutation_importance` across all models (`compute_heldout_permutation_importance()`) evaluated strictly on held-out paper-grouped test folds, with cross-fold ranking stability measured via pairwise Spearman correlations (`compute_importance_stability()`). Full multi-seed cross-study orchestration (`run_cross_study_validation()` in `src/mfc/run_all.py`) and the four-variant ablation suite (`run_physics_ablations()`) are implemented and ready to execute once `data/processed/verified_observations.csv` / `data/interim/dataset_v1.parquet` is populated with human-verified records.

---

## 3. Results

`[PENDING: No human-verified experimental observations are in data/processed/ yet; per project integrity rules, zero performance metrics or dataset counts are fabricated]`

Currently, `data/processed/verified_observations.csv` contains only the schema header row, `docs/prisma_log.csv` contains initial unscreened candidate metadata, and `results/` contains no empirical output files. Once human-verified records are exported from `src/mfc/extraction/review_dashboard.py` and the Phase 6–7 evaluation pipeline executes, the following result tables and figures will be populated directly from `results/summary_metrics.json`, `results/results_table.csv`, `results/per_paper_errors.csv`, `results/rmse_comparison.png`, and `results/generalization_gap.png`.

### 3.1 Corpus Summary & Physics Constraint Coverage
*Source target: `results/summary_metrics.json` & `data/interim/data_quality_report.json`*

| Metric | Value | Notes |
|---|---|---|
| PRISMA records identified / deduplicated / screened / included | `[PENDING]` | Reconciled from `docs/prisma_log.csv` |
| Approved experimental rows ($N$) | `[PENDING]` | `verification_status == 'approved'` only |
| Distinct papers ($N_{\text{papers}}$) / labs ($N_{\text{labs}}$) | `[PENDING]` | Median & max rows per paper/lab |
| Reported `pmax_basis` breakdown (`anode_area` / `cathode_area` / `reactor_volume`) | `[PENDING]` | Raw bases kept strictly separate |
| OCV coverage (`ocv_fraction`) | `[PENDING]` | Fraction of rows entering `ocv_mask` |
| Internal resistance coverage (`r_int_fraction`) | `[PENDING]` | Fraction of rows entering `log_r_mask` |
| Joint OCV + $R_{\text{area}}$ coverage (`both_physics_fraction`) | `[PENDING]` | Eligible subset for `physics_only` baseline |

### 3.2 Task A (Design-Stage) Cross-Study Performance & Generalization Gap
*Source target: `results/results_table.csv`, `results/rmse_comparison.png`, `results/generalization_gap.png`*

| Model | Random CV RMSE ($\log_{10}$) | Paper-Grouped RMSE ($\log_{10}$) | Lab-Grouped RMSE ($\log_{10}$) | Paper-Grouped MAE ($\log_{10}$) | Paper-Grouped $R^2$ ($\log_{10}$) | $\Delta E_{\text{paper}} = E_{\text{paper}} - E_{\text{random}}$ [95% CI] |
|---|---|---|---|---|---|---|
| `global_median` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `per_substrate_median` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `ridge` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `random_forest` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `xgboost` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `svr` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `mlp` (sklearn) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `plain_mlp` (PyTorch) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `soft_constraint` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `gray_box` (ours) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `gray_box_residual` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 3.3 Task B (Diagnostic Sanity Check) & Physics-Only Comparison
*Source target: `results/summary_metrics.json`*

| Model (Task B inputs: Task A + measured OCV & $\ln R_{\text{area}}$) | Subset Scope | Paper-Grouped RMSE ($\log_{10}$) | Paper-Grouped MAE ($\log_{10}$) | Original-Space RMSE ($\text{mW/m}^2$) |
|---|---|---|---|---|
| `physics_only` ($P_{\text{area}} = \text{OCV}^2 / (4 R_{\text{area}})$) | Joint OCV + $R_{\text{area}}$ subset | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `ridge` (Task B) | All / Joint subset | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `xgboost` (Task B) | All / Joint subset | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `gray_box` (Task B) | All / Joint subset | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 3.4 Physics Consistency, Uncertainty Calibration & Ablations
*Source target: `results/summary_metrics.json` & `results/per_paper_errors.csv`*

| Variant / Diagnostic | Non-Positive Power Frac | OCV Out-of-Bounds Frac | $R_{\text{area}}$ Out-of-Bounds Frac | Held-Out OCV MAE (V) | Held-Out $\ln R_{\text{area}}$ MAE | 95% PI Coverage (Paper-Grouped) |
|---|---|---|---|---|---|---|
| `plain_mlp` | `[PENDING]` | N/A | N/A | N/A | N/A | `[PENDING]` |
| `soft_constraint` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `gray_box` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `gray_box_residual` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Gaussian Process (`gaussian_process`) | `[PENDING]` | N/A | N/A | N/A | N/A | `[PENDING]` |

- **Per-paper error distribution (`results/per_paper_errors.csv`):** `[PENDING: Report median, IQR, and worst-5 paper RMSE/bias in log10 space to verify mean metrics do not mask outlier studies.]`
- **Held-out explainability (`src/mfc/explain.py`):** `[PENDING: Report top SHAP features for tree baselines and cross-fold permutation importance stability on held-out folds only.]`
- **Figure placeholders:**
  - `results/rmse_comparison.png` — `[PENDING: Grouped bar/box comparison of log10 RMSE across models and split modes]`
  - `results/generalization_gap.png` — `[PENDING: Random vs. paper-grouped and lab-grouped error with bootstrap 95% CIs]`

---

## 4. Limitations & Pre-Submission Risk Checklist

### 4.1 Methodological & Domain Limitations
1. **Literature publication bias:** Peer-reviewed MFC papers disproportionately report high-performing electrode modifications and successful steady-state runs while under-reporting low-performing or failed bioelectrochemical trials.
2. **Heterogeneous $P_{\max}$ definitions:** Reported maximum power density may derive from a polarization-curve sweep (`polarization_curve`), a fixed-load steady state (`fixed_load_steady_state`), or linear sweep voltammetry (`linear_sweep_voltammetry`), which can yield systematically different peak values (including power overshoot effects).
3. **Linear polarization & matched-load idealization:** The gray-box circuit relation $P_{\text{area}} = \text{OCV}^2 / (4 R_{\text{area}})$ assumes linear polarization and matched external/internal resistance ($R_{\text{ext}} = R_{\text{int}}$). Real MFCs exhibit nonlinear activation overpotentials, mass-transfer/concentration losses, and voltage hysteresis; `gray_box_residual` is included specifically to test whether a regularized residual corrects these departures.
4. **Partial physics-constraint coverage:** Many primary studies report $P_{\max}$ without co-reporting both $\text{OCV}$ and $R_{\text{int}}$ (or the anode geometric area needed to convert $\Omega$ to $\Omega\cdot\text{m}^2$). When coverage is low, masked physics terms act only on the covered subset, and `physics_only` evaluation is restricted to that subset.
5. **Small-data & lab-dominance risks:** Literature-derived tabular MFC datasets remain modest in sample and unique-lab count; if a small number of research groups dominate the corpus, `lab_grouped` CV variance will be high and individual high-leverage studies may skew aggregate metrics.
6. **Pending empirical corpus execution:** All software modules for literature discovery/extraction (Extraction Phases 1–7) and schema/harmonization/grouped validation/physics modeling/explainability (Core Phases 0–7) are implemented and unit-tested, while empirical `results/` tables and figures await human-verified primary experimental observations in `data/processed/verified_observations.csv` (`data/interim/dataset_v1.parquet`).

### 4.2 Pre-Submission Risk Checklist (Section 11)
- [ ] Run the primary-literature novelty check (dataset papers and physics-informed MFC models) and cite what you find.
- [ ] Verify every reference and every claim attributed to a review (open the full texts).
- [ ] Number of papers, labs and rows reported honestly, with rows per paper and per lab.
- [ ] Constraint coverage reported (what fraction of rows could use each physics term).
- [ ] Physics-only and simple baselines included.
- [ ] Results reported for random, paper-grouped and lab-grouped validation.
- [ ] Limitations stated: publication bias toward high power, Pmax definition differences, small data.
- [ ] Dataset and code released with a licence; third-party datasets used within their terms.
