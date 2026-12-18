# Code Audit — 2026-12-18

Scope: `src/mfc/**` (excluding `src/mfc/extraction/readable_export.py`, which another agent owns), `tests/**`, `configs/default.yaml`, checked against the rules in `CLAUDE.md` / `AGENTS.md` / `.agents/rules`. The audit did not run the extraction pipeline, call external APIs or LLMs, or write to anything under `data/`.

## Summary

The project is in good shape on the main ML-validation rules. Grouped splits assert zero `paper_id`/`lab_group` overlap and have a test that fails on leakage. Preprocessing is fitted inside each training fold. Missing physics terms are masked out of the loss, and there is a test for that. All required baselines are present, and random KFold is labelled as the ΔE comparison only.

The most serious problem was the **human-approval gate**. It was enforced only at the SQLite export and in `harmonize` (which accepts `--allow-unapproved`). None of the training and evaluation entry points (`run_all`, `baselines.evaluate_baselines_cv`, `explain.*`) checked `verification_status`. They now refuse any data containing a row that is not `approved`.

Other confirmed issues:
- The verified export let through papers marked `duplicate` and papers whose publication type is review.
- Editing experiment metadata kept an earlier approval.
- When the LLM reported "not a primary study", the paper's experiments were not flagged.
- Deduplication on the SQLite side merged papers with distinct DOIs.
- Several unit problems could put wrong numbers into columns or into harmonized values: kΩ/µS/K values entered fixed-unit columns raw, MΩ was read as mΩ, COD units were converted twice, and `0,5` was parsed as 5.

All 13 confirmed issues are fixed and have regression tests in `tests/test_code_audit_regressions.py`, except A12 (no test, see the table). Seven design-level items are left for a human (H1–H7).

## Findings

| ID | Severity | Location (after fix) | Description | Status | Test added |
|---|---|---|---|---|---|
| A1 | critical | `src/mfc/schema.py:367`; calls in `src/mfc/run_all.py:466`, `src/mfc/baselines.py:250`, `src/mfc/explain.py:121` | Training and evaluation entry points never checked `verification_status`. A dataset built with `harmonize --allow-unapproved` (or any parquet) could be trained on, which breaks the rule "only human-verified records may enter model training". Added `assert_training_rows_approved()`. A missing column or any non-`approved` row raises an error. | fixed | `test_assert_training_rows_approved_rejects_unverified_rows`, `test_training_entry_points_refuse_unapproved_rows` (the 4 existing ML fixtures now carry `verification_status="approved"`) |
| A2 | high | `src/mfc/extraction/database.py:633-634` | `export_verified_observations` filtered only `screening_status != 'excluded'`. Approved rows from papers marked `duplicate` (double-counting) and from review-type papers (`publication_type` contains "review") reached `verified_observations.*`. | fixed | `test_export_excludes_duplicate_and_review_papers` |
| A3 | high | `src/mfc/extraction/llm_extractor.py:362` | When the LLM returned `is_primary_experimental_study=false` at paper level, experiments were not flagged unless each one also set `is_review_paper_warning`. Now every experiment gets `needs_review` and an ambiguity note. | fixed | `test_non_primary_paper_flags_experiments_for_review` |
| A4 | medium | `src/mfc/extraction/database.py:315` (`upsert_papers`), `src/mfc/extraction/paper_discovery.py:477` | The SQLite upsert fell back to matching on title alone. It merged a new paper with a **different DOI** into an existing row and kept only the old DOI, which contradicts the logged decision "never merging two distinct DOIs". Neither dedup path checked the year, although the screen-papers workflow specifies title + year. | fixed | `test_upsert_does_not_merge_distinct_dois_or_years`, `test_in_memory_dedup_respects_year` |
| A5 | medium | `src/mfc/extraction/database.py:1310` (`edit_experiment_metadata`) | Editing an **approved** experiment (for example changing `pmax_basis`) left it `approved`, so the edited record was exported without being approved again. Measurement edits already reset to `pending`. Experiment edits now do the same, and the audit snapshot logs the status change. | fixed | `test_experiment_metadata_edit_requires_reapproval` |
| A6 | medium | `src/mfc/schema.py:391-470` (`pivot_verified_long_to_wide`) | Raw numbers were copied into fixed-unit columns (`temperature_c`, `conductivity_ms_cm`, `external_resistance_ohm`) whatever the raw unit. For example, 1 kΩ became 1 Ω and 1500 µS/cm became 1500 mS/cm. OCV handled only `mV`. `harmonized_value` was used without checking `harmonized_unit`. Values in recognised units are now converted with fixed factors (kΩ, MΩ, µS/cm, S/m, mS/m, K, mV). Unknown units are left null and a warning is emitted. | fixed | `test_pivot_converts_or_nulls_fixed_unit_columns` |
| A7 | medium | `src/mfc/harmonize.py:94,315` | When a substrate concentration was already in COD units (`mg COD/L`), the stoichiometric factor was applied anyway, so 1000 mg COD/L of acetate became 780 mg/L, flagged as converted. COD units are now taken as COD directly (`cod_conversion_method="substrate_concentration_reported_as_cod"`, not flagged as converted). | fixed | `test_substrate_concentration_in_cod_units_is_not_reconverted` |
| A8 | medium | `src/mfc/harmonize.py:49-50,136`; `src/mfc/extraction/data_validator.py:45-46,169` | Unit normalization lowercases first, so `MΩ` (mega-ohm) became `mohm` and was read as **milli**-ohm, a 10⁹ error in `R_int`/`R_area` and in the V–I–P check. Mega-ohm is now resolved before lowercasing. | fixed | `test_megaohm_and_milliohm_are_not_conflated` |
| A9 | low | `src/mfc/extraction/data_validator.py:179` | The allowed-unit lists contained forms such as `"mg cod/l"`, `"g/l cod"` and `"°c"`, and area-resistance units without `^2`. After normalization these could never match, so valid `mg COD/L` and `Ω·cm²` values were always flagged, and the V–I–P check never ran for `Ω·cm²`. The lists are now normalized the same way as the units they are compared with, and `^2` variants were added. | fixed | `test_validator_accepts_normalized_cod_and_area_resistance_units` |
| A10 | low | `src/mfc/extraction/data_validator.py:187`; `llm_extractor._coerce_numeric` | Commas were removed before parsing, so a decimal-comma value `"0,5"` became `5.0`. A comma is now accepted only as a thousands separator. Anything else returns `None` and is left for review. | fixed | `test_decimal_comma_is_not_read_as_thousands` |
| A11 | low | `src/mfc/baselines.py:53` (`load_baseline_hyperparams`), `configs/default.yaml` `modeling.baselines` | Baseline hyperparameters (ridge alpha, RF/XGB/SVR/MLP settings) were hardcoded in Python, against the code-style rule. They are now read from YAML. The values are unchanged. | fixed | `test_baseline_hyperparameters_are_loaded_from_config` |
| A12 | low | `src/mfc/train.py:362`, `configs/default.yaml` `modeling.training.early_stopping_n_splits` | The early-stopping inner split count (`min(5, …)`) was a hardcoded number. It now comes from YAML. The value is unchanged. | fixed | covered by existing training tests (no dedicated test) |
| A13 | low | `src/mfc/explain.py:845` | The Phase 7 outputs (`compute_explanations(output_dir=...)`) did not save a config snapshot or the git commit hash (rule 10). Both are now written. | fixed | none (runs through the existing slow `test_physics_ablations_and_compute_explanations`, which does not set `output_dir`). Left untested to keep the suite fast. |
| H1 | medium | `database.py` measurements table; `llm_extractor.py` | `harmonization_justification` is computed and required by the LLM integrity check, but `measurements` has no column for it, so it is **discarded on save**. The harmonization rule says to record the justification. Fixing this needs a schema migration (`ALTER TABLE`) on the user's SQLite DB, which this audit was not allowed to touch. | fixed 2026-12-18 (see decisions.md) | `tests/test_open_issue_fixes.py` |
| H2 | medium | `database.py` `export_verified_observations` | The export allows `identified`/`screened` papers, not only `included` ones. Requiring `included` would match the PRISMA flow, but no paper in the current DB is `included` yet. That is a protocol decision. | fixed 2026-12-18 (see decisions.md) | `tests/test_open_issue_fixes.py` |
| H3 | medium | `schema.py` `pivot_verified_long_to_wide` | `lab_group` is always `None` in the pivot (there is no source for it in the export), so lab-grouped CV can never run on real data. Deriving it from corresponding author + institution needs a data-model decision. | fixed 2026-12-18 (see decisions.md) | `tests/test_open_issue_fixes.py` |
| H4 | low | `database.py` `save_extracted_experiments` | Re-running extraction upserts and **overwrites** human-edited raw values. Status resets to `pending`, so the gate holds, but the human edits survive only in the audit log. Whether re-extraction should skip reviewed records is a design choice. | fixed 2026-12-18 (see decisions.md) | `tests/test_open_issue_fixes.py` |
| H5 | low | `database.py` `edit_measurement_value`, dashboard | Editing a measurement's raw value or unit leaves an LLM-proposed `harmonized_value` in place. Because the pivot prefers harmonized values for temperature, conductivity and external resistance, an out-of-date harmonized value can survive re-approval. Options: clear it on raw edits, or show it more prominently in the dashboard. | fixed 2026-12-18 (see decisions.md) | `tests/test_open_issue_fixes.py` |
| H6 | low | `train.py` `tune_physics_hyperparams` | Inner-CV tuning uses the same inner validation fold for early stopping and for scoring candidates. This gives a small optimistic bias **within the training fold**, with no test-fold leakage. Tuning is off by default in `run_all`. | fixed 2026-12-18 (see decisions.md) | `tests/test_open_issue_fixes.py` |
| H7 | info | `pyproject.toml` `addopts = "-q"` | `pytest -q` becomes `-qq` and prints no pass/fail summary line, although the exit code is still correct. Running plain `pytest` prints the summary. Cosmetic only. | fixed 2026-12-18 | – |

## Checklist items verified OK

- **Grouped splits** (`splits.py`): `grouped_splits`, `paper_grouped_splits` and `lab_grouped_splits` call `assert_no_leak` (index and group overlap) on every fold. Lab splits also assert no `paper_id` overlap, and NaN groups raise an error. `test_grouped_splits_prevent_paper_and_lab_leakage` fails when leakage occurs.
- **Random KFold** is used only through `random_comparison_splits`. It is labelled "comparison only" in plots and in `summary_metrics.json` (`random_split_purpose`, `is_comparison_only`).
- **Fold-isolated preprocessing:** `build_preprocessor` (median imputer with missing indicators, scaler, one-hot encoder) is built and fitted on the training fold only in `baselines`, `train`, `explain` (SHAP, permutation, GP) and `run_all`. `transform` is applied to the test fold only. Imputation fills missing values only inside the model's feature matrix. It never writes back to stored data, so it does not violate rule 1.
- **Tuning** uses grouped inner CV only (`tune_physics_hyperparams`). Early stopping uses a paper-grouped inner split of the training fold. The test fold is never used.
- **Required baselines:** `global_median`, `per_substrate_median`, `ridge`, `random_forest`, `xgboost`, `svr`, `mlp` and `physics_only` are all present. The physics-only formula `log10(1000·OCV²/(4·R_area))` and the gray-box layer `log10(250)+2·log10(OCV)−ln(R)/ln10` were checked by hand, and both use the natural-log `log_R_area_ohm_m2` consistently.
- **Masked physics loss:** `compute_masked_physics_loss` requires boolean masks, and masked-out rows contribute zero. Tested in `test_masked_rows_contribute_strictly_zero_to_constraint_loss`.
- **Seeds and run artifacts:** `set_seed` covers Python, NumPy and torch. `run_all` saves `config_used.yaml`, `git_commit`, seeds, `splits/*.csv`, metrics JSON, a per-paper error CSV and plots.
- **Pmax bases** stay separate in `harmonize.py`. Raw columns are never overwritten. Cross-basis conversion happens only when the required geometry is reported, and its source is recorded in `pmax_anode_conversion_source`. Hand-checked unit factors: µW/cm²→10 mW/m², mW/cm²→1e4, W/L→1e3 W/m³, Ω·cm²→1e-4 Ω·m².
- **Never auto-approved:** LLM output `approved` is coerced to `pending` in both the pydantic model and `save_extracted_experiments`. Confidence is used only to add flags, never to approve. `apply_validation_flags` only moves records from `pending` to `needs_review`.
- **Dashboard:** no path bypasses the gate. Its export calls `export_verified_observations`, and approval is a separate explicit button.
- **Secrets:** API keys (`GEMINI_API_KEY`/`GOOGLE_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`) and the mailto/Unpaywall emails are read from the environment or a gitignored `.env`. They are never logged or written to disk.
- **PDFs:** `pdf_downloader.py` treats 401/403 and HTML (non-`%PDF-`) responses as `restricted`, with no circumvention. Discovery's "mirror fallback" uses only OpenAlex OA `pdf_url` locations. `ensure_outside_git()` enforces storage outside the repo. `*.pdf` and `*.sqlite` are gitignored.
- **CLI entry points** (`python -m mfc.schema|harmonize|run_all`, `pipeline.main`, `pdf_downloader.main`, `paper_discovery.main`) parse arguments and dispatch correctly.
- **Lint and types:** ruff is clean. Public functions have type hints and docstrings.

## Files changed

- `src/mfc/schema.py`, `src/mfc/harmonize.py`, `src/mfc/baselines.py`, `src/mfc/train.py`, `src/mfc/run_all.py`, `src/mfc/explain.py`
- `src/mfc/extraction/database.py`, `src/mfc/extraction/llm_extractor.py`, `src/mfc/extraction/data_validator.py`, `src/mfc/extraction/paper_discovery.py`
- `configs/default.yaml` (added `modeling.baselines` and `modeling.training.early_stopping_n_splits`; the other agent's `paths.readable_export` was left as is)
- `tests/test_code_audit_regressions.py` (new, 13 tests). Added `verification_status="approved"` to the fixtures in `tests/test_cross_study_validation.py`, `tests/test_explain_uncertainty.py`, `tests/test_physics_model.py` and `tests/test_splits_baselines.py`.
- `docs/decisions.md` (2026-12-18 entry), this report.

## Final results

```
$ .venv/Scripts/python.exe -m pytest
69 passed, 2 warnings in 83.39s (0:01:23)

$ .venv/Scripts/python.exe -m ruff check .
All checks passed!
```

The 2 warnings are sklearn Gaussian-process `ConvergenceWarning`s (noise level at its lower bound) from the existing uncertainty test. They are not failures. The 69 tests include the other agent's `tests/test_readable_export.py`, which also passes.

## Follow-up (2026-12-18)
H1–H7 were resolved after review. H3 was kept rather than removed, because lab-grouped CV is part of the research question; `lab_group` is now entered by a reviewer. See the "Resolving audit items H1–H7" entry in `docs/decisions.md` and `tests/test_open_issue_fixes.py`.
