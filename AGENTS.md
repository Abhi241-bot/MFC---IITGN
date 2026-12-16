# MFC-PINN Project

Goal: predict microbial fuel cell (MFC) maximum power density from design and operating conditions using a physics-constrained tabular neural network, and measure generalization to unseen papers and labs, backed by an audited literature discovery and extraction pipeline.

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

## Stack
Python 3.12, pandas, scikit-learn, xgboost, PyTorch, shap, pandera, pydantic, pyyaml, pytest, ruff.

## Commands
- Tests: `pytest -q`
- Lint: `ruff check .`
- Validate schema (once implemented): `python -m mfc.schema data/interim/dataset_v1.parquet`
