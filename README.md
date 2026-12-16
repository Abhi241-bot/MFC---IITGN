# MFC-PINN: Cross-Study Generalizable Physics-Constrained ML for Microbial Fuel Cells

Research codebase for predicting microbial fuel cell (MFC) maximum power density from design and operating conditions, measuring cross-paper and cross-lab generalization, and automating literature discovery and provenance-tracked experimental data extraction with mandatory human verification.

## Architecture Overview

The project consists of two decoupled stages separated by a **human-verification gate**:

1. **Automated Literature Discovery & Extraction (`src/mfc/extraction/`)**
   - `paper_discovery.py`: Queries OpenAlex, Crossref, and Semantic Scholar; deduplicates by DOI and normalized title without title-only inclusion.
   - `pdf_downloader.py`: Retrieves legally accessible PDFs (OA, Unpaywall, user-supplied institutional links) to a directory **outside Git**.
   - `document_parser.py`: Extracts text sections, tables, figure captions, and references with page/table/figure identifiers (Docling + OCR fallback).
   - `llm_extractor.py`: Extracts structured MFC observations using a configurable LLM provider with full provenance and `null` for missing values.
   - `figure_extractor.py`: Identifies polarization, power-density, and V-I figures for manual/semi-automated digitization and stores digitized points separately.
   - `data_validator.py`: Flags unit ambiguities, missingness, duplicates, and physical-bound violations without overwriting raw data.
   - `database.py`: SQLite storage (`papers`, `experiments`, `measurements`, `extraction_provenance`, `verification_records`) and CSV/Parquet export of verified-only rows.
   - `review_dashboard.py`: Streamlit dashboard for inspecting provenance, editing extractions, and approving/rejecting observations.
   - `pipeline.py`: End-to-end orchestration with checkpointing, retries, rate limiting, caching, and resume support.

2. **Physics-Constrained Modeling & Grouped Validation (`src/mfc/`)**
   - `schema.py`: Pandera schema and controlled-vocabulary validation (`data/vocab/`).
   - `harmonize.py`: Unit harmonization into separate columns, keeping anode-area (`mW/m²`), cathode-area (`mW/m²`), and volumetric (`W/m³`) power densities strictly separate.
   - `splits.py`: Paper-grouped (`paper_id`) and lab-grouped (`lab_group`) cross-validation with leakage assertions, plus random splits strictly for generalization-gap ($\Delta E$) measurement.
   - `baselines.py`: Global median, per-substrate median, ridge, random forest, XGBoost, SVR, MLP, and physics-only ($P_{\max} = \text{OCV}^2 / (4 R_{\text{int}})$) baselines.
   - `physics_model.py`: Gray-box physics-constrained tabular neural network, soft-constraint MLP, masked consistency losses, and residual ablation.
   - `train.py`, `explain.py`, `metrics.py`: Fold-isolated preprocessing, grouped inner-CV tuning, ensemble uncertainty, SHAP/permutation importance, and bootstrap CIs over papers.

## Repository Layout

```text
├── AGENTS.md                 # Always-on research & data-integrity rules
├── .agents/                  # Antigravity project rules and workflow skills
├── configs/                  # YAML configurations (no hardcoded magic numbers)
├── data/                     # raw/, raw/search/, interim/, processed/, vocab/
├── docs/                     # protocol.md, prisma_log.csv, decisions.md
├── notebooks/                # Exploratory analysis notebooks
├── results/                  # Saved configs, split assignments, metrics, figures
├── src/mfc/                  # Core ML & extraction packages
└── tests/                    # Automated verification tests
```

## Research Integrity Rules (Summary)

- Never invent, estimate, or synthesize experimental data; unreported values stay `null`.
- Never use review papers as primary experimental observations.
- Every measurement must trace to `paper_id`, `DOI`, page number, table/figure ID, and source text.
- Never overwrite raw values or mix power-density normalization bases.
- Only human-verified records may enter model training datasets.

## Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

To install optional literature-extraction dependencies in later phases:

```powershell
pip install -e ".[extraction]"
```

## Verification Commands

```powershell
pytest -q
ruff check .
```
