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
