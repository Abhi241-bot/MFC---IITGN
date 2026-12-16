# MFC Literature Extraction & Modeling Protocol (Draft Outline)

> Status: Phase 0 scaffold. Schema details and controlled vocabularies will be finalized in Phase 2 prior to full extraction.

## 1. Scope & Eligibility
- Primary peer-reviewed experimental microbial fuel cell (MFC) studies reporting quantitative performance metrics.
- Exclude review articles, purely theoretical/simulation-only papers without primary experiments, and non-MFC bioelectrochemical systems unless explicitly scoped.
- Do not classify a paper as `included` solely from its title.

## 2. PRISMA Status & Exclusion Vocabulary
- Status values: `identified`, `duplicate`, `screened`, `excluded`, `included`.
- Exclusion reasons (to be expanded if needed): `review_paper`, `non_mfc`, `no_primary_experiment`, `no_quantitative_performance`, `full_text_unavailable`, `duplicate`.

## 3. Provenance Requirements
Every extracted field must store:
- `raw_value`, `raw_unit`, and `harmonized_value` (if conversion is justified)
- `paper_id`, `doi`, `page_number`, `table_or_figure_id`, `source_text`
- `extraction_method` (`reported`, `calculated`, or `figure_digitized`)
- `extraction_confidence`, `verification_status` (`pending`, `approved`, `rejected`, `needs_review`)

## 4. Normalization Rules
- Never mix anode-area (`mW/m² anode`), cathode-area (`mW/m² cathode`), and volumetric (`W/m³`) power densities.
- Missing values remain `null` with `reported=False`.

## 5. Target Dataset Schema (Placeholder)
Fields to be enforced by `mfc.schema`:
- Identifiers & provenance: `experiment_id`, `paper_id`, `doi`, `lab_group`, `extractor`, `verification_status`
- Design & operating conditions: `reactor_configuration`, `substrate`, `substrate_concentration`, `cod`, `anode_material`, `cathode_material`, `anode_area`, `cathode_area`, `reactor_volume`, `temperature`, `ph`, `conductivity`, `external_resistance`
- Electrical & treatment performance: `ocv`, `internal_resistance`, `pmax_raw`, `pmax_unit`, `pmax_basis`, `pmax_measurement_method`, `coulombic_efficiency`, `cod_removal`
