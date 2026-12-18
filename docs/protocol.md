# MFC Literature Extraction & Modeling Protocol

> Status: Finalized schema & controlled vocabularies (Core Phase 2).

## 1. Scope & Eligibility
- Primary peer-reviewed experimental microbial fuel cell (MFC) studies reporting quantitative performance metrics.
- Exclude review articles, purely theoretical/simulation-only papers without primary experiments, and non-MFC bioelectrochemical systems unless explicitly scoped.
- Do not classify a paper as `included` solely from its title.

## 2. PRISMA Status & Exclusion Vocabulary
- Status values: `identified`, `duplicate`, `screened`, `excluded`, `included`.
- Exclusion reasons: `review_paper`, `non_mfc`, `no_primary_experiment`, `no_quantitative_performance`, `full_text_unavailable`, `duplicate`.

## 3. Provenance & Verification Gate
Every extracted field must store:
- `raw_value`, `raw_unit`, and `harmonized_value` (only in separate harmonized columns when conversion is justified)
- `paper_id`, `doi`, `page_number` / `source_location`, `table_or_figure_id`, `source_text`
- `extraction_method` (`reported`, `calculated`, or `figure_digitized`), `figure_digitized_flag`
- `extraction_confidence` (metadata only), `verification_status` (`pending`, `approved`, `rejected`, `needs_review`)
- **Human-only training gate:** Only rows with `verification_status == 'approved'` may enter modeling datasets.
- **`lab_group` rule:** Defined from `(corresponding_author_surname, institution)` when stated; used for lab-grouped cross-validation. Entered by a human reviewer per paper in the review dashboard (`set_paper_lab_group`, logged in `verification_records`); never inferred automatically. Papers from the same lab must share the same key.
- **Export gate:** Only approved experiments/measurements from papers with `screening_status == 'included'` enter `data/processed/verified_observations.*`.

## 4. Normalization Rules
- Never mix anode-area (`mW/m² anode`), cathode-area (`mW/m² cathode`), and volumetric (`W/m³`) power densities.
- Missing values remain `null` with `reported=False`. Never estimate or zero-fill missing observations.

## 5. Experiment-Level Dataset Schema (`mfc.schema`)
One row per verified experiment (`experiment_id`), validated by Pandera against `data/vocab/*.csv`:

| Column | Type | Nullable | Constraints / Vocab |
|---|---|---|---|
| `experiment_id` | `str` | No | Unique primary key |
| `paper_id` | `str` | No | Grouping key for paper-grouped CV |
| `doi` | `str` | Yes | Normalized lowercase DOI |
| `lab_group` | `str` | Yes | Grouping key for lab-grouped CV |
| `extractor` | `str` | No | Human or `llm:<model>` |
| `verification_status` | `str` | No | `data/vocab/verification_statuses.csv` (`approved` required for training) |
| `reactor_configuration` | `str` | Yes | `data/vocab/reactor_configurations.csv` |
| `substrate` | `str` | Yes | `data/vocab/substrates.csv` |
| `substrate_concentration` | `float` | Yes | `>= 0` |
| `substrate_concentration_unit` | `str` | Yes | Raw printed unit |
| `cod_raw` | `float` | Yes | `>= 0` |
| `cod_unit` | `str` | Yes | Raw printed unit |
| `anode_material` | `str` | Yes | `data/vocab/electrode_materials.csv` |
| `cathode_material` | `str` | Yes | `data/vocab/electrode_materials.csv` |
| `anode_area_raw` | `float` | Yes | `> 0` (error if `<= 0`) |
| `anode_area_unit` | `str` | Yes | Raw printed unit |
| `cathode_area_raw` | `float` | Yes | `> 0` (error if `<= 0`) |
| `cathode_area_unit` | `str` | Yes | Raw printed unit |
| `reactor_volume_raw` | `float` | Yes | `> 0` (error if `<= 0`) |
| `reactor_volume_unit` | `str` | Yes | Raw printed unit |
| `temperature_c` | `float` | Yes | `[0, 100]` |
| `ph` | `float` | Yes | `[0, 14]` |
| `conductivity_ms_cm` | `float` | Yes | `>= 0` |
| `external_resistance_ohm` | `float` | Yes | `>= 0` |
| `ocv_v` | `float` | Yes | `> 0` (plausible `[0.05, 1.5]` checked) |
| `internal_resistance_raw` | `float` | Yes | `> 0` (error if `<= 0`) |
| `internal_resistance_unit` | `str` | Yes | Raw printed unit |
| `pmax_raw` | `float` | Yes | `> 0` (plausible bounds emitted as **warnings**, not hard errors) |
| `pmax_unit` | `str` | Yes | Raw printed unit |
| `pmax_basis` | `str` | Yes | `data/vocab/pmax_bases.csv` |
| `pmax_measurement_method` | `str` | Yes | `data/vocab/pmax_measurement_methods.csv` |
| `coulombic_efficiency_pct` | `float` | Yes | `[0, 100]` (error outside) |
| `cod_removal_pct` | `float` | Yes | `[0, 100]` (error outside) |
| `figure_digitized_flag` | `bool` | Yes | True if any value digitized from figure |
