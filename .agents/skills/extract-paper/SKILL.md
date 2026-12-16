---
name: extract-paper
description: Extract MFC experiment rows from one paper into the project schema with full provenance and no invented values. Use when given a PDF, parsed document, or DOI to extract.
---
1. Read `docs/protocol.md` (schema section) and controlled vocabularies in `data/vocab/`.
2. Create one separate record for each reactor configuration or experimental condition in the paper.
3. For every field, record raw value, raw unit, `paper_id`, `DOI`, page number, table/figure identifier, and exact supporting source text.
4. Leave unreported fields `null`/blank (`reported=False`). Never estimate or fill in missing values.
5. Distinguish explicitly reported values, values calculated from reported measurements, and figure-digitized values (`figure_digitized_flag=True`).
6. Output raw extraction artifacts to `data/raw/` (or the provenance database) plus an ambiguity list for human verification. Do NOT write directly to `data/interim/` or `data/processed/`, and do NOT auto-approve records.
7. Done when every extracted value has complete source provenance and all unit/basis ambiguities are flagged for review.
