# Verification of the readable extraction export — 2026-12-18

**Artifact reviewed:** `data/interim/review/mfc_extractions_readable_UNVERIFIED.xlsx` (sheets README, Papers, Experiments, Evidence; generated 2026-12-18T11:29:43Z)
**Source of truth:** `data/interim/mfc_literature.sqlite` (opened read-only, `mode=ro`)
**Method:** I wrote my own scripts and did not reuse `src/mfc/extraction/readable_export.py`. They query the DB directly and read the workbook with openpyxl. Scripts are in the session scratchpad (`verify.py`, `spot.py`).
**Reviewer:** independent read-only agent. Nothing in the DB, the workbook or the repo source was modified.

## Summary verdict: **PASS WITH ISSUES**

The workbook is a faithful copy of the database. I found **0 export bugs**: no cell mismatches in 540 evidence rows × 16 fields, 30 experiment rows × 27 fields, or 20 paper rows. Unicode and whitespace are preserved byte-for-byte. Regenerating the export gives identical data. The "issues" are about readability (minor) and the quality of the underlying extractions (for human review). They are not defects in the export.

## Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Counts and ID coverage | **PASS** | Papers 20 = 20 distinct `experiments.paper_id`. Experiments 30 = 30. Evidence 540 = 540. Every experiment_id, measurement_id and paper_id appears exactly once. No duplicates, missing IDs or extras. |
| 2 | Evidence, cell by cell (540 rows, matched by measurement_id) | **PASS** | 0 mismatches across raw_value, raw_unit, reported, extraction_method, figure-digitized, page_number, source_location, table_or_figure_id, source_text, extractor, extraction_confidence, flagged, flag_reason, verification_status, experiment_id and DOI. Yes/No maps correctly from 0/1. Raw values are stored as text, never coerced to numbers. Non-ASCII characters are preserved exactly: U+2212 minus (1), U+2013 en dash (2), U+00B1 ± (8), U+00B0 ° (9), U+03A9 Ω (9), U+2126 Ω OHM SIGN (1), U+03BC μ (1). The Experiment label also matches. The DOI in the provenance table equals `papers.doi` on every row. |
| 3 | Experiments sheet | **PASS** | 0 mismatches on label, reactor_configuration, substrate, anode, cathode, pmax_basis, pmax_measurement_method, verification_status, notes and title. All 18 parameter columns equal `raw_value + ' ' + raw_unit` (raw_value alone when the unit is null, blank when the value is null). The 4 experiment-level fields that share a name with a measurement each get a separate "(extracted value)" column, so nothing is overwritten. Pmax basis is column I and Max power density is column J (adjacent). No harmonized columns are exported. |
| 4 | Papers sheet | **PASS** | I derived each short name myself from the first author's surname in `authors_json` plus `publication_year`. All 20 match and there are no collisions. Title, Authors, Year, Journal, DOI and paper_id all match. # experiments, # values reported, # flagged values and # needs_review all match the DB (all counted at measurement level). Every DOI hyperlink is `https://doi.org/<doi>`. Paper # runs 1–20 in alphabetical order. Paper # and Short name agree with the Papers sheet on all 570 Experiments and Evidence rows. |
| 5a | README says UNVERIFIED / not for training | **PASS** | A1: "UNVERIFIED LLM EXTRACTIONS — NOT HUMAN-APPROVED — DO NOT USE FOR TRAINING". The README counts (184 reported, 99 flagged, 99 needs_review, 441 pending, 0 approved) match the DB. |
| 5b | Location and .gitignore | **PASS** | The file is under `data/interim/review/`, not `data/processed`. `git check-ignore` shows `.gitignore:42:data/interim/review/`. Git tracks no files in that folder. |
| 5c | Pmax bases not merged or converted | **PASS** (with data exceptions, listed below) | No harmonized value appears in any sheet. Raw Pmax units match their stated basis: area units (mW m-2, mW/m2, W/m2, mW cm-2, μW cm-2, W m−2) for anode_area/cathode_area, and volume units (Wm-3, W m-3) for reactor_volume. No unit contradicts its basis. Exceptions: 9 experiments have a null basis and a null Pmax. 2 experiments have basis = anode_area but a null Pmax (see E5). |
| 5d | DB unchanged | **PASS** | Before and after: size 995328 bytes, mtime 1797507643, SHA-256 `6efd3a72…4c4eea`. All identical. |
| 6 | Regeneration is deterministic | **PASS** | `python -m mfc.extraction.readable_export --output <scratchpad>/regen.xlsx` exited 0. Papers, Experiments and Evidence are identical cell for cell, and the hyperlinks are identical. The only README difference is the timestamp (row 3). |
| 7 | Source spot-check (15 reported values, `random.seed(42)`) | **PASS WITH ISSUES** | 14/15 source_text strings appear verbatim, after normalization, on the stated page of the parsed paper. 1/15 is a near-verbatim paraphrase. raw_value appears in source_text for 12/15; the other 3 are LLM-composed ranges or labels. See E1–E3. |
| 8 | Readability | **PASS** (minor suggestions) | Papers are identified by "Surname Year" plus the full title. Experiments carry a readable label. DOIs are clickable. Some headers could be clearer (see below). |

## Export bugs (workbook vs DB)

**None found.** I found no cell where the workbook differs from the database.

Minor presentation notes (not bugs):
- **R1.** `# needs_review` on the Papers sheet counts *measurements*. Meanwhile, every experiment's `Experiment status` is needs_review (for example, Feng 2013 has 3 experiments and the sheet shows `# needs_review` = 9). A header like `# values needs_review` would remove the ambiguity.
- **R2.** The Evidence headers mix raw DB names (`raw_value`, `page_number`, `table_or_figure_id`, `extraction_confidence`) with readable ones (`Parameter`, `figure-digitized`, `flagged`). This is acceptable for an audit sheet, but naming is inconsistent.
- **R3.** `Pmax basis` shows codes (`anode_area`, `cathode_area`, `reactor_volume`) and is blank for 9 experiments. Showing readable labels (e.g. "per anode area") would help, but the raw code is the faithful value.
- **R4.** The Evidence sheet has 356 rows that were not reported, with every field empty. A researcher may want to filter `reported = Yes` (184 rows).
- **R5.** Each Experiments row repeats the full paper Title, which makes the rows wide. Short name is enough there.

## Extraction-quality issues for human review (DB vs paper)

None of these were corrected. They are listed for the human verifier.

- **E1 — `doi:10.1007/s00253-010-2440-7::exp_1::ocv` (Timmers 2010), value `-369±97 mV`, not flagged.** The paper text (p. 6) reads "high anode potential (−221±275 mV) compared to open cell potential (−369±97 mV)". This looks like an *anode electrode potential at open circuit* (vs. a reference electrode), not a cell OCV. A negative OCV is physically suspicious for a cell voltage. Also note the stored value uses ASCII '-' while the source uses U+2212 '−'.
- **E2 — `doi:10.1038/s41598-018-19617-2::exp_1` (Khan 2018), not flagged.** Two conditions (before and after the TiO2 cathode modification) were merged into one experiment as ranges: `maximum_power_density = "54.88 to 70.39" mW/m2` and `ocv = "0.3514 to 0.3979" V`. The paper reports two separate values. The LLM's own note says the anode-area basis is ambiguous, yet `pmax_basis = anode_area` and `is_flagged = 0`. These should probably be split into 2 experiments, and the basis needs verification.
- **E3 — `doi:10.1007/s00253-010-2440-7::exp_1::ph` (Timmers 2010), value `5.2-7.3`.** The source says "varied from 5.2 and 7.3". This is a composed range (acceptable, but not verbatim). In the same experiment, `reactor_configuration = "Plant microbial fuel cell (P-MFC)"` is an LLM label that does not appear in the cited source_text.
- **E4 — `doi:10.1128/aem.70.9.5373-5382.2004::exp_1::substrate` (Rabaey 2004).** The source_text is not verbatim. It reads "liter 1 day 1", but the PDF text has lost superscript minus signs (`liter\x021 day\x021` = liter⁻¹ day⁻¹). The meaning is preserved, but a reviewer should confirm.
- **E5 — Basis without a value.** `doi:10.1038/s41467-017-01084-4::exp_2` and `doi:10.1038/s41467-021-21709-z::exp_1` have `pmax_basis = anode_area` but a null Pmax. The notes for the second say "Maximum current density reported, not maximum power density". A basis with no value has no supporting evidence and should be cleared or justified.
- **E6 — Physically suspicious Pmax magnitudes (already flagged, verify against the PDFs).**
  - Hemdan 2023 (`doi:10.1038/s41598-023-27795-x`): 256.4 and 91.5 **mW cm-2**, which is about 2564 and 915 W/m². The values are verbatim in the paper ("256.4 mW cm−2"), so this is likely a unit typo in the paper itself.
  - Zhang 2024 (`doi:10.1038/s41467-024-52498-w`): 13.1 and 10.2 mW cm-2 (about 131 and 102 W/m²).
  - Biophotovoltaic system (`doi:10.1038/s41467-017-01084-4::exp_1`): 0.38 mW m-2. Only the light value was kept (the dark value was 0.22). A reviewer should also check whether a BPV system is in scope as an MFC.
- **E7 — Pmax missing for 9 experiments** (basis also null): `10.1016/j.biortech.2010.01.122` exp_1–4 (Pinto 2010, which appears to be a modelling paper with "Table 3" parameters such as T = 298.15 K; check whether these are modelled rather than experimental values), `10.1038/am.2014.1`, `10.1038/srep25571`, `10.1128/mbio.00105-13` exp_1–2, and `10.1186/1471-2180-10-98`.
- **E8 — 8 reported values have a null `extraction_confidence`.** This is a provenance gap (confidence is metadata only, but its absence is inconsistent).
- **E9 — Harmonized values exist in the DB for 50 measurements** (e.g. `srep16596` 167 μW cm-2 → 1.67 W m-2, which is arithmetically correct). These are correctly *not* exported. When the export is reviewed, remember that the DB still holds them.

## Spot-check sample (seed 42; 15 of 184 reported)

| measurement_id | verbatim on stated page | raw_value in source_text |
|---|---|---|
| srep26514::exp_1::ph | yes (p2) | yes |
| am.2014.1::exp_1::anode_material | yes (p2) | yes |
| s00253-010-2440-7::exp_1::ocv | yes (p6) | yes (after minus normalization) — see E1 |
| s41598-018-19617-2::exp_1::ocv | yes (p10) | **no** (range composed) — E2 |
| s41467-021-21709-z::exp_1::reactor_configuration | yes (p6) | yes |
| s41467-019-08484-8::exp_1::temperature | yes (p8) | yes |
| am.2014.1::exp_1::reactor_configuration | yes (p2) | yes |
| biortech.2010.01.122::exp_4::temperature | yes (p6) | yes |
| aem.70.9.5373-5382.2004::exp_1::substrate | **no** (77% shingle overlap) — E4 | yes |
| srep17373::exp_1::substrate_concentration | yes (p6) | yes |
| biortech.2010.01.122::exp_3::temperature | yes (p6) | yes |
| srep25571::exp_1::substrate_concentration | yes (p7) | yes |
| s41598-023-27795-x::exp_2::reactor_configuration | yes (p2) | yes |
| s00253-010-2440-7::exp_1::reactor_configuration | yes (p2) | **no** (LLM label) — E3 |
| s00253-010-2440-7::exp_1::ph | yes (p5) | **no** (range composed) — E3 |

Note on the sample: `srep17373::exp_1::substrate_concentration = 10.8 g/L` is taken from text that describes the *influent COD* ("influent COD … was 10.8 ± 0.3 g/L"). The same number is also stored as `cod`, so it may be double-counted as substrate concentration (it is already flagged).

## Follow-up (2026-12-18)
- R1 resolved: the Papers sheet column has been renamed `# values needs_review`, and the workbook has been regenerated.
