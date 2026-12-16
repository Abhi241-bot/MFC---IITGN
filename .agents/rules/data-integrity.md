---
trigger: always_on
---
- Never invent, estimate, or fill in missing literature values; leave missing fields blank/`null` with `reported=False`.
- Never generate synthetic experimental observations or use review papers as primary experimental data.
- For every extracted value, retain raw value, raw unit, `paper_id`, `DOI`, page number, table/figure identifier, exact supporting source text/quote, extraction method (reported, calculated, or figure-digitized), confidence, and verification status.
- Flag any unit ambiguity—especially power density normalization (anode area vs. cathode area vs. reactor volume)—and never mix bases or overwrite raw columns.
- Never merge rows from different papers unless verified as duplicates of one experiment.
- Flag suspicious or out-of-range values for human verification; never auto-correct or auto-approve extracted records.
- Respect API terms, publisher copyright, and access restrictions; never bypass paywalls and keep PDFs outside Git.
