---
name: screen-papers
description: Merge, deduplicate, and format academic search exports or discovered metadata into the PRISMA screening log without auto-including papers by title.
---
1. Read `docs/protocol.md` and inspect candidate metadata in `data/raw/search/` or the discovery SQLite table.
2. Deduplicate records deterministically by normalized DOI first, then normalized title + year.
3. Write or update `docs/prisma_log.csv` with columns: `record_id, doi, title, year, source, status, exclusion_reason`.
4. Do NOT classify any paper as `included` based solely on its title or automated rules; leave screening decisions for human review (and dual-screener Cohen's kappa check).
5. Done when PRISMA counts reconcile (`identified - duplicates = screened`) and all duplicates/exclusions use the protocol vocabulary.
