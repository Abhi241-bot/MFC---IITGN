"""SQLite provenance store and verified-only CSV/Parquet export."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ALLOWED_SCREENING_STATUSES = frozenset(
    {"identified", "duplicate", "screened", "excluded", "included"}
)
ALLOWED_VERIFICATION_STATUSES = frozenset(
    {"pending", "approved", "rejected", "needs_review"}
)
ALLOWED_EXTRACTION_METHODS = frozenset(
    {"reported", "calculated", "figure_digitized"}
)
ALLOWED_PDF_STATUSES = frozenset(
    {"pending", "downloaded", "no_legal_link", "restricted", "failed"}
)

VERIFIED_EXPORT_COLUMNS = [
    "experiment_id",
    "paper_id",
    "doi",
    "title",
    "publication_year",
    "journal",
    "lab_group",
    "experiment_label",
    "reactor_configuration",
    "substrate",
    "anode_material",
    "cathode_material",
    "pmax_basis",
    "pmax_measurement_method",
    "measurement_id",
    "parameter_name",
    "raw_value",
    "raw_numeric",
    "raw_unit",
    "harmonized_value",
    "harmonized_unit",
    "harmonization_justification",
    "reported",
    "extraction_method",
    "figure_digitized_flag",
    "page_number",
    "source_location",
    "table_or_figure_id",
    "source_text",
    "extractor",
    "extraction_confidence",
    "experiment_verification_status",
    "measurement_verification_status",
]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    doi TEXT UNIQUE,
    normalized_title TEXT NOT NULL,
    title TEXT NOT NULL,
    authors_json TEXT NOT NULL DEFAULT '[]',
    publication_year INTEGER,
    abstract TEXT,
    journal TEXT,
    publisher TEXT,
    landing_url TEXT,
    oa_pdf_url TEXT,
    is_open_access INTEGER,
    publication_type TEXT,
    source_apis_json TEXT NOT NULL DEFAULT '[]',
    screening_status TEXT NOT NULL DEFAULT 'identified'
        CHECK (screening_status IN ('identified', 'duplicate', 'screened', 'excluded', 'included')),
    exclusion_reason TEXT,
    pdf_status TEXT NOT NULL DEFAULT 'pending',
    pdf_local_path TEXT,
    pdf_source_url TEXT,
    raw_metadata_json TEXT,
    lab_group TEXT,
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers (doi);
CREATE INDEX IF NOT EXISTS idx_papers_norm_title ON papers (normalized_title);
CREATE INDEX IF NOT EXISTS idx_papers_screening_status ON papers (screening_status);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    experiment_label TEXT,
    reactor_configuration TEXT,
    substrate TEXT,
    anode_material TEXT,
    cathode_material TEXT,
    pmax_basis TEXT CHECK (
        pmax_basis IS NULL OR pmax_basis IN ('anode_area', 'cathode_area', 'reactor_volume')
    ),
    pmax_measurement_method TEXT,
    verification_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (verification_status IN ('pending', 'approved', 'rejected', 'needs_review')),
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_experiments_paper_id ON experiments (paper_id);
CREATE INDEX IF NOT EXISTS idx_experiments_verification ON experiments (verification_status);

CREATE TABLE IF NOT EXISTS measurements (
    measurement_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    parameter_name TEXT NOT NULL,
    raw_value TEXT,
    raw_numeric REAL,
    raw_unit TEXT,
    harmonized_value REAL,
    harmonized_unit TEXT,
    harmonization_justification TEXT,
    reported INTEGER NOT NULL DEFAULT 1 CHECK (reported IN (0, 1)),
    extraction_method TEXT NOT NULL
        CHECK (extraction_method IN ('reported', 'calculated', 'figure_digitized')),
    figure_digitized_flag INTEGER NOT NULL DEFAULT 0 CHECK (figure_digitized_flag IN (0, 1)),
    is_flagged INTEGER NOT NULL DEFAULT 0 CHECK (is_flagged IN (0, 1)),
    flag_reason TEXT,
    verification_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (verification_status IN ('pending', 'approved', 'rejected', 'needs_review'))
);

CREATE INDEX IF NOT EXISTS idx_measurements_experiment_id ON measurements (experiment_id);
CREATE INDEX IF NOT EXISTS idx_measurements_verification ON measurements (verification_status);

CREATE TABLE IF NOT EXISTS extraction_provenance (
    provenance_id TEXT PRIMARY KEY,
    measurement_id TEXT NOT NULL REFERENCES measurements(measurement_id) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    doi TEXT,
    page_number INTEGER,
    source_location TEXT,
    table_or_figure_id TEXT,
    source_text TEXT,
    extractor TEXT NOT NULL,
    extraction_confidence REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_provenance_measurement_id
    ON extraction_provenance (measurement_id);

CREATE TABLE IF NOT EXISTS verification_records (
    verification_id TEXT PRIMARY KEY,
    target_type TEXT NOT NULL CHECK (target_type IN ('paper', 'experiment', 'measurement')),
    target_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected', 'needs_review', 'edited')),
    previous_value TEXT,
    new_value TEXT,
    comment TEXT,
    reviewed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_verification_target
    ON verification_records (target_type, target_id);

CREATE TABLE IF NOT EXISTS digitized_figures (
    figure_record_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    figure_id TEXT NOT NULL,
    original_figure_path TEXT NOT NULL,
    page_number INTEGER,
    caption TEXT,
    figure_types_json TEXT NOT NULL DEFAULT '[]',
    x_axis_unit TEXT,
    y_axis_unit TEXT,
    axis_calibration_json TEXT NOT NULL DEFAULT '{}',
    digitized_points_json TEXT NOT NULL DEFAULT '[]',
    calculation_method TEXT NOT NULL DEFAULT 'manual_digitization',
    verification_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (verification_status IN ('pending', 'approved', 'rejected', 'needs_review')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_digitized_figures_paper_id
    ON digitized_figures (paper_id);

CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
    paper_id TEXT PRIMARY KEY REFERENCES papers(paper_id) ON DELETE CASCADE,
    last_stage TEXT NOT NULL,
    stage_status TEXT NOT NULL CHECK (stage_status IN ('completed', 'skipped', 'failed')),
    parsed_cache_path TEXT,
    error_message TEXT,
    updated_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class PaperRecord:
    """Discovered bibliographic metadata record."""

    title: str
    authors: tuple[str, ...] = ()
    doi: str | None = None
    year: int | None = None
    abstract: str | None = None
    journal: str | None = None
    publisher: str | None = None
    landing_url: str | None = None
    oa_pdf_url: str | None = None
    is_open_access: bool | None = None
    publication_type: str | None = None
    source_apis: tuple[str, ...] = ()
    raw_metadata: dict[str, Any] = field(default_factory=dict)


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(UTC).isoformat()


def normalize_doi(doi: str | None) -> str | None:
    """Normalize a DOI string to lowercase canonical form without URL prefixes."""
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower()
    return cleaned or None


def normalize_title(title: str | None) -> str:
    """Normalize a paper title for deterministic deduplication."""
    if not title:
        return ""
    text = unicodedata.normalize("NFKC", title)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_paper_id(doi: str | None, normalized_title: str, year: int | None = None) -> str:
    """Generate a deterministic primary key from normalized DOI or normalized title."""
    norm_doi = normalize_doi(doi)
    if norm_doi:
        return f"doi:{norm_doi}"
    seed = f"{normalized_title}|{year if year is not None else ''}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"title:{digest}"


@contextmanager
def connect_db(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys enabled and row factory configured."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database(db_path: Path) -> None:
    """Initialize SQLite tables for papers, experiments, measurements, provenance, and reviews."""
    with connect_db(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        _migrate_add_columns(conn)


# Columns added after the first schema version. Existing databases get them via ALTER TABLE
# (additive only: no existing data is changed).
_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("papers", "lab_group", "TEXT"),
    ("measurements", "harmonization_justification", "TEXT"),
)


def _migrate_add_columns(conn: sqlite3.Connection) -> None:
    """Add any missing later-version columns to an existing database."""
    for table, column, col_type in _ADDED_COLUMNS:
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


def set_paper_lab_group(
    db_path: Path,
    paper_id: str,
    lab_group: str | None,
    *,
    reviewer: str,
    comment: str | None = None,
) -> None:
    """Record a human-assigned `lab_group` (corresponding author + institution) for a paper.

    Lab groups are never inferred automatically; they are entered by a reviewer and every
    change is logged in `verification_records`.
    """
    value = (lab_group or "").strip() or None
    now = utc_now_iso()
    initialize_database(db_path)
    with connect_db(db_path) as conn:
        row = conn.execute(
            "SELECT lab_group FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown paper_id: {paper_id}")
        conn.execute(
            "UPDATE papers SET lab_group = ?, updated_at = ? WHERE paper_id = ?",
            (value, now, paper_id),
        )
        _log_verification(
            conn,
            target_type="paper",
            target_id=paper_id,
            reviewer=reviewer,
            decision="edited",
            previous_value=json.dumps({"lab_group": row["lab_group"]}, ensure_ascii=False),
            new_value=json.dumps({"lab_group": value}, ensure_ascii=False),
            comment=comment,
            reviewed_at=now,
        )


def _merge_json_list(existing_json: str | None, incoming: Sequence[str]) -> str:
    existing = json.loads(existing_json) if existing_json else []
    merged = sorted({item for item in [*existing, *incoming] if item})
    return json.dumps(merged, ensure_ascii=False)


def upsert_papers(db_path: Path, papers: Sequence[PaperRecord]) -> dict[str, int]:
    """Insert or backfill discovered papers without auto-including any record."""
    initialize_database(db_path)
    inserted = 0
    updated = 0
    now = utc_now_iso()

    with connect_db(db_path) as conn:
        for paper in papers:
            norm_doi = normalize_doi(paper.doi)
            norm_title = normalize_title(paper.title)
            if not norm_title:
                continue

            existing = None
            if norm_doi:
                existing = conn.execute(
                    "SELECT * FROM papers WHERE doi = ?", (norm_doi,)
                ).fetchone()
            if existing is None:
                # Title fallback must never merge two distinct DOIs or two different
                # publication years (e.g. conference vs journal version).
                for cand in conn.execute(
                    "SELECT * FROM papers WHERE normalized_title = ?", (norm_title,)
                ).fetchall():
                    cand_doi = cand["doi"]
                    cand_year = cand["publication_year"]
                    if norm_doi and cand_doi and norm_doi != cand_doi:
                        continue
                    if (
                        paper.year is not None
                        and cand_year is not None
                        and int(paper.year) != int(cand_year)
                    ):
                        continue
                    existing = cand
                    break

            if existing is None:
                paper_id = make_paper_id(norm_doi, norm_title, paper.year)
                oa_int = None if paper.is_open_access is None else int(paper.is_open_access)
                conn.execute(
                    """
                    INSERT INTO papers (
                        paper_id, doi, normalized_title, title, authors_json,
                        publication_year, abstract, journal, publisher, landing_url,
                        oa_pdf_url, is_open_access, publication_type, source_apis_json,
                        screening_status, raw_metadata_json, discovered_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'identified', ?, ?, ?)
                    """,
                    (
                        paper_id,
                        norm_doi,
                        norm_title,
                        paper.title.strip(),
                        json.dumps(list(paper.authors), ensure_ascii=False),
                        paper.year,
                        paper.abstract,
                        paper.journal,
                        paper.publisher,
                        paper.landing_url,
                        paper.oa_pdf_url,
                        oa_int,
                        paper.publication_type,
                        json.dumps(sorted(set(paper.source_apis)), ensure_ascii=False),
                        json.dumps(paper.raw_metadata, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                inserted += 1
            else:
                existing_authors = json.loads(existing["authors_json"] or "[]")
                merged_authors = existing_authors if existing_authors else list(paper.authors)
                merged_sources = _merge_json_list(existing["source_apis_json"], paper.source_apis)
                merged_oa = existing["is_open_access"]
                if merged_oa is None and paper.is_open_access is not None:
                    merged_oa = int(paper.is_open_access)
                elif paper.is_open_access is True:
                    merged_oa = 1

                merged_abstract = existing["abstract"] or paper.abstract
                if (
                    existing["abstract"]
                    and paper.abstract
                    and len(paper.abstract) > len(existing["abstract"])
                ):
                    merged_abstract = paper.abstract

                conn.execute(
                    """
                    UPDATE papers
                    SET doi = COALESCE(doi, ?),
                        authors_json = ?,
                        publication_year = COALESCE(publication_year, ?),
                        abstract = ?,
                        journal = COALESCE(journal, ?),
                        publisher = COALESCE(publisher, ?),
                        landing_url = COALESCE(landing_url, ?),
                        oa_pdf_url = COALESCE(oa_pdf_url, ?),
                        is_open_access = ?,
                        publication_type = COALESCE(publication_type, ?),
                        source_apis_json = ?,
                        updated_at = ?
                    WHERE paper_id = ?
                    """,
                    (
                        norm_doi,
                        json.dumps(merged_authors, ensure_ascii=False),
                        paper.year,
                        merged_abstract,
                        paper.journal,
                        paper.publisher,
                        paper.landing_url,
                        paper.oa_pdf_url,
                        merged_oa,
                        paper.publication_type,
                        merged_sources,
                        now,
                        existing["paper_id"],
                    ),
                )
                updated += 1

    return {"inserted": inserted, "updated": updated}


def list_papers(
    db_path: Path,
    screening_status: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch stored papers ordered by discovery time."""
    if not db_path.exists():
        return []
    query = "SELECT * FROM papers"
    params: list[Any] = []
    if screening_status is not None:
        if screening_status not in ALLOWED_SCREENING_STATUSES:
            raise ValueError(f"Unsupported screening_status: {screening_status}")
        query += " WHERE screening_status = ?"
        params.append(screening_status)
    query += " ORDER BY discovered_at ASC, paper_id ASC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    with connect_db(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["authors"] = json.loads(item.pop("authors_json") or "[]")
        item["source_apis"] = json.loads(item.pop("source_apis_json") or "[]")
        oa_val = item["is_open_access"]
        item["is_open_access"] = None if oa_val is None else bool(oa_val)
        results.append(item)
    return results


def update_paper_screening(
    db_path: Path,
    paper_id: str,
    screening_status: str,
    reviewer: str,
    exclusion_reason: str | None = None,
    comment: str | None = None,
) -> None:
    """Record a human screening decision on a paper and log it in verification_records."""
    if screening_status not in ALLOWED_SCREENING_STATUSES:
        raise ValueError(f"Invalid screening_status: {screening_status}")
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        existing = conn.execute(
            "SELECT screening_status FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if existing is None:
            raise KeyError(f"Unknown paper_id: {paper_id}")
        previous_status = existing["screening_status"]
        conn.execute(
            """
            UPDATE papers
            SET screening_status = ?, exclusion_reason = ?, updated_at = ?
            WHERE paper_id = ?
            """,
            (screening_status, exclusion_reason, now, paper_id),
        )
        decision = (
            "approved"
            if screening_status == "included"
            else ("rejected" if screening_status == "excluded" else "edited")
        )
        conn.execute(
            """
            INSERT INTO verification_records (
                verification_id, target_type, target_id, reviewer, decision,
                previous_value, new_value, comment, reviewed_at
            ) VALUES (?, 'paper', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                paper_id,
                reviewer,
                decision,
                previous_status,
                screening_status,
                comment,
                now,
            ),
        )


def update_paper_pdf_status(
    db_path: Path,
    paper_id: str,
    pdf_status: str,
    pdf_local_path: str | None = None,
    pdf_source_url: str | None = None,
) -> None:
    """Record legal PDF retrieval status, external local path, and source URL."""
    if pdf_status not in ALLOWED_PDF_STATUSES:
        raise ValueError(f"Invalid pdf_status: {pdf_status}")
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        existing = conn.execute(
            "SELECT paper_id FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if existing is None:
            raise KeyError(f"Unknown paper_id: {paper_id}")
        conn.execute(
            """
            UPDATE papers
            SET pdf_status = ?,
                pdf_local_path = COALESCE(?, pdf_local_path),
                pdf_source_url = COALESCE(?, pdf_source_url),
                updated_at = ?
            WHERE paper_id = ?
            """,
            (pdf_status, pdf_local_path, pdf_source_url, now, paper_id),
        )


def export_prisma_candidates(db_path: Path, output_csv: Path) -> int:
    """Export discovered papers to PRISMA CSV without overwriting human screening decisions."""
    existing_decisions: dict[str, tuple[str, str]] = {}
    if output_csv.exists():
        with output_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = (row.get("record_id") or "").strip()
                if rid:
                    existing_decisions[rid] = (
                        (row.get("status") or "identified").strip(),
                        (row.get("exclusion_reason") or "").strip(),
                    )

    papers = list_papers(db_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "record_id",
                "doi",
                "title",
                "year",
                "source",
                "status",
                "exclusion_reason",
            ],
        )
        writer.writeheader()
        for paper in papers:
            rid = paper["paper_id"]
            status, reason = existing_decisions.get(
                rid, (paper["screening_status"], paper["exclusion_reason"] or "")
            )
            writer.writerow(
                {
                    "record_id": rid,
                    "doi": paper["doi"] or "",
                    "title": paper["title"],
                    "year": "" if paper["publication_year"] is None else paper["publication_year"],
                    "source": ";".join(paper["source_apis"]),
                    "status": status,
                    "exclusion_reason": reason,
                }
            )
    return len(papers)


def export_verified_observations(
    db_path: Path,
    csv_path: Path | None = None,
    parquet_path: Path | None = None,
) -> pd.DataFrame:
    """Export ONLY human-approved experiments and measurements to CSV and/or Parquet."""
    initialize_database(db_path)
    sql = """
    SELECT
        e.experiment_id,
        e.paper_id,
        p.doi,
        p.title,
        p.publication_year,
        p.journal,
        p.lab_group,
        e.experiment_label,
        e.reactor_configuration,
        e.substrate,
        e.anode_material,
        e.cathode_material,
        e.pmax_basis,
        e.pmax_measurement_method,
        m.measurement_id,
        m.parameter_name,
        m.raw_value,
        m.raw_numeric,
        m.raw_unit,
        m.harmonized_value,
        m.harmonized_unit,
        m.harmonization_justification,
        m.reported,
        m.extraction_method,
        m.figure_digitized_flag,
        ep.page_number,
        ep.source_location,
        ep.table_or_figure_id,
        ep.source_text,
        ep.extractor,
        ep.extraction_confidence,
        e.verification_status AS experiment_verification_status,
        m.verification_status AS measurement_verification_status
    FROM experiments AS e
    JOIN papers AS p ON p.paper_id = e.paper_id
    JOIN measurements AS m ON m.experiment_id = e.experiment_id
    LEFT JOIN extraction_provenance AS ep ON ep.measurement_id = m.measurement_id
    WHERE e.verification_status = 'approved'
      AND m.verification_status = 'approved'
      AND p.screening_status = 'included'
      AND (p.publication_type IS NULL OR LOWER(p.publication_type) NOT LIKE '%review%')
    ORDER BY e.paper_id, e.experiment_id, m.parameter_name
    """
    with connect_db(db_path) as conn:
        rows = conn.execute(sql).fetchall()

    if rows:
        df = pd.DataFrame([dict(r) for r in rows], columns=VERIFIED_EXPORT_COLUMNS)
    else:
        df = pd.DataFrame(columns=VERIFIED_EXPORT_COLUMNS)

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
    if parquet_path is not None:
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)

    return df


def save_digitized_figure(
    db_path: Path,
    *,
    figure_record_id: str | None = None,
    paper_id: str,
    figure_id: str,
    original_figure_path: str,
    page_number: int | None = None,
    caption: str | None = None,
    figure_types: Sequence[str] = (),
    x_axis_unit: str | None = None,
    y_axis_unit: str | None = None,
    axis_calibration: dict[str, Any] | None = None,
    digitized_points: Sequence[dict[str, Any]] = (),
    calculation_method: str = "manual_digitization",
    verification_status: str = "pending",
) -> str:
    """Persist digitized figure metadata and points separately from raw text extractions."""
    if verification_status not in ALLOWED_VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification_status: {verification_status}")
    initialize_database(db_path)
    record_id = figure_record_id or str(uuid.uuid4())
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO digitized_figures (
                figure_record_id, paper_id, figure_id, original_figure_path,
                page_number, caption, figure_types_json, x_axis_unit, y_axis_unit,
                axis_calibration_json, digitized_points_json, calculation_method,
                verification_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(figure_record_id) DO UPDATE SET
                x_axis_unit = excluded.x_axis_unit,
                y_axis_unit = excluded.y_axis_unit,
                axis_calibration_json = excluded.axis_calibration_json,
                digitized_points_json = excluded.digitized_points_json,
                calculation_method = excluded.calculation_method,
                verification_status = excluded.verification_status,
                updated_at = excluded.updated_at
            """,
            (
                record_id,
                paper_id,
                figure_id,
                original_figure_path,
                page_number,
                caption,
                json.dumps(list(figure_types), ensure_ascii=False),
                x_axis_unit,
                y_axis_unit,
                json.dumps(axis_calibration or {}, ensure_ascii=False),
                json.dumps(list(digitized_points), ensure_ascii=False),
                calculation_method,
                verification_status,
                now,
                now,
            ),
        )
    return record_id


def list_digitized_figures(
    db_path: Path,
    paper_id: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored figure digitization records."""
    if not db_path.exists():
        return []
    sql = "SELECT * FROM digitized_figures"
    params: list[Any] = []
    if paper_id is not None:
        sql += " WHERE paper_id = ?"
        params.append(paper_id)
    sql += " ORDER BY page_number ASC, figure_id ASC"
    with connect_db(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["figure_types"] = json.loads(item.pop("figure_types_json") or "[]")
        item["axis_calibration"] = json.loads(item.pop("axis_calibration_json") or "{}")
        item["digitized_points"] = json.loads(item.pop("digitized_points_json") or "[]")
        out.append(item)
    return out


def save_extracted_experiments(
    db_path: Path,
    *,
    paper_id: str,
    doi: str | None,
    experiments: Sequence[dict[str, Any]],
    extractor: str,
) -> dict[str, int]:
    """Persist extracted experiment records, measurements, and provenance (never auto-approved).

    Records a human has already acted on (any entry in `verification_records`: approval,
    rejection, flag, or edit) are never overwritten by re-extraction; they are counted in
    `skipped_human_reviewed` instead.
    """
    initialize_database(db_path)
    now = utc_now_iso()
    exp_count = 0
    meas_count = 0
    prov_count = 0
    skipped = 0

    with connect_db(db_path) as conn:
        paper_row = conn.execute(
            "SELECT paper_id FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if paper_row is None:
            raise KeyError(f"Unknown paper_id: {paper_id}")

        reviewed_ids = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT target_id FROM verification_records "
                "WHERE target_type IN ('experiment', 'measurement')"
            )
        }

        for idx, exp in enumerate(experiments, start=1):
            exp_id = str(exp.get("experiment_id") or f"{paper_id}::exp_{idx}")
            # Never allow automated extraction to auto-approve
            exp_status = str(exp.get("verification_status") or "pending")
            if exp_status == "approved":
                exp_status = "pending"
            if exp_status not in ALLOWED_VERIFICATION_STATUSES:
                exp_status = "needs_review"

            pmax_basis = exp.get("pmax_basis")
            if pmax_basis not in {"anode_area", "cathode_area", "reactor_volume"}:
                pmax_basis = None

            if exp_id in reviewed_ids:
                skipped += 1
            else:
                _upsert_experiment_row(
                    conn, exp_id, paper_id, exp, pmax_basis, exp_status, now
                )
                exp_count += 1

            for param_name, field_data in (exp.get("measurements") or {}).items():
                meas_id = f"{exp_id}::{param_name}"
                if meas_id in reviewed_ids:
                    skipped += 1
                    continue
                meas_count += _upsert_measurement_row(
                    conn, meas_id, exp_id, paper_id, param_name, field_data
                )
                prov_count += _upsert_provenance_row(
                    conn, meas_id, paper_id, doi, field_data, extractor, now
                )

    return {
        "experiments": exp_count,
        "measurements": meas_count,
        "provenance": prov_count,
        "skipped_human_reviewed": skipped,
    }


def _upsert_experiment_row(
    conn: sqlite3.Connection,
    exp_id: str,
    paper_id: str,
    exp: dict[str, Any],
    pmax_basis: str | None,
    exp_status: str,
    now: str,
) -> None:
    """Insert or update one experiment row from extraction output."""
    conn.execute(
        """
        INSERT INTO experiments (
            experiment_id, paper_id, experiment_label, reactor_configuration,
            substrate, anode_material, cathode_material, pmax_basis,
            pmax_measurement_method, verification_status, notes,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(experiment_id) DO UPDATE SET
            experiment_label = excluded.experiment_label,
            reactor_configuration = excluded.reactor_configuration,
            substrate = excluded.substrate,
            anode_material = excluded.anode_material,
            cathode_material = excluded.cathode_material,
            pmax_basis = excluded.pmax_basis,
            pmax_measurement_method = excluded.pmax_measurement_method,
            verification_status = excluded.verification_status,
            notes = excluded.notes,
            updated_at = excluded.updated_at
        """,
        (
            exp_id,
            paper_id,
            exp.get("experiment_label"),
            exp.get("reactor_configuration"),
            exp.get("substrate"),
            exp.get("anode_material"),
            exp.get("cathode_material"),
            pmax_basis,
            exp.get("pmax_measurement_method"),
            exp_status,
            exp.get("notes"),
            now,
            now,
        ),
    )


def _upsert_measurement_row(
    conn: sqlite3.Connection,
    meas_id: str,
    exp_id: str,
    paper_id: str,
    param_name: str,
    field_data: dict[str, Any],
) -> int:
    """Insert or update one measurement row (never approved by extraction). Returns 1."""
    method = str(field_data.get("extraction_method") or "reported")
    if method not in ALLOWED_EXTRACTION_METHODS:
        method = "reported"
    m_status = str(field_data.get("verification_status") or "pending")
    if m_status == "approved":
        m_status = "pending"
    if m_status not in ALLOWED_VERIFICATION_STATUSES:
        m_status = "needs_review"

    reported = int(bool(field_data.get("reported", False)))
    fig_flag = int(method == "figure_digitized")
    is_flagged = int(bool(field_data.get("is_flagged", False)))
    raw_val = field_data.get("raw_value")
    raw_val_str = None if raw_val is None else str(raw_val)

    conn.execute(
        """
        INSERT INTO measurements (
            measurement_id, experiment_id, paper_id, parameter_name,
            raw_value, raw_numeric, raw_unit, harmonized_value, harmonized_unit,
            reported, extraction_method, figure_digitized_flag,
            is_flagged, flag_reason, verification_status, harmonization_justification
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(measurement_id) DO UPDATE SET
            raw_value = excluded.raw_value,
            raw_numeric = excluded.raw_numeric,
            raw_unit = excluded.raw_unit,
            harmonized_value = excluded.harmonized_value,
            harmonized_unit = excluded.harmonized_unit,
            reported = excluded.reported,
            extraction_method = excluded.extraction_method,
            figure_digitized_flag = excluded.figure_digitized_flag,
            is_flagged = excluded.is_flagged,
            flag_reason = excluded.flag_reason,
            verification_status = excluded.verification_status,
            harmonization_justification = excluded.harmonization_justification
        """,
        (
            meas_id,
            exp_id,
            paper_id,
            param_name,
            raw_val_str,
            field_data.get("raw_numeric"),
            field_data.get("raw_unit"),
            field_data.get("harmonized_value"),
            field_data.get("harmonized_unit"),
            reported,
            method,
            fig_flag,
            is_flagged,
            field_data.get("flag_reason"),
            m_status,
            field_data.get("harmonization_justification"),
        ),
    )
    return 1


def _upsert_provenance_row(
    conn: sqlite3.Connection,
    meas_id: str,
    paper_id: str,
    doi: str | None,
    field_data: dict[str, Any],
    extractor: str,
    now: str,
) -> int:
    """Insert or update the provenance row for one measurement. Returns 1."""
    prov_id = f"{meas_id}::prov"
    conn.execute(
        """
        INSERT INTO extraction_provenance (
            provenance_id, measurement_id, paper_id, doi, page_number,
            source_location, table_or_figure_id, source_text,
            extractor, extraction_confidence, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(provenance_id) DO UPDATE SET
            doi = excluded.doi,
            page_number = excluded.page_number,
            source_location = excluded.source_location,
            table_or_figure_id = excluded.table_or_figure_id,
            source_text = excluded.source_text,
            extractor = excluded.extractor,
            extraction_confidence = excluded.extraction_confidence
        """,
        (
            prov_id,
            meas_id,
            paper_id,
            doi,
            field_data.get("page_number"),
            field_data.get("source_location"),
            field_data.get("table_or_figure_id"),
            field_data.get("source_text"),
            extractor,
            field_data.get("extraction_confidence"),
            now,
        ),
    )
    return 1


def list_experiments(
    db_path: Path,
    paper_id: str | None = None,
    verification_status: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch stored experiments with their measurements and provenance records."""
    if not db_path.exists():
        return []
    sql = "SELECT * FROM experiments"
    conditions: list[str] = []
    params: list[Any] = []
    if paper_id is not None:
        conditions.append("paper_id = ?")
        params.append(paper_id)
    if verification_status is not None:
        if verification_status not in ALLOWED_VERIFICATION_STATUSES:
            raise ValueError(f"Invalid verification_status: {verification_status}")
        conditions.append("verification_status = ?")
        params.append(verification_status)
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY paper_id ASC, experiment_id ASC"

    with connect_db(db_path) as conn:
        exp_rows = conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for exp in exp_rows:
            exp_dict = dict(exp)
            meas_rows = conn.execute(
                """
                SELECT m.*, ep.doi, ep.page_number, ep.source_location,
                       ep.table_or_figure_id, ep.source_text, ep.extractor,
                       ep.extraction_confidence
                FROM measurements AS m
                LEFT JOIN extraction_provenance AS ep ON ep.measurement_id = m.measurement_id
                WHERE m.experiment_id = ?
                ORDER BY m.parameter_name ASC
                """,
                (exp_dict["experiment_id"],),
            ).fetchall()
            exp_dict["measurements"] = [dict(m) for m in meas_rows]
            results.append(exp_dict)
    return results


def apply_validation_flags(
    db_path: Path,
    validated_experiments: Sequence[dict[str, Any]],
) -> dict[str, int]:
    """Persist validation flags without ever overwriting raw values or auto-approving."""
    initialize_database(db_path)
    now = utc_now_iso()
    flagged_experiments = 0
    flagged_measurements = 0

    with connect_db(db_path) as conn:
        for exp in validated_experiments:
            exp_id = str(exp["experiment_id"])
            exp_flagged = bool(exp.get("is_flagged", False))
            exp_issues = exp.get("validation_issues") or []
            if exp_flagged:
                flagged_experiments += 1
                existing_exp = conn.execute(
                    "SELECT verification_status, notes FROM experiments WHERE experiment_id = ?",
                    (exp_id,),
                ).fetchone()
                if existing_exp is not None:
                    cur_status = existing_exp["verification_status"]
                    new_status = "needs_review" if cur_status == "pending" else cur_status
                    issue_summary = "; ".join(
                        str(i.get("message") or i) for i in exp_issues
                    )
                    prev_notes = existing_exp["notes"] or ""
                    combined_notes = (
                        f"{prev_notes} | Validator: {issue_summary}".strip(" |")
                        if issue_summary and issue_summary not in prev_notes
                        else (prev_notes or None)
                    )
                    conn.execute(
                        """
                        UPDATE experiments
                        SET verification_status = ?, notes = ?, updated_at = ?
                        WHERE experiment_id = ?
                        """,
                        (new_status, combined_notes, now, exp_id),
                    )

            measurements = exp.get("measurements")
            meas_items = (
                list(measurements.items())
                if isinstance(measurements, dict)
                else [(m["parameter_name"], m) for m in (measurements or [])]
            )
            for param_name, mdata in meas_items:
                if not mdata.get("is_flagged"):
                    continue
                meas_id = str(mdata.get("measurement_id") or f"{exp_id}::{param_name}")
                existing_m = conn.execute(
                    "SELECT verification_status FROM measurements WHERE measurement_id = ?",
                    (meas_id,),
                ).fetchone()
                if existing_m is None:
                    continue
                cur_m_status = existing_m["verification_status"]
                new_m_status = "needs_review" if cur_m_status == "pending" else cur_m_status
                conn.execute(
                    """
                    UPDATE measurements
                    SET is_flagged = 1,
                        flag_reason = ?,
                        verification_status = ?
                    WHERE measurement_id = ?
                    """,
                    (mdata.get("flag_reason"), new_m_status, meas_id),
                )
                flagged_measurements += 1

    return {
        "flagged_experiments": flagged_experiments,
        "flagged_measurements": flagged_measurements,
    }


_UNSET = object()


def _log_verification(
    conn: sqlite3.Connection,
    *,
    target_type: str,
    target_id: str,
    reviewer: str,
    decision: str,
    previous_value: str | None,
    new_value: str | None,
    comment: str | None,
    reviewed_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO verification_records (
            verification_id, target_type, target_id, reviewer, decision,
            previous_value, new_value, comment, reviewed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid.uuid4()),
            target_type,
            target_id,
            reviewer,
            decision,
            previous_value,
            new_value,
            comment,
            reviewed_at,
        ),
    )


def review_experiment(
    db_path: Path,
    experiment_id: str,
    decision: str,
    reviewer: str,
    comment: str | None = None,
) -> None:
    """Approve, reject, or flag an extracted experiment and log audit trail."""
    if decision not in ALLOWED_VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification decision: {decision}")
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        existing = conn.execute(
            "SELECT verification_status FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        if existing is None:
            raise KeyError(f"Unknown experiment_id: {experiment_id}")
        prev = existing["verification_status"]
        conn.execute(
            """
            UPDATE experiments
            SET verification_status = ?, updated_at = ?
            WHERE experiment_id = ?
            """,
            (decision, now, experiment_id),
        )
        _log_verification(
            conn,
            target_type="experiment",
            target_id=experiment_id,
            reviewer=reviewer,
            decision=decision,
            previous_value=prev,
            new_value=decision,
            comment=comment,
            reviewed_at=now,
        )


def review_measurement(
    db_path: Path,
    measurement_id: str,
    decision: str,
    reviewer: str,
    comment: str | None = None,
    clear_flag: bool = False,
) -> None:
    """Approve, reject, or flag an extracted measurement and log audit trail."""
    if decision not in ALLOWED_VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification decision: {decision}")
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        existing = conn.execute(
            "SELECT verification_status, is_flagged FROM measurements WHERE measurement_id = ?",
            (measurement_id,),
        ).fetchone()
        if existing is None:
            raise KeyError(f"Unknown measurement_id: {measurement_id}")
        prev = existing["verification_status"]
        new_flagged = 0 if (clear_flag or decision == "approved") else existing["is_flagged"]
        conn.execute(
            """
            UPDATE measurements
            SET verification_status = ?, is_flagged = ?
            WHERE measurement_id = ?
            """,
            (decision, new_flagged, measurement_id),
        )
        _log_verification(
            conn,
            target_type="measurement",
            target_id=measurement_id,
            reviewer=reviewer,
            decision=decision,
            previous_value=prev,
            new_value=decision,
            comment=comment,
            reviewed_at=now,
        )


def edit_measurement_value(
    db_path: Path,
    measurement_id: str,
    *,
    reviewer: str,
    raw_value: Any = _UNSET,
    raw_numeric: Any = _UNSET,
    raw_unit: Any = _UNSET,
    harmonized_value: Any = _UNSET,
    harmonized_unit: Any = _UNSET,
    reported: Any = _UNSET,
    comment: str | None = None,
) -> None:
    """Edit a measurement with full before/after audit logging; requires explicit re-approval."""
    now = utc_now_iso()
    initialize_database(db_path)
    with connect_db(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM measurements WHERE measurement_id = ?", (measurement_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown measurement_id: {measurement_id}")

        prev_snapshot = {
            "raw_value": row["raw_value"],
            "raw_numeric": row["raw_numeric"],
            "raw_unit": row["raw_unit"],
            "harmonized_value": row["harmonized_value"],
            "harmonized_unit": row["harmonized_unit"],
            "reported": bool(row["reported"]),
            "verification_status": row["verification_status"],
        }

        new_raw_val = (
            row["raw_value"]
            if raw_value is _UNSET
            else (None if raw_value is None else str(raw_value))
        )
        new_raw_num = row["raw_numeric"] if raw_numeric is _UNSET else raw_numeric
        new_raw_unit = row["raw_unit"] if raw_unit is _UNSET else raw_unit
        new_harm_val = row["harmonized_value"] if harmonized_value is _UNSET else harmonized_value
        new_harm_unit = row["harmonized_unit"] if harmonized_unit is _UNSET else harmonized_unit
        new_justification = row["harmonization_justification"]
        new_reported = row["reported"] if reported is _UNSET else int(bool(reported))

        # A raw edit invalidates any earlier harmonized value (it was derived from the old raw
        # value). Clear it unless the reviewer explicitly supplies a new one in this edit.
        raw_changed = (
            new_raw_val != row["raw_value"]
            or new_raw_num != row["raw_numeric"]
            or new_raw_unit != row["raw_unit"]
        )
        if raw_changed and harmonized_value is _UNSET:
            new_harm_val = None
            new_justification = None
            if harmonized_unit is _UNSET:
                new_harm_unit = None

        conn.execute(
            """
            UPDATE measurements
            SET raw_value = ?,
                raw_numeric = ?,
                raw_unit = ?,
                harmonized_value = ?,
                harmonized_unit = ?,
                harmonization_justification = ?,
                reported = ?,
                verification_status = 'pending'
            WHERE measurement_id = ?
            """,
            (
                new_raw_val,
                new_raw_num,
                new_raw_unit,
                new_harm_val,
                new_harm_unit,
                new_justification,
                new_reported,
                measurement_id,
            ),
        )
        new_snapshot = {
            "raw_value": new_raw_val,
            "raw_numeric": new_raw_num,
            "raw_unit": new_raw_unit,
            "harmonized_value": new_harm_val,
            "harmonized_unit": new_harm_unit,
            "reported": bool(new_reported),
            "verification_status": "pending",
        }
        _log_verification(
            conn,
            target_type="measurement",
            target_id=measurement_id,
            reviewer=reviewer,
            decision="edited",
            previous_value=json.dumps(prev_snapshot, ensure_ascii=False),
            new_value=json.dumps(new_snapshot, ensure_ascii=False),
            comment=comment,
            reviewed_at=now,
        )


def edit_experiment_metadata(
    db_path: Path,
    experiment_id: str,
    *,
    reviewer: str,
    experiment_label: Any = _UNSET,
    reactor_configuration: Any = _UNSET,
    substrate: Any = _UNSET,
    anode_material: Any = _UNSET,
    cathode_material: Any = _UNSET,
    pmax_basis: Any = _UNSET,
    pmax_measurement_method: Any = _UNSET,
    comment: str | None = None,
) -> None:
    """Edit experiment-level metadata with audit logging; requires explicit re-approval."""
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown experiment_id: {experiment_id}")

        prev_snapshot = {
            "experiment_label": row["experiment_label"],
            "reactor_configuration": row["reactor_configuration"],
            "substrate": row["substrate"],
            "anode_material": row["anode_material"],
            "cathode_material": row["cathode_material"],
            "pmax_basis": row["pmax_basis"],
            "pmax_measurement_method": row["pmax_measurement_method"],
        }

        new_basis = row["pmax_basis"] if pmax_basis is _UNSET else pmax_basis
        if new_basis not in (None, "anode_area", "cathode_area", "reactor_volume"):
            raise ValueError(f"Invalid pmax_basis: {new_basis}")

        new_snapshot = {
            "experiment_label": (
                row["experiment_label"] if experiment_label is _UNSET else experiment_label
            ),
            "reactor_configuration": (
                row["reactor_configuration"]
                if reactor_configuration is _UNSET
                else reactor_configuration
            ),
            "substrate": row["substrate"] if substrate is _UNSET else substrate,
            "anode_material": row["anode_material"] if anode_material is _UNSET else anode_material,
            "cathode_material": (
                row["cathode_material"] if cathode_material is _UNSET else cathode_material
            ),
            "pmax_basis": new_basis,
            "pmax_measurement_method": (
                row["pmax_measurement_method"]
                if pmax_measurement_method is _UNSET
                else pmax_measurement_method
            ),
        }

        # Like measurement edits, any metadata edit (e.g. a changed pmax_basis) voids a
        # previous approval: the edited record needs explicit re-approval before export.
        prev_snapshot["verification_status"] = row["verification_status"]
        new_snapshot["verification_status"] = "pending"
        conn.execute(
            """
            UPDATE experiments
            SET experiment_label = ?,
                reactor_configuration = ?,
                substrate = ?,
                anode_material = ?,
                cathode_material = ?,
                pmax_basis = ?,
                pmax_measurement_method = ?,
                verification_status = 'pending',
                updated_at = ?
            WHERE experiment_id = ?
            """,
            (
                new_snapshot["experiment_label"],
                new_snapshot["reactor_configuration"],
                new_snapshot["substrate"],
                new_snapshot["anode_material"],
                new_snapshot["cathode_material"],
                new_snapshot["pmax_basis"],
                new_snapshot["pmax_measurement_method"],
                now,
                experiment_id,
            ),
        )
        _log_verification(
            conn,
            target_type="experiment",
            target_id=experiment_id,
            reviewer=reviewer,
            decision="edited",
            previous_value=json.dumps(prev_snapshot, ensure_ascii=False),
            new_value=json.dumps(new_snapshot, ensure_ascii=False),
            comment=comment,
            reviewed_at=now,
        )


def list_unresolved_issues(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Return all unresolved screening, PDF retrieval, extraction, and figure review items."""
    if not db_path.exists():
        return {"papers": [], "experiments": [], "measurements": [], "digitized_figures": []}

    with connect_db(db_path) as conn:
        papers = [
            dict(r)
            for r in conn.execute(
                """
                SELECT paper_id, doi, title, screening_status, pdf_status, pdf_source_url
                FROM papers
                WHERE screening_status = 'identified'
                   OR (screening_status != 'excluded' AND pdf_status != 'downloaded')
                ORDER BY discovered_at ASC
                """
            ).fetchall()
        ]
        experiments = [
            dict(r)
            for r in conn.execute(
                """
                SELECT e.experiment_id, e.paper_id, p.title, e.experiment_label,
                       e.pmax_basis, e.verification_status, e.notes
                FROM experiments AS e
                JOIN papers AS p ON p.paper_id = e.paper_id
                WHERE e.verification_status IN ('pending', 'needs_review')
                ORDER BY e.paper_id ASC, e.experiment_id ASC
                """
            ).fetchall()
        ]
        measurements = [
            dict(r)
            for r in conn.execute(
                """
                SELECT m.measurement_id, m.experiment_id, m.paper_id, m.parameter_name,
                       m.raw_value, m.raw_unit, m.reported, m.extraction_method,
                       m.is_flagged, m.flag_reason, m.verification_status,
                       ep.page_number, ep.table_or_figure_id, ep.source_text
                FROM measurements AS m
                LEFT JOIN extraction_provenance AS ep ON ep.measurement_id = m.measurement_id
                WHERE m.is_flagged = 1
                   OR (m.reported = 1 AND m.verification_status IN ('pending', 'needs_review'))
                ORDER BY m.paper_id ASC, m.experiment_id ASC, m.parameter_name ASC
                """
            ).fetchall()
        ]
        figures = [
            dict(r)
            for r in conn.execute(
                """
                SELECT figure_record_id, paper_id, figure_id, page_number,
                       verification_status, original_figure_path
                FROM digitized_figures
                WHERE verification_status IN ('pending', 'needs_review')
                ORDER BY paper_id ASC, page_number ASC
                """
            ).fetchall()
        ]

    return {
        "papers": papers,
        "experiments": experiments,
        "measurements": measurements,
        "digitized_figures": figures,
    }


def list_verification_records(db_path: Path, limit: int = 100) -> list[dict[str, Any]]:
    """Return recent verification and edit audit entries."""
    if not db_path.exists():
        return []
    with connect_db(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM verification_records
            ORDER BY reviewed_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_pipeline_overview(db_path: Path) -> dict[str, Any]:
    """Compute counts across papers, experiments, measurements, and digitized figures."""
    if not db_path.exists():
        return {
            "total_papers": 0,
            "screening_counts": {},
            "pdf_counts": {},
            "experiment_counts": {},
            "measurement_counts": {},
            "flagged_measurements": 0,
            "digitized_figures": 0,
        }

    with connect_db(db_path) as conn:
        total_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        screening_counts = dict(
            conn.execute(
                "SELECT screening_status, COUNT(*) FROM papers GROUP BY screening_status"
            ).fetchall()
        )
        pdf_counts = dict(
            conn.execute(
                "SELECT pdf_status, COUNT(*) FROM papers GROUP BY pdf_status"
            ).fetchall()
        )
        exp_counts = dict(
            conn.execute(
                "SELECT verification_status, COUNT(*) FROM experiments GROUP BY verification_status"
            ).fetchall()
        )
        meas_counts = dict(
            conn.execute(
                "SELECT verification_status, COUNT(*) FROM measurements "
                "GROUP BY verification_status"
            ).fetchall()
        )
        flagged_meas = conn.execute(
            "SELECT COUNT(*) FROM measurements WHERE is_flagged = 1"
        ).fetchone()[0]
        digitized_figs = conn.execute("SELECT COUNT(*) FROM digitized_figures").fetchone()[0]

    return {
        "total_papers": int(total_papers),
        "screening_counts": screening_counts,
        "pdf_counts": pdf_counts,
        "experiment_counts": exp_counts,
        "measurement_counts": meas_counts,
        "flagged_measurements": int(flagged_meas),
        "digitized_figures": int(digitized_figs),
    }


def upsert_checkpoint(
    db_path: Path,
    *,
    paper_id: str,
    last_stage: str,
    stage_status: str,
    parsed_cache_path: str | None = None,
    error_message: str | None = None,
) -> None:
    """Persist per-paper pipeline stage checkpoint for resume and incremental runs."""
    if stage_status not in {"completed", "skipped", "failed"}:
        raise ValueError(f"Invalid stage_status: {stage_status}")
    initialize_database(db_path)
    now = utc_now_iso()
    with connect_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO pipeline_checkpoints (
                paper_id, last_stage, stage_status, parsed_cache_path, error_message, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                last_stage = excluded.last_stage,
                stage_status = excluded.stage_status,
                parsed_cache_path = COALESCE(excluded.parsed_cache_path, parsed_cache_path),
                error_message = excluded.error_message,
                updated_at = excluded.updated_at
            """,
            (paper_id, last_stage, stage_status, parsed_cache_path, error_message, now),
        )


def get_checkpoint(db_path: Path, paper_id: str) -> dict[str, Any] | None:
    """Return the pipeline checkpoint row for one paper, if any."""
    if not db_path.exists():
        return None
    with connect_db(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM pipeline_checkpoints WHERE paper_id = ?", (paper_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def list_checkpoints(db_path: Path) -> list[dict[str, Any]]:
    """Return all pipeline checkpoint rows."""
    if not db_path.exists():
        return []
    with connect_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM pipeline_checkpoints ORDER BY updated_at ASC"
        ).fetchall()
    return [dict(r) for r in rows]
