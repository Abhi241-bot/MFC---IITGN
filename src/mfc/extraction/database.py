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
                existing = conn.execute(
                    "SELECT * FROM papers WHERE normalized_title = ?", (norm_title,)
                ).fetchone()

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
      AND p.screening_status != 'excluded'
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
