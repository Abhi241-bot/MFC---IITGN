"""Human-readable Excel export of ALL extracted (unverified) MFC literature data.

This module reads the extraction SQLite store strictly READ-ONLY and writes a
review workbook with one sheet per level of detail (papers, experiments, evidence).
It never converts, rounds, or fills values: every raw value and unit is shown exactly
as stored. The workbook is a reading aid for human reviewers only. It is NOT a
verified dataset and must never be used for model training.

Usage::

    python -m mfc.extraction.readable_export [--config configs/default.yaml] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

BANNER = "UNVERIFIED LLM EXTRACTIONS — NOT HUMAN-APPROVED — DO NOT USE FOR TRAINING"

# Fixed display order and readable headers for measurement parameter_name values.
# Parameters not listed here are appended alphabetically with an auto-generated label.
PARAMETER_LABELS: dict[str, str] = {
    "maximum_power_density": "Max power density",
    "ocv": "OCV",
    "internal_resistance": "Internal resistance",
    "external_resistance": "External resistance",
    "coulombic_efficiency": "Coulombic efficiency",
    "cod_removal": "COD removal",
    "cod": "COD",
    "substrate_concentration": "Substrate concentration",
    "substrate": "Substrate (extracted value)",
    "reactor_configuration": "Reactor configuration (extracted value)",
    "reactor_volume": "Reactor volume",
    "anode_area": "Anode area",
    "cathode_area": "Cathode area",
    "anode_material": "Anode material (extracted value)",
    "cathode_material": "Cathode material (extracted value)",
    "temperature": "Temperature",
    "ph": "pH",
    "conductivity": "Conductivity",
}
PMAX_PARAMETER = "maximum_power_density"

PAPER_COLUMNS = [
    "Paper #",
    "Short name",
    "Title",
    "Authors",
    "Year",
    "Journal",
    "DOI",
    "paper_id",
    "# experiments",
    "# values reported",
    "# flagged values",
    "# values needs_review",
]

EVIDENCE_COLUMNS = [
    "Paper #",
    "Short name",
    "Experiment label",
    "Parameter",
    "raw_value",
    "raw_unit",
    "reported",
    "extraction_method",
    "figure-digitized",
    "page_number",
    "source_location",
    "table_or_figure_id",
    "source_text",
    "extractor",
    "extraction_confidence",
    "flagged",
    "flag_reason",
    "verification_status",
    "measurement_id",
    "experiment_id",
    "DOI",
]

WIDE_TEXT_COLUMNS = frozenset(
    {"Title", "Authors", "Notes", "source_text", "flag_reason", "Journal"}
)
WIDE_COLUMN_WIDTH = 60
MAX_COLUMN_WIDTH = 40
MIN_COLUMN_WIDTH = 8

REVIEW_FILL = PatternFill(fill_type="solid", start_color="FFF2CC", end_color="FFF2CC")
BANNER_FILL = PatternFill(fill_type="solid", start_color="C00000", end_color="C00000")
GREY_FONT = Font(color="808080")
BOLD_FONT = Font(bold=True)
BANNER_FONT = Font(bold=True, size=16, color="FFFFFF")
HYPERLINK_FONT = Font(color="0563C1", underline="single")


@dataclass(frozen=True)
class SourceTables:
    """Raw rows read from the SQLite store (all values kept exactly as stored)."""

    papers: pd.DataFrame
    experiments: pd.DataFrame
    measurements: pd.DataFrame


@dataclass(frozen=True)
class ReadableSheets:
    """DataFrames for each workbook sheet plus per-cell review markers."""

    papers: pd.DataFrame
    experiments: pd.DataFrame
    evidence: pd.DataFrame
    # (experiment_id, column header) pairs whose cell needs a review highlight
    experiment_review_cells: frozenset[tuple[str, str]]
    # (experiment_id, column header) pairs whose value was not reported
    experiment_unreported_cells: frozenset[tuple[str, str]]


# --------------------------------------------------------------------------- config


def load_export_paths(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Path]:
    """Load the SQLite DB path, default output path, and processed dir from YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    if "readable_export" not in paths:
        raise KeyError("configs: 'paths.readable_export' is not set")
    return {
        "sqlite_db": Path(paths["sqlite_db"]),
        "readable_export": Path(paths["readable_export"]),
        "data_processed": Path(paths["data_processed"]),
    }


def ensure_not_under(output_path: Path, forbidden_dir: Path) -> None:
    """Raise ValueError if ``output_path`` lies inside ``forbidden_dir``."""
    out = output_path.resolve()
    forbidden = forbidden_dir.resolve()
    if out == forbidden or forbidden in out.parents:
        raise ValueError(
            f"Refusing to write unverified export under {forbidden_dir} "
            "(data/processed is reserved for human-verified data)."
        )


# ---------------------------------------------------------------------- DB reading


def _read_only_uri(db_path: Path) -> str:
    """Return a SQLite URI that opens ``db_path`` strictly read-only."""
    return f"{db_path.resolve().as_uri()}?mode=ro"


def _query_frame(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    """Run ``sql`` and return an object-dtype DataFrame (no type coercion)."""
    cursor = conn.execute(sql)
    columns = [d[0] for d in cursor.description]
    rows = cursor.fetchall()
    return pd.DataFrame([tuple(r) for r in rows], columns=columns, dtype=object)


def read_source_tables(db_path: Path) -> SourceTables:
    """Read papers, experiments, and measurements+provenance from the DB read-only."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    conn = sqlite3.connect(_read_only_uri(db_path), uri=True)
    try:
        papers = _query_frame(
            conn,
            """
            SELECT paper_id, doi, title, authors_json, publication_year, journal
            FROM papers
            WHERE paper_id IN (SELECT DISTINCT paper_id FROM experiments)
            """,
        )
        experiments = _query_frame(
            conn,
            """
            SELECT experiment_id, paper_id, experiment_label, reactor_configuration,
                   substrate, anode_material, cathode_material, pmax_basis,
                   pmax_measurement_method, verification_status, notes
            FROM experiments
            """,
        )
        measurements = _query_frame(
            conn,
            """
            SELECT m.measurement_id, m.experiment_id, m.paper_id, m.parameter_name,
                   m.raw_value, m.raw_unit, m.reported, m.extraction_method,
                   m.figure_digitized_flag, m.is_flagged, m.flag_reason,
                   m.verification_status,
                   ep.doi AS provenance_doi, ep.page_number, ep.source_location,
                   ep.table_or_figure_id, ep.source_text, ep.extractor,
                   ep.extraction_confidence
            FROM measurements AS m
            LEFT JOIN extraction_provenance AS ep ON ep.measurement_id = m.measurement_id
            """,
        )
    finally:
        conn.close()
    return SourceTables(papers=papers, experiments=experiments, measurements=measurements)


# ------------------------------------------------------------------ pure helpers


def is_missing(value: Any) -> bool:
    """Return True for None/NaN (pandas missing markers)."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_authors(authors_json: Any) -> list[str]:
    """Parse the ``papers.authors_json`` JSON list into a list of author names."""
    if is_missing(authors_json) or not str(authors_json).strip():
        return []
    try:
        parsed = json.loads(str(authors_json))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(a).strip() for a in parsed if a is not None and str(a).strip()]


def author_surname(name: str) -> str:
    """Return a best-effort surname from a display name ("Bruce E. Logan" -> "Logan")."""
    text = unicodedata.normalize("NFC", name).strip()
    if "," in text:
        return text.split(",", 1)[0].strip()
    tokens = text.split()
    if not tokens:
        return ""
    return tokens[-1].strip(".;")


def base_short_name(authors: Sequence[str], year: Any) -> str:
    """Build "Surname Year" from the first author and year (fallbacks: Unknown, n.d.)."""
    surname = author_surname(authors[0]) if authors else ""
    year_text = "n.d." if is_missing(year) else str(year)
    return f"{surname or 'Unknown'} {year_text}"


def assign_short_names(bases: dict[str, str], tiebreak: dict[str, str]) -> dict[str, str]:
    """Map paper_id -> unique short name, adding a/b/c suffixes to colliding names.

    Colliding papers are ordered deterministically by ``tiebreak`` value then paper_id.
    """
    groups: dict[str, list[str]] = {}
    for paper_id, base in bases.items():
        groups.setdefault(base, []).append(paper_id)
    result: dict[str, str] = {}
    for base, ids in groups.items():
        if len(ids) == 1:
            result[ids[0]] = base
            continue
        ordered = sorted(ids, key=lambda pid: (tiebreak.get(pid, ""), pid))
        for idx, pid in enumerate(ordered):
            result[pid] = f"{base}{_suffix(idx)}"
    return result


def _suffix(index: int) -> str:
    """Return a, b, ..., z, aa, ab, ... for a zero-based index."""
    letters = ""
    index += 1
    while index > 0:
        index, rem = divmod(index - 1, 26)
        letters = chr(ord("a") + rem) + letters
    return letters


def natural_key(text: Any) -> tuple[Any, ...]:
    """Sort key that orders embedded integers numerically (exp_2 before exp_10)."""
    parts = re.split(r"(\d+)", "" if is_missing(text) else str(text))
    return tuple((0, int(p)) if p.isdigit() else (1, p.casefold()) for p in parts)


def parameter_order(parameter_names: Sequence[str]) -> list[str]:
    """Return parameter names in fixed display order, unknown ones appended alphabetically."""
    known = [p for p in PARAMETER_LABELS if p in set(parameter_names)]
    unknown = sorted(set(parameter_names) - set(PARAMETER_LABELS))
    return known + unknown


def parameter_label(parameter_name: str) -> str:
    """Return the readable header for a measurement parameter_name."""
    if parameter_name in PARAMETER_LABELS:
        return PARAMETER_LABELS[parameter_name]
    return parameter_name.replace("_", " ").strip().capitalize()


def format_raw_cell(raw_value: Any, raw_unit: Any) -> str | None:
    """Join raw value and unit exactly as stored ("2.01 W m−2"); None when value is null."""
    if is_missing(raw_value) or str(raw_value) == "":
        return None
    if is_missing(raw_unit) or str(raw_unit) == "":
        return str(raw_value)
    return f"{raw_value} {raw_unit}"


def yes_no(value: Any) -> str:
    """Render a 0/1 integer flag as Yes/No (missing -> blank)."""
    if is_missing(value):
        return ""
    return "Yes" if int(value) else "No"


def needs_highlight(is_flagged: Any, verification_status: Any) -> bool:
    """Return True when a measurement is flagged or marked needs_review."""
    flagged = not is_missing(is_flagged) and int(is_flagged) == 1
    return flagged or verification_status == "needs_review"


def doi_url(doi: Any) -> str | None:
    """Return the https://doi.org/ URL for a DOI, or None if missing."""
    if is_missing(doi) or not str(doi).strip():
        return None
    return f"https://doi.org/{str(doi).strip()}"


# ----------------------------------------------------------------- sheet builders


def build_papers_frame(tables: SourceTables) -> pd.DataFrame:
    """Build the Papers sheet: one row per paper with experiments, numbered by short name."""
    papers = tables.papers
    meas = tables.measurements
    exps = tables.experiments

    authors = {
        pid: parse_authors(aj)
        for pid, aj in zip(papers["paper_id"], papers["authors_json"], strict=True)
    }
    bases = {
        pid: base_short_name(authors[pid], year)
        for pid, year in zip(papers["paper_id"], papers["publication_year"], strict=True)
    }
    titles = {pid: str(t) for pid, t in zip(papers["paper_id"], papers["title"], strict=True)}
    short = assign_short_names(bases, titles)

    rows = []
    for rec in papers.to_dict("records"):
        pid = rec["paper_id"]
        pm = meas[meas["paper_id"] == pid]
        rows.append(
            {
                "Short name": short[pid],
                "Title": rec["title"],
                "Authors": "; ".join(authors[pid]),
                "Year": rec["publication_year"],
                "Journal": rec["journal"],
                "DOI": rec["doi"],
                "paper_id": pid,
                "# experiments": int((exps["paper_id"] == pid).sum()),
                "# values reported": int((pm["reported"] == 1).sum()),
                "# flagged values": int((pm["is_flagged"] == 1).sum()),
                "# values needs_review": int((pm["verification_status"] == "needs_review").sum()),
            }
        )
    frame = pd.DataFrame(rows, columns=PAPER_COLUMNS[1:], dtype=object)
    if frame.empty:
        return pd.DataFrame(columns=PAPER_COLUMNS, dtype=object)
    frame["_sort"] = frame["Short name"].map(lambda s: str(s).casefold())
    frame = frame.sort_values(["_sort", "paper_id"], kind="mergesort").drop(columns="_sort")
    frame.insert(0, "Paper #", range(1, len(frame) + 1))
    return frame.reset_index(drop=True)


def experiment_columns(parameters: Sequence[str]) -> list[str]:
    """Return Experiments sheet column headers for the given ordered parameters."""
    others = [parameter_label(p) for p in parameters if p != PMAX_PARAMETER]
    pmax = [parameter_label(PMAX_PARAMETER)] if PMAX_PARAMETER in parameters else []
    return [
        "Paper #",
        "Short name",
        "Title",
        "Experiment label",
        "Reactor configuration",
        "Substrate",
        "Anode material",
        "Cathode material",
        "Pmax basis",
        *pmax,
        "Pmax measurement method",
        *others,
        "Experiment status",
        "Notes",
        "experiment_id",
    ]


def build_experiments_frame(
    tables: SourceTables, papers_frame: pd.DataFrame
) -> tuple[pd.DataFrame, frozenset[tuple[str, str]], frozenset[tuple[str, str]]]:
    """Build the wide Experiments sheet plus review/unreported cell markers."""
    paper_info = papers_frame.set_index("paper_id")
    meas = tables.measurements
    params = parameter_order(sorted(set(meas["parameter_name"].dropna())))
    columns = experiment_columns(params)

    by_exp: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in meas.to_dict("records"):
        by_exp.setdefault(rec["experiment_id"], {})[rec["parameter_name"]] = rec

    review_cells: set[tuple[str, str]] = set()
    unreported_cells: set[tuple[str, str]] = set()
    rows = []
    for exp in tables.experiments.to_dict("records"):
        eid = exp["experiment_id"]
        pinfo = paper_info.loc[exp["paper_id"]]
        row: dict[str, Any] = {
            "Paper #": pinfo["Paper #"],
            "Short name": pinfo["Short name"],
            "Title": pinfo["Title"],
            "Experiment label": exp["experiment_label"],
            "Reactor configuration": exp["reactor_configuration"],
            "Substrate": exp["substrate"],
            "Anode material": exp["anode_material"],
            "Cathode material": exp["cathode_material"],
            "Pmax basis": exp["pmax_basis"],
            "Pmax measurement method": exp["pmax_measurement_method"],
            "Experiment status": exp["verification_status"],
            "Notes": exp["notes"],
            "experiment_id": eid,
        }
        if exp["verification_status"] == "needs_review":
            review_cells.add((eid, "Experiment status"))
        for param in params:
            header = parameter_label(param)
            m = by_exp.get(eid, {}).get(param)
            if m is None:
                row[header] = None
                unreported_cells.add((eid, header))
                continue
            row[header] = format_raw_cell(m["raw_value"], m["raw_unit"])
            if is_missing(m["reported"]) or int(m["reported"]) == 0:
                unreported_cells.add((eid, header))
            if needs_highlight(m["is_flagged"], m["verification_status"]):
                review_cells.add((eid, header))
        rows.append(row)

    frame = pd.DataFrame(rows, columns=columns, dtype=object)
    if not frame.empty:
        order = sorted(
            range(len(frame)),
            key=lambda i: (
                int(frame.at[i, "Paper #"]),
                natural_key(frame.at[i, "experiment_id"]),
                natural_key(frame.at[i, "Experiment label"]),
            ),
        )
        frame = frame.iloc[order].reset_index(drop=True)
    return frame, frozenset(review_cells), frozenset(unreported_cells)


def build_evidence_frame(
    tables: SourceTables, papers_frame: pd.DataFrame
) -> pd.DataFrame:
    """Build the long Evidence sheet: one row per measurement with full provenance."""
    paper_info = papers_frame.set_index("paper_id")
    labels = dict(
        zip(
            tables.experiments["experiment_id"],
            tables.experiments["experiment_label"],
            strict=True,
        )
    )
    params = parameter_order(sorted(set(tables.measurements["parameter_name"].dropna())))
    param_rank = {p: i for i, p in enumerate(params)}

    rows = []
    for m in tables.measurements.to_dict("records"):
        pinfo = paper_info.loc[m["paper_id"]]
        doi = pinfo["DOI"] if not is_missing(pinfo["DOI"]) else m["provenance_doi"]
        rows.append(
            {
                "Paper #": pinfo["Paper #"],
                "Short name": pinfo["Short name"],
                "Experiment label": labels.get(m["experiment_id"]),
                "Parameter": parameter_label(m["parameter_name"]),
                "raw_value": m["raw_value"],
                "raw_unit": m["raw_unit"],
                "reported": yes_no(m["reported"]),
                "extraction_method": m["extraction_method"],
                "figure-digitized": yes_no(m["figure_digitized_flag"]),
                "page_number": m["page_number"],
                "source_location": m["source_location"],
                "table_or_figure_id": m["table_or_figure_id"],
                "source_text": m["source_text"],
                "extractor": m["extractor"],
                "extraction_confidence": m["extraction_confidence"],
                "flagged": yes_no(m["is_flagged"]),
                "flag_reason": m["flag_reason"],
                "verification_status": m["verification_status"],
                "measurement_id": m["measurement_id"],
                "experiment_id": m["experiment_id"],
                "DOI": doi,
                "_rank": param_rank.get(m["parameter_name"], len(param_rank)),
            }
        )
    frame = pd.DataFrame(rows, columns=[*EVIDENCE_COLUMNS, "_rank"], dtype=object)
    if not frame.empty:
        order = sorted(
            range(len(frame)),
            key=lambda i: (
                int(frame.at[i, "Paper #"]),
                natural_key(frame.at[i, "experiment_id"]),
                frame.at[i, "_rank"],
                str(frame.at[i, "measurement_id"]),
            ),
        )
        frame = frame.iloc[order].reset_index(drop=True)
    return frame.drop(columns="_rank")


def build_readable_sheets(tables: SourceTables) -> ReadableSheets:
    """Build all sheet DataFrames from raw source tables."""
    papers = build_papers_frame(tables)
    experiments, review_cells, unreported_cells = build_experiments_frame(tables, papers)
    evidence = build_evidence_frame(tables, papers)
    return ReadableSheets(
        papers=papers,
        experiments=experiments,
        evidence=evidence,
        experiment_review_cells=review_cells,
        experiment_unreported_cells=unreported_cells,
    )


# ----------------------------------------------------------------- workbook writing


def _excel_safe(value: Any) -> Any:
    """Convert a value for openpyxl without altering text (None for missing).

    Control characters that the xlsx format cannot store are shown as visible
    ``\\xNN`` escapes rather than silently dropped.
    """
    if is_missing(value):
        return None
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub(lambda m: f"\\x{ord(m.group(0)):02x}", value)
    return value


def _set_cell(ws: Worksheet, row: int, col: int, value: Any) -> None:
    """Write a value; strings are forced to TEXT so Excel never coerces or evaluates them."""
    cell = ws.cell(row=row, column=col)
    safe = _excel_safe(value)
    cell.value = safe
    if isinstance(safe, str):
        cell.data_type = "s"
        cell.number_format = "@"


def _write_frame(ws: Worksheet, frame: pd.DataFrame) -> None:
    """Write a DataFrame with a bold, frozen header row and an autofilter."""
    for c, header in enumerate(frame.columns, start=1):
        cell = ws.cell(row=1, column=c, value=str(header))
        cell.font = BOLD_FONT
    for r, values in enumerate(frame.itertuples(index=False, name=None), start=2):
        for c, value in enumerate(values, start=1):
            _set_cell(ws, r, c, value)
    ws.freeze_panes = "A2"
    if len(frame.columns):
        last = get_column_letter(len(frame.columns))
        ws.auto_filter.ref = f"A1:{last}{max(len(frame) + 1, 1)}"
    _size_columns(ws, frame)


def _size_columns(ws: Worksheet, frame: pd.DataFrame) -> None:
    """Set column widths from content length; wrap long free-text columns."""
    for c, header in enumerate(frame.columns, start=1):
        letter = get_column_letter(c)
        if header in WIDE_TEXT_COLUMNS:
            ws.column_dimensions[letter].width = WIDE_COLUMN_WIDTH
            for cell in ws[letter][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            continue
        lengths = [len(str(header))] + [
            len(str(v)) for v in frame.iloc[:, c - 1] if not is_missing(v)
        ]
        width = min(max(max(lengths) + 2, MIN_COLUMN_WIDTH), MAX_COLUMN_WIDTH)
        ws.column_dimensions[letter].width = width
        if max(lengths) > MAX_COLUMN_WIDTH:
            for cell in ws[letter][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")


def _write_papers(ws: Worksheet, frame: pd.DataFrame) -> None:
    """Write the Papers sheet and turn DOIs into clickable doi.org hyperlinks."""
    _write_frame(ws, frame)
    if "DOI" not in frame.columns:
        return
    col = list(frame.columns).index("DOI") + 1
    for r, doi in enumerate(frame["DOI"], start=2):
        url = doi_url(doi)
        if url:
            cell = ws.cell(row=r, column=col)
            cell.hyperlink = url
            cell.font = HYPERLINK_FONT


def _write_experiments(ws: Worksheet, sheets: ReadableSheets) -> None:
    """Write the Experiments sheet with per-cell review fill and grey unreported cells."""
    frame = sheets.experiments
    _write_frame(ws, frame)
    columns = list(frame.columns)
    for r, eid in enumerate(frame["experiment_id"], start=2):
        for c, header in enumerate(columns, start=1):
            key = (eid, header)
            cell = ws.cell(row=r, column=c)
            if key in sheets.experiment_review_cells:
                cell.fill = REVIEW_FILL
            if key in sheets.experiment_unreported_cells:
                cell.font = GREY_FONT


def _write_evidence(ws: Worksheet, frame: pd.DataFrame) -> None:
    """Write the Evidence sheet: yellow rows for flagged/needs_review, grey if not reported."""
    _write_frame(ws, frame)
    ncols = len(frame.columns)
    for r, rec in enumerate(frame.to_dict("records"), start=2):
        highlight = rec["flagged"] == "Yes" or rec["verification_status"] == "needs_review"
        grey = rec["reported"] != "Yes"
        if not (highlight or grey):
            continue
        for c in range(1, ncols + 1):
            cell = ws.cell(row=r, column=c)
            if highlight:
                cell.fill = REVIEW_FILL
            if grey:
                cell.font = GREY_FONT


def summary_counts(sheets: ReadableSheets) -> dict[str, int]:
    """Return headline counts shown on the README sheet."""
    ev = sheets.evidence
    return {
        "Papers (with experiments)": len(sheets.papers),
        "Experiments": len(sheets.experiments),
        "Measurements (evidence rows)": len(ev),
        "Reported values": int((ev["reported"] == "Yes").sum()) if len(ev) else 0,
        "Flagged values": int((ev["flagged"] == "Yes").sum()) if len(ev) else 0,
        "Measurements needs_review": int((ev["verification_status"] == "needs_review").sum())
        if len(ev)
        else 0,
        "Measurements pending": int((ev["verification_status"] == "pending").sum())
        if len(ev)
        else 0,
        "Measurements approved": int((ev["verification_status"] == "approved").sum())
        if len(ev)
        else 0,
    }


def _readme_lines(
    sheets: ReadableSheets, db_path: Path, generated_at: str
) -> list[tuple[str, str]]:
    """Return (label, text) rows for the README sheet."""
    lines: list[tuple[str, str]] = [
        ("Generated (UTC)", generated_at),
        ("Source database", str(db_path)),
        ("", ""),
    ]
    lines += [(k, str(v)) for k, v in summary_counts(sheets).items()]
    lines += [
        ("", ""),
        (
            "How to regenerate",
            "python -m mfc.extraction.readable_export "
            "[--config configs/default.yaml] [--output PATH]",
        ),
        (
            "Data integrity",
            "Values and units are shown EXACTLY as stored in the database. Nothing is "
            "converted, rounded, estimated, or filled. Power-density bases are NOT harmonized: "
            "read 'Max power density' together with 'Pmax basis'. The database is opened "
            "read-only.",
        ),
        ("", ""),
        ("Sheet: Papers", "One row per paper that has extracted experiments."),
        ("Sheet: Experiments", "One row per experiment; one column per extracted parameter."),
        ("Sheet: Evidence", "One row per extracted value with full source provenance."),
        ("", ""),
        ("Paper #", "Stable within one export; papers numbered alphabetically by short name."),
        (
            "Short name",
            "First-author surname + year; a/b/... suffix added when two papers collide.",
        ),
        (
            "Parameter cells",
            "raw_value + ' ' + raw_unit exactly as stored; blank = not reported / null.",
        ),
        (
            "(extracted value) columns",
            "Value extracted as a measurement; the column without the suffix is the "
            "experiment-level record.",
        ),
        ("reported", "Yes = value stated in the paper; No = not reported (left blank)."),
        ("extraction_method", "reported, calculated, or figure_digitized."),
        ("flagged / flag_reason", "Automated validator flag and its reason (needs a human)."),
        ("verification_status", "pending / needs_review / approved / rejected (human review)."),
        ("extraction_confidence", "LLM self-reported confidence: metadata, NOT proof."),
        ("Light-yellow fill", "Flagged value or needs_review status: check against the PDF."),
        ("Grey text", "Value not reported in the paper (blank)."),
        ("Blue underlined DOI", "Clickable link to https://doi.org/<DOI>."),
    ]
    return lines


def _write_readme(
    ws: Worksheet, sheets: ReadableSheets, db_path: Path, generated_at: str
) -> None:
    """Write the README sheet with the warning banner, counts, and legend."""
    banner = ws.cell(row=1, column=1, value=BANNER)
    banner.font = BANNER_FONT
    banner.fill = BANNER_FILL
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=2)
    ws.row_dimensions[1].height = 30
    for r, (label, text) in enumerate(_readme_lines(sheets, db_path, generated_at), start=3):
        ws.cell(row=r, column=1, value=label).font = BOLD_FONT
        _set_cell(ws, r, 2, text)
        ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        if label == "Light-yellow fill":
            ws.cell(row=r, column=1).fill = REVIEW_FILL
        if label == "Grey text":
            ws.cell(row=r, column=1).font = Font(bold=True, color="808080")
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 110


def write_workbook(
    sheets: ReadableSheets, output_path: Path, db_path: Path, generated_at: str
) -> Path:
    """Write the multi-sheet review workbook to ``output_path``."""
    wb = Workbook()
    readme = wb.active
    readme.title = "README"
    _write_readme(readme, sheets, db_path, generated_at)
    _write_papers(wb.create_sheet("Papers"), sheets.papers)
    _write_experiments(wb.create_sheet("Experiments"), sheets)
    _write_evidence(wb.create_sheet("Evidence"), sheets.evidence)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return output_path


def export_readable_workbook(
    db_path: Path,
    output_path: Path,
    processed_dir: Path | None = None,
) -> ReadableSheets:
    """Read the DB read-only and write the readable UNVERIFIED workbook; return the sheets."""
    if processed_dir is not None:
        ensure_not_under(output_path, processed_dir)
    tables = read_source_tables(db_path)
    sheets = build_readable_sheets(tables)
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    write_workbook(sheets, output_path, db_path, generated_at)
    return sheets


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Export ALL extracted (unverified) MFC data to a readable Excel workbook."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    paths = load_export_paths(args.config)
    output = args.output or paths["readable_export"]
    sheets = export_readable_workbook(paths["sqlite_db"], output, paths["data_processed"])
    counts = summary_counts(sheets)
    print(f"Wrote {output}")
    for key, value in counts.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
