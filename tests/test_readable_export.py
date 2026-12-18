"""Tests for the human-readable UNVERIFIED Excel export."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from openpyxl import load_workbook

from mfc.extraction.database import (
    PaperRecord,
    initialize_database,
    make_paper_id,
    normalize_title,
    save_extracted_experiments,
    upsert_papers,
)
from mfc.extraction.readable_export import (
    BANNER,
    assign_short_names,
    author_surname,
    ensure_not_under,
    export_readable_workbook,
    format_raw_cell,
    main,
)

PAPER_A = PaperRecord(
    title="Alpha microbial fuel cell study",
    authors=("Jane Q. Smith", "Bo Li"),
    doi="10.1000/alpha",
    year=2020,
    journal="Journal A",
)
PAPER_B = PaperRecord(
    title="Beta microbial fuel cell study",
    authors=("Alan Smith",),
    doi="10.1000/beta",
    year=2020,
    journal="Journal B",
)


def _measure(raw_value: str | None, raw_unit: str | None, **extra: object) -> dict:
    base = {
        "raw_value": raw_value,
        "raw_unit": raw_unit,
        "reported": raw_value is not None,
        "extraction_method": "reported",
        "page_number": 3,
        "source_location": "Table 1",
        "table_or_figure_id": "Table 1",
        "source_text": f"value {raw_value}",
        "extraction_confidence": 0.9,
    }
    base.update(extra)
    return base


def _pid(paper: PaperRecord) -> str:
    return make_paper_id(paper.doi, normalize_title(paper.title), paper.year)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "interim" / "lit.sqlite"
    initialize_database(path)
    upsert_papers(path, [PAPER_A, PAPER_B])
    save_extracted_experiments(
        path,
        paper_id=_pid(PAPER_A),
        doi=PAPER_A.doi,
        extractor="test-llm",
        experiments=[
            {
                "experiment_label": "MFC-A1",
                "pmax_basis": "anode_area",
                "notes": "Validator: check unit",
                "measurements": {
                    "maximum_power_density": _measure(
                        "2.01", "W m−2", is_flagged=True, flag_reason="unit"
                    ),
                    "ocv": _measure("0.700", "V"),
                    "ph": _measure("7", None),
                    "internal_resistance": _measure(None, None),
                },
            },
            {
                "experiment_label": "MFC-A2",
                "measurements": {
                    "maximum_power_density": _measure("54.88 to 70.39", "mW/m2"),
                    "ocv": _measure(None, None),
                    "ph": _measure(None, None),
                    "internal_resistance": _measure("=1+1", "Ω"),
                },
            },
        ],
    )
    save_extracted_experiments(
        path,
        paper_id=_pid(PAPER_B),
        doi=PAPER_B.doi,
        extractor="test-llm",
        experiments=[
            {
                "experiment_label": "B1",
                "pmax_basis": "reactor_volume",
                "measurements": {
                    "maximum_power_density": _measure("3.96", "W m-3"),
                    "ocv": _measure(None, None, verification_status="needs_review"),
                    "ph": _measure(None, None),
                    "internal_resistance": _measure(None, None),
                },
            }
        ],
    )
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(ws) -> list[dict]:
    values = list(ws.iter_rows(values_only=True))
    header = values[0]
    return [dict(zip(header, row, strict=True)) for row in values[1:]]


def test_workbook_structure_and_values(db_path: Path, tmp_path: Path) -> None:
    before_digest = _digest(db_path)
    before_mtime = db_path.stat().st_mtime_ns
    out = tmp_path / "review" / "readable.xlsx"

    export_readable_workbook(db_path, out, processed_dir=tmp_path / "processed")

    assert _digest(db_path) == before_digest
    assert db_path.stat().st_mtime_ns == before_mtime
    assert "processed" not in out.parts

    wb = load_workbook(out)
    assert wb.sheetnames == ["README", "Papers", "Experiments", "Evidence"]
    assert wb["README"]["A1"].value == BANNER

    papers = _rows(wb["Papers"])
    experiments = _rows(wb["Experiments"])
    evidence = _rows(wb["Evidence"])
    assert len(papers) == 2
    assert len(experiments) == 3
    assert len(evidence) == 12

    # Short-name collision suffix (same surname + year), ordered by title.
    names = {p["DOI"]: p["Short name"] for p in papers}
    assert names == {"10.1000/alpha": "Smith 2020a", "10.1000/beta": "Smith 2020b"}
    assert [p["Paper #"] for p in papers] == [1, 2]
    assert papers[0]["Authors"] == "Jane Q. Smith; Bo Li"
    assert wb["Papers"]["G2"].hyperlink.target == "https://doi.org/10.1000/alpha"

    by_label = {e["Experiment label"]: e for e in experiments}
    a1 = by_label["MFC-A1"]
    assert a1["Max power density"] == "2.01 W m−2"
    assert a1["OCV"] == "0.700 V"
    assert a1["pH"] == "7"
    assert a1["Internal resistance"] is None
    assert by_label["MFC-A2"]["Max power density"] == "54.88 to 70.39 mW/m2"
    assert by_label["MFC-A2"]["OCV"] is None
    # Formula-like text stays literal text, never evaluated.
    assert by_label["MFC-A2"]["Internal resistance"] == "=1+1 Ω"
    header = [c.value for c in wb["Experiments"][1]]
    assert header.index("Max power density") == header.index("Pmax basis") + 1

    pmax = [e for e in evidence if e["Parameter"] == "Max power density"]
    raw = {(e["raw_value"], e["raw_unit"]) for e in pmax}
    assert ("2.01", "W m−2") in raw
    assert ("3.96", "W m-3") in raw
    nulls = [e for e in evidence if e["reported"] == "No"]
    assert nulls and all(e["raw_value"] is None and e["raw_unit"] is None for e in nulls)
    assert all(isinstance(e["raw_value"], str) for e in evidence if e["raw_value"] is not None)

    # Highlighting: flagged row is yellow; needs_review row is yellow.
    ws = wb["Evidence"]
    for r, row in enumerate(evidence, start=2):
        filled = ws.cell(row=r, column=1).fill.start_color.rgb.endswith("FFF2CC")
        expected = row["flagged"] == "Yes" or row["verification_status"] == "needs_review"
        assert filled == expected


def test_refuses_processed_output(db_path: Path, tmp_path: Path) -> None:
    processed = tmp_path / "data" / "processed"
    with pytest.raises(ValueError):
        export_readable_workbook(db_path, processed / "x.xlsx", processed_dir=processed)
    assert not (processed / "x.xlsx").exists()
    ensure_not_under(tmp_path / "data" / "interim" / "x.xlsx", processed)


def test_cli_uses_config(db_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "interim" / "review" / "cli.xlsx"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "paths:\n"
        f"  sqlite_db: '{db_path.as_posix()}'\n"
        f"  data_processed: '{(tmp_path / 'processed').as_posix()}'\n"
        f"  readable_export: '{out.as_posix()}'\n",
        encoding="utf-8",
    )
    assert main(["--config", str(cfg)]) == 0
    assert out.exists()


def test_pure_helpers() -> None:
    assert format_raw_cell("2.01", "W m−2") == "2.01 W m−2"
    assert format_raw_cell("7", None) == "7"
    assert format_raw_cell(None, "V") is None
    assert author_surname("Bruce E. Logan") == "Logan"
    assert author_surname("Logan, Bruce") == "Logan"
    assert author_surname("R.P. Pinto") == "Pinto"
    names = assign_short_names(
        {"p1": "Kim 2019", "p2": "Kim 2019", "p3": "Lee 2019"},
        {"p1": "Zeta", "p2": "Alpha", "p3": "x"},
    )
    assert names == {"p1": "Kim 2019b", "p2": "Kim 2019a", "p3": "Lee 2019"}
