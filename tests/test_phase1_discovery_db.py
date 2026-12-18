"""Phase 1 unit tests for paper discovery, deduplication, and SQLite provenance storage."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import httpx
import pandas as pd

from mfc.extraction.database import (
    PaperRecord,
    connect_db,
    export_prisma_candidates,
    export_verified_observations,
    initialize_database,
    list_papers,
    normalize_doi,
    normalize_title,
    update_paper_screening,
    upsert_papers,
)
from mfc.extraction.paper_discovery import (
    deduplicate_papers,
    discover_papers,
    reconstruct_openalex_abstract,
    strip_jats_xml,
)


def test_database_initializes_all_five_tables(tmp_path: Path) -> None:
    """SQLite database initializes papers, experiments, measurements, provenance, verification."""
    db_path = tmp_path / "test.sqlite"
    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    assert {
        "papers",
        "experiments",
        "measurements",
        "extraction_provenance",
        "verification_records",
    }.issubset(tables)


def test_normalization_and_deduplication_rules() -> None:
    """Deduplicate by DOI first, then normalized title, without merging distinct DOIs."""
    assert normalize_doi("https://doi.org/10.1016/J.BIORTECH.2020.123456 ") == (
        "10.1016/j.biortech.2020.123456"
    )
    assert normalize_title("<i>Microbial</i> Fuel Cell: Power Density!") == (
        "microbial fuel cell power density"
    )

    r1 = PaperRecord(
        title="Microbial Fuel Cell Power Density Study",
        authors=("Alice A.",),
        doi="https://doi.org/10.1000/ABC",
        year=2022,
        source_apis=("openalex",),
    )
    r2 = PaperRecord(
        title="Microbial Fuel Cell: Power Density Study",
        doi=None,
        abstract="Detailed experimental study using acetate.",
        journal="Bioresource Technology",
        is_open_access=True,
        source_apis=("crossref",),
    )
    r3 = PaperRecord(
        title="Microbial Fuel Cell Power Density Study",
        doi="10.1000/DIFFERENT",
        year=2023,
        source_apis=("semantic_scholar",),
    )

    deduped, collapsed = deduplicate_papers([r1, r2, r3])
    assert collapsed == 1
    assert len(deduped) == 2
    assert deduped[0].doi == "10.1000/abc"
    assert set(deduped[0].source_apis) == {"openalex", "crossref"}
    assert deduped[0].abstract == "Detailed experimental study using acetate."
    assert deduped[0].is_open_access is True
    assert deduped[1].doi == "10.1000/different"


def test_abstract_reconstruction_and_jats_stripping() -> None:
    """OpenAlex inverted index and Crossref JATS XML parse cleanly."""
    inverted = {"Microbial": [0], "fuel": [1], "cell": [2, 5], "voltage": [3], "and": [4]}
    assert reconstruct_openalex_abstract(inverted) == "Microbial fuel cell voltage and cell"
    assert reconstruct_openalex_abstract(None) is None
    jats = "<jats:p>Power density was <jats:italic>500 mW/m2</jats:italic>.</jats:p>"
    assert strip_jats_xml(jats) == "Power density was 500 mW/m2."


def test_upsert_never_auto_includes_and_verified_export_filters(tmp_path: Path) -> None:
    """Only human-approved records appear in CSV/Parquet exports."""
    db_path = tmp_path / "mfc.sqlite"
    paper = PaperRecord(
        title="Acetate-fed dual-chamber MFC performance",
        authors=("B. Researcher",),
        doi="10.1000/mfc.1",
        year=2021,
        journal="Journal of Power Sources",
        source_apis=("openalex",),
    )
    counts = upsert_papers(db_path, [paper])
    assert counts == {"inserted": 1, "updated": 0}

    stored = list_papers(db_path)
    assert len(stored) == 1
    assert stored[0]["screening_status"] == "identified"
    paper_id = stored[0]["paper_id"]

    with connect_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO experiments (
                experiment_id, paper_id, experiment_label, reactor_configuration,
                substrate, pmax_basis, verification_status, created_at, updated_at
            ) VALUES
                (
                    'exp_1', ?, 'Reactor A', 'dual-chamber', 'acetate',
                    'anode_area', 'approved', '2026-01-01', '2026-01-01'
                ),
                (
                    'exp_2', ?, 'Reactor B', 'single-chamber', 'glucose',
                    'anode_area', 'pending', '2026-01-01', '2026-01-01'
                )
            """,
            (paper_id, paper_id),
        )
        conn.execute(
            """
            INSERT INTO measurements (
                measurement_id, experiment_id, paper_id, parameter_name,
                raw_value, raw_numeric, raw_unit, harmonized_value, harmonized_unit,
                reported, extraction_method, figure_digitized_flag, verification_status
            ) VALUES
                (
                    'm_1', 'exp_1', ?, 'pmax', '450', 450.0, 'mW/m2',
                    450.0, 'mW/m2', 1, 'reported', 0, 'approved'
                ),
                (
                    'm_2', 'exp_1', ?, 'ocv', '0.72', 0.72, 'V',
                    0.72, 'V', 1, 'reported', 0, 'pending'
                ),
                (
                    'm_3', 'exp_2', ?, 'pmax', '300', 300.0, 'mW/m2',
                    300.0, 'mW/m2', 1, 'reported', 0, 'approved'
                )
            """,
            (paper_id, paper_id, paper_id),
        )
        conn.execute(
            """
            INSERT INTO extraction_provenance (
                provenance_id, measurement_id, paper_id, doi, page_number,
                source_location, table_or_figure_id, source_text, extractor,
                extraction_confidence, created_at
            ) VALUES (
                'prov_1', 'm_1', ?, '10.1000/mfc.1', 4, 'Table 1', 'Table 1',
                'Maximum power density reached 450 mW/m2.', 'human_pilot', 1.0, '2026-01-01'
            )
            """,
            (paper_id,),
        )

    # Approved rows of a paper not yet screened in as 'included' never reach the export.
    assert export_verified_observations(db_path).empty
    update_paper_screening(db_path, paper_id, "included", reviewer="tester")

    csv_out = tmp_path / "verified.csv"
    parquet_out = tmp_path / "verified.parquet"
    df = export_verified_observations(db_path, csv_path=csv_out, parquet_path=parquet_out)

    assert len(df) == 1
    assert df.loc[0, "measurement_id"] == "m_1"
    assert df.loc[0, "raw_value"] == "450"
    assert df.loc[0, "source_text"] == "Maximum power density reached 450 mW/m2."
    assert pd.read_csv(csv_out).shape[0] == 1
    assert pd.read_parquet(parquet_out).shape[0] == 1


def test_prisma_export_preserves_manual_decisions(tmp_path: Path) -> None:
    """PRISMA log export keeps existing manual screening statuses intact."""
    db_path = tmp_path / "mfc.sqlite"
    prisma_csv = tmp_path / "prisma_log.csv"
    upsert_papers(
        db_path,
        [
            PaperRecord(
                title="First MFC Paper",
                doi="10.1000/one",
                year=2020,
                source_apis=("openalex",),
            )
        ],
    )
    export_prisma_candidates(db_path, prisma_csv)

    # Simulate human screening decision in prisma_log.csv and DB
    update_paper_screening(
        db_path,
        "doi:10.1000/one",
        "excluded",
        reviewer="researcher",
        exclusion_reason="review_paper",
    )
    with prisma_csv.open("w", encoding="utf-8", newline="") as f:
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
        writer.writerow(
            {
                "record_id": "doi:10.1000/one",
                "doi": "10.1000/one",
                "title": "First MFC Paper",
                "year": "2020",
                "source": "openalex",
                "status": "excluded",
                "exclusion_reason": "review_paper",
            }
        )

    upsert_papers(
        db_path,
        [
            PaperRecord(
                title="Second MFC Paper",
                doi="10.1000/two",
                year=2021,
                source_apis=("crossref",),
            )
        ],
    )
    export_prisma_candidates(db_path, prisma_csv)

    rows = list(csv.DictReader(prisma_csv.open("r", encoding="utf-8")))
    by_id = {row["record_id"]: row for row in rows}
    assert by_id["doi:10.1000/one"]["status"] == "excluded"
    assert by_id["doi:10.1000/one"]["exclusion_reason"] == "review_paper"
    assert by_id["doi:10.1000/two"]["status"] == "identified"


def test_discover_papers_with_mocked_apis_and_retry(tmp_path: Path) -> None:
    """Mocked OpenAlex, Crossref, and Semantic Scholar responses deduplicate and store in SQLite."""
    attempts = {"s2": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.openalex.org" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "display_name": "Air-cathode MFC treating brewery wastewater",
                            "doi": "https://doi.org/10.1016/j.example.2024.01",
                            "publication_year": 2024,
                            "type": "article",
                            "authorships": [{"author": {"display_name": "J. Doe"}}],
                            "abstract_inverted_index": {
                                "Brewery": [0],
                                "wastewater": [1],
                                "MFC": [2],
                            },
                            "primary_location": {
                                "landing_page_url": "https://example.org/paper1",
                                "source": {
                                    "display_name": "Water Research",
                                    "host_organization_name": "Elsevier",
                                },
                            },
                            "open_access": {"is_oa": True, "oa_url": "https://example.org/p1.pdf"},
                            "best_oa_location": {"pdf_url": "https://example.org/p1.pdf"},
                        }
                    ]
                },
            )
        if "api.crossref.org" in url:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "title": ["Air-cathode MFC treating brewery wastewater"],
                                "DOI": "10.1016/j.example.2024.01",
                                "author": [{"given": "Jane", "family": "Doe"}],
                                "published-print": {"date-parts": [[2024, 5]]},
                                "container-title": ["Water Research"],
                                "publisher": "Elsevier",
                                "URL": "https://doi.org/10.1016/j.example.2024.01",
                                "type": "journal-article",
                            }
                        ]
                    }
                },
            )
        if "api.semanticscholar.org" in url:
            attempts["s2"] += 1
            if attempts["s2"] == 1:
                return httpx.Response(429, json={"error": "rate limited"})
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "paperId": "s2-123",
                            "title": "Carbon cloth anode modification in microbial fuel cells",
                            "authors": [{"name": "A. Smith"}],
                            "externalIds": {"DOI": "10.1021/example.2023.99"},
                            "year": 2023,
                            "abstract": "Modified carbon cloth improved power density.",
                            "journal": {"name": "ACS Sustainable Chemistry"},
                            "publicationTypes": ["JournalArticle"],
                            "url": "https://semanticscholar.org/paper/s2-123",
                            "isOpenAccess": False,
                        }
                    ]
                },
            )
        return httpx.Response(404, text=json.dumps({"error": "unknown"}))

    db_path = tmp_path / "pilot.sqlite"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = discover_papers(
            queries=["microbial fuel cell power density"],
            limit_per_query=5,
            apis=["openalex", "crossref", "semantic_scholar"],
            db_path=db_path,
            client=client,
        )

    assert result.errors == []
    assert result.raw_count == 3
    assert result.duplicates_collapsed == 1
    assert len(result.records) == 2
    assert result.db_counts == {"inserted": 2, "updated": 0}
    assert attempts["s2"] == 2

    stored = list_papers(db_path)
    assert len(stored) == 2
    assert all(row["screening_status"] == "identified" for row in stored)
