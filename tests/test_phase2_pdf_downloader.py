"""Phase 2 unit tests for legal PDF retrieval outside Git."""

from __future__ import annotations

import csv
from pathlib import Path

import httpx
import pytest

from mfc.extraction.database import (
    PaperRecord,
    list_papers,
    update_paper_screening,
    upsert_papers,
)
from mfc.extraction.pdf_downloader import (
    download_legal_pdf,
    ensure_outside_git,
    is_valid_pdf_bytes,
    load_institutional_links,
    retrieve_pdfs_for_db,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF"


def test_ensure_outside_git_blocks_repo_paths(tmp_path: Path) -> None:
    """PDF storage must raise ValueError if placed inside the Git repo."""
    inside_repo = REPO_ROOT / "data" / "pdfs"
    with pytest.raises(ValueError, match="outside Git"):
        ensure_outside_git(inside_repo, repo_root=REPO_ROOT)

    assert ensure_outside_git(tmp_path, repo_root=REPO_ROOT) == tmp_path.resolve()


def test_is_valid_pdf_bytes() -> None:
    """Validate %PDF- magic header and reject HTML responses."""
    assert is_valid_pdf_bytes(FAKE_PDF) is True
    assert is_valid_pdf_bytes(b"<html><body>Subscribe to read</body></html>") is False
    assert is_valid_pdf_bytes(b"") is False


def test_download_legal_pdf_oa_and_local_cache(tmp_path: Path) -> None:
    """Downloads OA PDF cleanly outside Git and reuses local verified cache."""
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=FAKE_PDF,
        )

    out_dir = tmp_path / "external_pdfs"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res1 = download_legal_pdf(
            doi="10.1000/oa.1",
            oa_url="https://example.org/oa1.pdf",
            output_dir=out_dir,
            client=client,
        )
        res2 = download_legal_pdf(
            doi="10.1000/oa.1",
            oa_url="https://example.org/oa1.pdf",
            output_dir=out_dir,
            client=client,
        )

    assert res1.status == "downloaded"
    assert res1.local_path is not None and res1.local_path.exists()
    assert res2.source_provider == "local_cache"
    assert calls["count"] == 1


def test_download_respects_paywall_and_html_restrictions(tmp_path: Path) -> None:
    """HTTP 403 or HTML paywall pages are marked restricted without bypassing."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "forbidden" in str(request.url):
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body>Institutional login required</body></html>",
        )

    out_dir = tmp_path / "external_pdfs"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res_403 = download_legal_pdf(
            doi="10.1000/paywall.1",
            oa_url="https://publisher.example/forbidden.pdf",
            output_dir=out_dir,
            client=client,
        )
        res_html = download_legal_pdf(
            doi="10.1000/paywall.2",
            oa_url="https://publisher.example/login-wall",
            output_dir=out_dir,
            client=client,
        )

    assert res_403.status == "restricted"
    assert res_403.local_path is None
    assert res_html.status == "restricted"
    assert res_html.local_path is None


def test_unpaywall_and_institutional_links_and_db_sync(tmp_path: Path) -> None:
    """Unpaywall, institutional links, and SQLite status updates work end-to-end."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.unpaywall.org/v2/10.1000/upw.1" in url:
            return httpx.Response(
                200,
                json={
                    "is_oa": True,
                    "best_oa_location": {"url_for_pdf": "https://repo.example/upw1.pdf"},
                },
            )
        if url == "https://repo.example/upw1.pdf":
            return httpx.Response(200, content=FAKE_PDF)
        if url == "https://lib.university.edu/proxy/inst2.pdf":
            return httpx.Response(200, content=FAKE_PDF)
        return httpx.Response(404)

    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(
        db_path,
        [
            PaperRecord(
                title="Paper One Unpaywall", doi="10.1000/upw.1", source_apis=("crossref",)
            ),
            PaperRecord(
                title="Paper Two Institutional", doi="10.1000/inst.2", source_apis=("crossref",)
            ),
            PaperRecord(
                title="Paper Three Excluded", doi="10.1000/excl.3", source_apis=("crossref",)
            ),
            PaperRecord(
                title="Paper Four No Link", doi="10.1000/none.4", source_apis=("crossref",)
            ),
        ],
    )
    update_paper_screening(
        db_path,
        "doi:10.1000/excl.3",
        "excluded",
        reviewer="human",
        exclusion_reason="review_paper",
    )

    inst_csv = tmp_path / "institutional_links.csv"
    with inst_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["doi", "institutional_url"])
        writer.writeheader()
        writer.writerow(
            {"doi": "10.1000/inst.2", "institutional_url": "https://lib.university.edu/proxy/inst2.pdf"}
        )
    loaded_links = load_institutional_links(inst_csv)
    assert loaded_links["10.1000/inst.2"] == "https://lib.university.edu/proxy/inst2.pdf"

    out_dir = tmp_path / "external_pdfs"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = retrieve_pdfs_for_db(
            db_path=db_path,
            output_dir=out_dir,
            unpaywall_email="researcher@example.edu",
            institutional_links=loaded_links,
            client=client,
        )

    assert len(results) == 3  # excluded paper skipped
    stored = {row["paper_id"]: row for row in list_papers(db_path)}
    assert stored["doi:10.1000/upw.1"]["pdf_status"] == "downloaded"
    assert stored["doi:10.1000/upw.1"]["pdf_source_url"] == "https://repo.example/upw1.pdf"
    assert stored["doi:10.1000/inst.2"]["pdf_status"] == "downloaded"
    assert stored["doi:10.1000/inst.2"]["pdf_source_url"] == "https://lib.university.edu/proxy/inst2.pdf"
    assert stored["doi:10.1000/none.4"]["pdf_status"] == "no_legal_link"
    assert stored["doi:10.1000/excl.3"]["pdf_status"] == "pending"
