"""Legal open-access and user-authorized PDF retrieval stored outside Git."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from mfc.extraction.database import (
    list_papers,
    make_paper_id,
    normalize_doi,
    normalize_title,
    update_paper_pdf_status,
)
from mfc.extraction.paper_discovery import RateLimiter, RetryableAPIError

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
RESTRICTED_STATUS_CODES = frozenset({401, 403})


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for legal PDF retrieval."""

    pdf_dir: Path
    sqlite_db: Path
    unpaywall_api_url: str
    unpaywall_email_env: str
    institutional_links_file: Path
    user_agent: str
    request_timeout_s: float
    max_retries: int
    rate_limit_rps: float
    max_pdf_size_bytes: int


@dataclass(frozen=True)
class PdfDownloadResult:
    """Outcome of a legal PDF retrieval attempt for one paper."""

    paper_id: str
    doi: str | None
    status: str
    local_path: Path | None = None
    source_url: str | None = None
    source_provider: str | None = None
    detail: str | None = None


def load_retrieval_config(config_path: Path = DEFAULT_CONFIG_PATH) -> RetrievalConfig:
    """Load legal PDF retrieval settings and storage paths from YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    ret = cfg["retrieval"]
    return RetrievalConfig(
        pdf_dir=Path(paths["pdf_dir"]),
        sqlite_db=Path(paths["sqlite_db"]),
        unpaywall_api_url=str(ret["unpaywall_api_url"]).rstrip("/"),
        unpaywall_email_env=str(ret["unpaywall_email_env"]),
        institutional_links_file=Path(ret["institutional_links_file"]),
        user_agent=str(ret["user_agent"]),
        request_timeout_s=float(ret["request_timeout_s"]),
        max_retries=int(ret["max_retries"]),
        rate_limit_rps=float(ret["rate_limit_rps"]),
        max_pdf_size_bytes=int(float(ret["max_pdf_size_mb"]) * 1024 * 1024),
    )


def find_git_root(start_path: Path) -> Path | None:
    """Return the enclosing Git repository root if start_path is inside one."""
    resolved = start_path.resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def ensure_outside_git(output_dir: Path, repo_root: Path | None = None) -> Path:
    """Verify that output_dir does not lie inside a Git working tree."""
    resolved_out = output_dir.resolve()
    git_root = repo_root.resolve() if repo_root is not None else find_git_root(resolved_out)
    if git_root is not None and resolved_out.is_relative_to(git_root):
        raise ValueError(
            f"PDF storage directory {resolved_out} must remain outside Git repo {git_root}."
        )
    return resolved_out


def sanitize_pdf_filename(paper_id: str) -> str:
    """Convert paper_id into a safe deterministic PDF filename."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id).strip("._")
    if not safe:
        safe = "paper"
    return f"{safe}.pdf"


def is_valid_pdf_bytes(data: bytes) -> bool:
    """Check whether downloaded bytes begin with a genuine PDF header."""
    if not data:
        return False
    return b"%PDF-" in data[:1024]


def load_institutional_links(path: Path) -> dict[str, str]:
    """Load optional user-supplied institutional PDF links keyed by paper_id or DOI."""
    if not path.exists():
        return {}
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("institutional_url") or row.get("url") or "").strip()
            if not url:
                continue
            pid = (row.get("paper_id") or "").strip()
            doi = normalize_doi(row.get("doi"))
            if pid:
                mapping[pid] = url
            if doi:
                mapping[doi] = url
                mapping[f"doi:{doi}"] = url
    return mapping


def _fetch_bytes_with_retry(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    rate_limiter: RateLimiter,
    max_retries: int,
) -> httpx.Response:
    @retry(
        retry=retry_if_exception_type((RetryableAPIError, httpx.TransportError)),
        stop=stop_after_attempt(max(1, max_retries)),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _do_get() -> httpx.Response:
        rate_limiter.wait()
        resp = client.get(url, headers=headers, follow_redirects=True)
        if resp.status_code in RETRYABLE_STATUS_CODES:
            raise RetryableAPIError(f"HTTP {resp.status_code} from {url}")
        return resp

    return _do_get()


def query_unpaywall(
    client: httpx.Client,
    doi: str,
    email: str,
    config: RetrievalConfig,
    rate_limiter: RateLimiter,
) -> list[str]:
    """Return legal OA PDF URLs reported by Unpaywall for a normalized DOI."""
    norm_doi = normalize_doi(doi)
    if not norm_doi or not email:
        return []
    url = f"{config.unpaywall_api_url}/{norm_doi}"
    headers = {"User-Agent": config.user_agent}

    @retry(
        retry=retry_if_exception_type((RetryableAPIError, httpx.TransportError)),
        stop=stop_after_attempt(max(1, config.max_retries)),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _do_query() -> dict[str, Any] | None:
        rate_limiter.wait()
        resp = client.get(url, params={"email": email}, headers=headers)
        if resp.status_code in RETRYABLE_STATUS_CODES:
            raise RetryableAPIError(f"HTTP {resp.status_code} from Unpaywall")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, dict) else None

    payload = _do_query()
    if not payload or not payload.get("is_oa"):
        return []

    candidates: list[str] = []
    best = payload.get("best_oa_location") or {}
    if best.get("url_for_pdf"):
        candidates.append(str(best["url_for_pdf"]))
    for loc in payload.get("oa_locations") or []:
        if isinstance(loc, dict) and loc.get("url_for_pdf"):
            pdf_url = str(loc["url_for_pdf"])
            if pdf_url not in candidates:
                candidates.append(pdf_url)
    return candidates


def _attempt_pdf_download(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    config: RetrievalConfig,
    rate_limiter: RateLimiter,
) -> tuple[str, str | None]:
    headers = {
        "User-Agent": config.user_agent,
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.1",
    }
    try:
        resp = _fetch_bytes_with_retry(
            client, url, headers, rate_limiter, config.max_retries
        )
    except Exception as exc:  # noqa: BLE001
        return "failed", str(exc)

    if resp.status_code in RESTRICTED_STATUS_CODES:
        return "restricted", f"HTTP {resp.status_code} access restricted"
    if resp.status_code >= 400:
        return "failed", f"HTTP {resp.status_code}"

    content = resp.content
    if len(content) > config.max_pdf_size_bytes:
        return "failed", f"PDF exceeded max size ({len(content)} bytes)"
    if not is_valid_pdf_bytes(content):
        content_type = resp.headers.get("content-type", "unknown")
        return "restricted", f"Non-PDF response ({content_type}); possible landing/paywall page"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(content)
    return "downloaded", None


def download_legal_pdf(
    doi: str | None,
    oa_url: str | None,
    output_dir: Path,
    *,
    paper_id: str | None = None,
    institutional_url: str | None = None,
    extra_oa_urls: Sequence[str] = (),
    unpaywall_email: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    client: httpx.Client | None = None,
) -> PdfDownloadResult:
    """Retrieve a legally accessible PDF without bypassing paywalls and store outside Git."""
    config = load_retrieval_config(config_path)
    safe_dir = ensure_outside_git(output_dir)
    norm_doi = normalize_doi(doi)
    resolved_paper_id = paper_id or make_paper_id(norm_doi, normalize_title(norm_doi or "paper"))
    dest_path = safe_dir / sanitize_pdf_filename(resolved_paper_id)

    if dest_path.exists() and is_valid_pdf_bytes(dest_path.read_bytes()[:1024]):
        return PdfDownloadResult(
            paper_id=resolved_paper_id,
            doi=norm_doi,
            status="downloaded",
            local_path=dest_path,
            source_url=institutional_url or oa_url,
            source_provider="local_cache",
            detail="Already downloaded and verified locally",
        )

    candidates: list[tuple[str, str]] = []
    if institutional_url:
        candidates.append(("institutional", institutional_url.strip()))
    for url_item in (oa_url, *extra_oa_urls):
        if url_item and url_item.strip():
            cleaned = url_item.strip()
            if all(existing_url != cleaned for _, existing_url in candidates):
                candidates.append(("metadata_oa", cleaned))

    rate_limiter = RateLimiter(config.rate_limit_rps)
    owns_client = client is None
    active_client = client or httpx.Client(timeout=config.request_timeout_s)

    try:
        email = unpaywall_email or os.getenv(config.unpaywall_email_env, "").strip()
        if norm_doi and email:
            try:
                for u_url in query_unpaywall(active_client, norm_doi, email, config, rate_limiter):
                    if all(existing_url != u_url for _, existing_url in candidates):
                        candidates.append(("unpaywall", u_url))
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Unpaywall lookup failed for %s: %s", norm_doi, exc)
        elif norm_doi and not email:
            LOGGER.info(
                "Skipping Unpaywall for %s: %s not configured.",
                norm_doi,
                config.unpaywall_email_env,
            )

        if not candidates:
            return PdfDownloadResult(
                paper_id=resolved_paper_id,
                doi=norm_doi,
                status="no_legal_link",
                detail="No institutional, metadata OA, or Unpaywall PDF link available",
            )

        last_status = "failed"
        last_url: str | None = None
        last_provider: str | None = None
        last_detail: str | None = None

        for provider, url in candidates:
            status, detail = _attempt_pdf_download(
                active_client, url, dest_path, config, rate_limiter
            )
            last_status, last_url, last_provider, last_detail = status, url, provider, detail
            if status == "downloaded":
                return PdfDownloadResult(
                    paper_id=resolved_paper_id,
                    doi=norm_doi,
                    status="downloaded",
                    local_path=dest_path,
                    source_url=url,
                    source_provider=provider,
                    detail="Downloaded and verified PDF header",
                )

        return PdfDownloadResult(
            paper_id=resolved_paper_id,
            doi=norm_doi,
            status=last_status,
            local_path=None,
            source_url=last_url,
            source_provider=last_provider,
            detail=last_detail,
        )
    finally:
        if owns_client:
            active_client.close()


def retrieve_pdfs_for_db(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    db_path: Path | None = None,
    output_dir: Path | None = None,
    limit: int | None = None,
    unpaywall_email: str | None = None,
    institutional_links: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> list[PdfDownloadResult]:
    """Retrieve legal PDFs for papers in SQLite and record retrieval status + source URL."""
    config = load_retrieval_config(config_path)
    target_db = db_path or config.sqlite_db
    target_dir = ensure_outside_git(output_dir or config.pdf_dir)

    links = load_institutional_links(config.institutional_links_file)
    if institutional_links:
        links.update(institutional_links)

    papers = list_papers(target_db, limit=limit)
    results: list[PdfDownloadResult] = []
    owns_client = client is None
    active_client = client or httpx.Client(timeout=config.request_timeout_s)

    try:
        for paper in papers:
            if paper.get("screening_status") == "excluded":
                continue
            pid = str(paper["paper_id"])
            doi = paper.get("doi")
            oa_url = paper.get("oa_pdf_url")
            raw_meta = json.loads(paper.get("raw_metadata_json") or "{}")
            extra_oa = [str(u) for u in (raw_meta.get("oa_pdf_candidates") or []) if u]
            inst_url = links.get(pid) or (links.get(str(doi)) if doi else None)

            res = download_legal_pdf(
                doi=doi,
                oa_url=oa_url,
                output_dir=target_dir,
                paper_id=pid,
                institutional_url=inst_url,
                extra_oa_urls=extra_oa,
                unpaywall_email=unpaywall_email,
                config_path=config_path,
                client=active_client,
            )
            update_paper_pdf_status(
                target_db,
                pid,
                pdf_status=res.status,
                pdf_local_path=str(res.local_path) if res.local_path else None,
                pdf_source_url=res.source_url,
            )
            results.append(res)
    finally:
        if owns_client:
            active_client.close()

    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for legal PDF retrieval across SQLite paper records."""
    parser = argparse.ArgumentParser(description="Legally retrieve MFC full-text PDFs.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--unpaywall-email", type=str, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    results = retrieve_pdfs_for_db(
        config_path=args.config,
        limit=args.limit,
        unpaywall_email=args.unpaywall_email,
    )
    summary: dict[str, int] = {}
    for res in results:
        summary[res.status] = summary.get(res.status, 0) + 1
    print(f"Processed {len(results)} papers: {summary}")
    for res in results:
        print(
            f"  - {res.paper_id}: status={res.status}, provider={res.source_provider}, "
            f"url={res.source_url}, detail={res.detail}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
