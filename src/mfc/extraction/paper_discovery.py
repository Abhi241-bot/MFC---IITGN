"""Academic metadata discovery and deduplication via OpenAlex, Crossref, Semantic Scholar."""

from __future__ import annotations

import argparse
import html
import logging
import os
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import yaml
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from mfc.extraction.database import (
    PaperRecord,
    export_prisma_candidates,
    normalize_doi,
    normalize_title,
    upsert_papers,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class RetryableAPIError(RuntimeError):
    """Raised when an academic metadata API returns a transient error."""


@dataclass(frozen=True)
class DiscoveryConfig:
    """Configuration for literature metadata discovery."""

    apis: tuple[str, ...]
    api_endpoints: dict[str, str]
    user_agent: str
    queries: tuple[str, ...]
    pilot_limit: int
    per_query_fetch_limit: int
    request_timeout_s: float
    max_retries: int
    rate_limit_rps: float
    sqlite_db: Path
    prisma_log: Path


@dataclass
class DiscoveryResult:
    """Summary and records returned by a paper discovery run."""

    records: list[PaperRecord]
    raw_count: int
    duplicates_collapsed: int
    db_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class RateLimiter:
    """Thread-safe per-interval rate limiter."""

    def __init__(self, rate_per_second: float) -> None:
        self._min_interval = 1.0 / rate_per_second if rate_per_second > 0 else 0.0
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        """Sleep as needed so consecutive calls respect rate_per_second."""
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


def load_discovery_config(config_path: Path = DEFAULT_CONFIG_PATH) -> DiscoveryConfig:
    """Load discovery settings and paths from YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    disc = cfg["discovery"]
    paths = cfg["paths"]
    return DiscoveryConfig(
        apis=tuple(disc["apis"]),
        api_endpoints=dict(disc["api_endpoints"]),
        user_agent=str(disc["user_agent"]),
        queries=tuple(disc["queries"]),
        pilot_limit=int(disc["pilot_limit"]),
        per_query_fetch_limit=int(disc.get("per_query_fetch_limit", disc["pilot_limit"])),
        request_timeout_s=float(disc["request_timeout_s"]),
        max_retries=int(disc["max_retries"]),
        rate_limit_rps=float(disc["rate_limit_rps"]),
        sqlite_db=Path(paths["sqlite_db"]),
        prisma_log=Path(paths["prisma_log"]),
    )


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Reconstruct plain-text abstract from OpenAlex inverted index representation."""
    if not inverted_index:
        return None
    positions: dict[int, str] = {}
    for token, idxs in inverted_index.items():
        for idx in idxs:
            positions[idx] = token
    if not positions:
        return None
    words = [positions[i] for i in sorted(positions)]
    text = " ".join(words).strip()
    return text or None


def strip_jats_xml(text: str | None) -> str | None:
    """Remove JATS/HTML markup from Crossref abstracts without inventing text."""
    if not text:
        return None
    cleaned = re.sub(
        r"</?(?:jats:)?(?:p|sec|title|list-item|br)[^>]*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def _get_json_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str],
    rate_limiter: RateLimiter,
    max_retries: int,
) -> dict[str, Any]:
    @retry(
        retry=retry_if_exception_type((RetryableAPIError, httpx.TransportError)),
        stop=stop_after_attempt(max(1, max_retries)),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _do_request() -> dict[str, Any]:
        rate_limiter.wait()
        response = client.get(url, params=params, headers=headers)
        if response.status_code in RETRYABLE_STATUS_CODES:
            raise RetryableAPIError(f"HTTP {response.status_code} from {url}")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object from {url}")
        return payload

    return _do_request()


def _parse_openalex_work(work: dict[str, Any]) -> PaperRecord | None:
    title = (work.get("display_name") or work.get("title") or "").strip()
    if not title:
        return None
    authors = tuple(
        a["author"]["display_name"].strip()
        for a in (work.get("authorships") or [])
        if isinstance(a, dict)
        and isinstance(a.get("author"), dict)
        and a["author"].get("display_name")
    )
    primary_loc = work.get("primary_location") or {}
    source = primary_loc.get("source") or {}
    best_oa = work.get("best_oa_location") or {}
    oa_info = work.get("open_access") or {}
    is_oa = oa_info.get("is_oa")
    landing_url = primary_loc.get("landing_page_url") or work.get("id")

    oa_candidates: list[str] = []
    for candidate in (
        best_oa.get("pdf_url"),
        *(
            loc.get("pdf_url")
            for loc in (work.get("locations") or [])
            if isinstance(loc, dict)
        ),
        oa_info.get("oa_url"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            url_s = candidate.strip()
            if url_s not in oa_candidates:
                oa_candidates.append(url_s)
    oa_pdf_url = oa_candidates[0] if oa_candidates else None

    return PaperRecord(
        title=title,
        authors=authors,
        doi=normalize_doi(work.get("doi")),
        year=work.get("publication_year"),
        abstract=reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
        journal=source.get("display_name"),
        publisher=source.get("host_organization_name"),
        landing_url=landing_url,
        oa_pdf_url=oa_pdf_url,
        is_open_access=bool(is_oa) if is_oa is not None else None,
        publication_type=work.get("type"),
        source_apis=("openalex",),
        raw_metadata={
            "openalex_id": work.get("id"),
            "cited_by_count": work.get("cited_by_count"),
            "oa_pdf_candidates": oa_candidates,
        },
    )


def _extract_crossref_year(item: dict[str, Any]) -> int | None:
    for field_name in ("published-print", "published-online", "issued", "created"):
        part = item.get(field_name) or {}
        date_parts = part.get("date-parts") or []
        if date_parts and isinstance(date_parts[0], list) and date_parts[0]:
            year_val = date_parts[0][0]
            if isinstance(year_val, int):
                return year_val
    return None


def _parse_crossref_item(item: dict[str, Any]) -> PaperRecord | None:
    titles = item.get("title") or []
    title = (titles[0] if titles else "").strip()
    if not title:
        return None

    authors_list: list[str] = []
    for author in item.get("author") or []:
        if not isinstance(author, dict):
            continue
        given = (author.get("given") or "").strip()
        family = (author.get("family") or "").strip()
        full = " ".join(part for part in (given, family) if part).strip()
        if not full:
            full = (author.get("name") or "").strip()
        if full:
            authors_list.append(full)

    journals = item.get("container-title") or []
    journal = journals[0].strip() if journals and journals[0] else None

    oa_pdf_url: str | None = None
    for link in item.get("link") or []:
        if (
            isinstance(link, dict)
            and link.get("content-type") == "application/pdf"
            and link.get("URL")
        ):
            oa_pdf_url = str(link["URL"])
            break

    return PaperRecord(
        title=title,
        authors=tuple(authors_list),
        doi=normalize_doi(item.get("DOI")),
        year=_extract_crossref_year(item),
        abstract=strip_jats_xml(item.get("abstract")),
        journal=journal,
        publisher=item.get("publisher"),
        landing_url=item.get("URL"),
        oa_pdf_url=oa_pdf_url,
        is_open_access=None,
        publication_type=item.get("type"),
        source_apis=("crossref",),
        raw_metadata={"crossref_type": item.get("type")},
    )


def _parse_semantic_scholar_item(item: dict[str, Any]) -> PaperRecord | None:
    title = (item.get("title") or "").strip()
    if not title:
        return None
    authors = tuple(
        a["name"].strip()
        for a in (item.get("authors") or [])
        if isinstance(a, dict) and a.get("name")
    )
    ext_ids = item.get("externalIds") or {}
    journal_info = item.get("journal") or {}
    oa_pdf = item.get("openAccessPdf") or {}
    pub_types = item.get("publicationTypes") or []
    pub_type = ", ".join(str(t) for t in pub_types) if pub_types else None
    is_oa = item.get("isOpenAccess")

    return PaperRecord(
        title=title,
        authors=authors,
        doi=normalize_doi(ext_ids.get("DOI")),
        year=item.get("year"),
        abstract=(item.get("abstract") or "").strip() or None,
        journal=journal_info.get("name") or item.get("venue") or None,
        publisher=None,
        landing_url=item.get("url"),
        oa_pdf_url=oa_pdf.get("url"),
        is_open_access=bool(is_oa) if is_oa is not None else None,
        publication_type=pub_type,
        source_apis=("semantic_scholar",),
        raw_metadata={"semantic_scholar_id": item.get("paperId")},
    )


def fetch_openalex(
    client: httpx.Client,
    query: str,
    limit: int,
    config: DiscoveryConfig,
    rate_limiter: RateLimiter,
    *,
    oa_only: bool = False,
    sort_by: str | None = None,
) -> list[PaperRecord]:
    """Search OpenAlex works for a query."""
    endpoint = config.api_endpoints["openalex"]
    filters = ["type:article"]
    if oa_only:
        filters.append("is_oa:true")
    search_term = query
    if "microbial fuel cell" in query.lower():
        filters.append('title_and_abstract.search:"microbial fuel cell"')
        remainder = re.sub(r"microbial\s+fuel\s+cells?", "", query, flags=re.IGNORECASE).strip()
        if remainder:
            search_term = remainder

    params: dict[str, Any] = {
        "search": search_term,
        "per-page": limit,
        "filter": ",".join(filters),
    }
    if sort_by:
        params["sort"] = sort_by
    mailto = os.getenv("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    headers = {"User-Agent": config.user_agent}
    payload = _get_json_with_retry(
        client, endpoint, params, headers, rate_limiter, config.max_retries
    )
    records: list[PaperRecord] = []
    for work in payload.get("results") or []:
        parsed = _parse_openalex_work(work)
        if parsed is not None:
            records.append(parsed)
    return records


def fetch_crossref(
    client: httpx.Client,
    query: str,
    limit: int,
    config: DiscoveryConfig,
    rate_limiter: RateLimiter,
) -> list[PaperRecord]:
    """Search Crossref works for a query."""
    endpoint = config.api_endpoints["crossref"]
    params: dict[str, Any] = {
        "query": query,
        "rows": limit,
        "filter": "type:journal-article",
    }
    mailto = os.getenv("CROSSREF_MAILTO")
    if mailto:
        params["mailto"] = mailto
    headers = {"User-Agent": config.user_agent}
    payload = _get_json_with_retry(
        client, endpoint, params, headers, rate_limiter, config.max_retries
    )
    message = payload.get("message") or {}
    records: list[PaperRecord] = []
    for item in message.get("items") or []:
        parsed = _parse_crossref_item(item)
        if parsed is not None:
            records.append(parsed)
    return records


def fetch_semantic_scholar(
    client: httpx.Client,
    query: str,
    limit: int,
    config: DiscoveryConfig,
    rate_limiter: RateLimiter,
) -> list[PaperRecord]:
    """Search Semantic Scholar paper graph for a query."""
    endpoint = config.api_endpoints["semantic_scholar"]
    params: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "fields": (
            "title,authors,externalIds,year,abstract,venue,journal,"
            "publicationTypes,url,isOpenAccess,openAccessPdf"
        ),
    }
    headers = {"User-Agent": config.user_agent}
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    payload = _get_json_with_retry(
        client, endpoint, params, headers, rate_limiter, config.max_retries
    )
    records: list[PaperRecord] = []
    for item in payload.get("data") or []:
        parsed = _parse_semantic_scholar_item(item)
        if parsed is not None:
            records.append(parsed)
    return records


def _merge_records(base: PaperRecord, incoming: PaperRecord) -> PaperRecord:
    merged_sources = tuple(sorted({*base.source_apis, *incoming.source_apis}))
    merged_authors = base.authors if base.authors else incoming.authors
    merged_doi = base.doi or incoming.doi

    merged_abstract = base.abstract or incoming.abstract
    if base.abstract and incoming.abstract and len(incoming.abstract) > len(base.abstract):
        merged_abstract = incoming.abstract

    merged_oa = base.is_open_access
    if merged_oa is None:
        merged_oa = incoming.is_open_access
    elif incoming.is_open_access is True:
        merged_oa = True

    merged_raw = {**incoming.raw_metadata, **base.raw_metadata}
    return replace(
        base,
        authors=merged_authors,
        doi=merged_doi,
        year=base.year if base.year is not None else incoming.year,
        abstract=merged_abstract,
        journal=base.journal or incoming.journal,
        publisher=base.publisher or incoming.publisher,
        landing_url=base.landing_url or incoming.landing_url,
        oa_pdf_url=base.oa_pdf_url or incoming.oa_pdf_url,
        is_open_access=merged_oa,
        publication_type=base.publication_type or incoming.publication_type,
        source_apis=merged_sources,
        raw_metadata=merged_raw,
    )


def deduplicate_papers(records: Sequence[PaperRecord]) -> tuple[list[PaperRecord], int]:
    """Deduplicate by normalized DOI first, then normalized title + year.

    Title matches never merge two distinct DOIs or two different known publication years.
    """
    deduped: list[PaperRecord] = []
    doi_index: dict[str, int] = {}
    title_index: dict[str, int] = {}
    duplicates_collapsed = 0

    for record in records:
        norm_doi = normalize_doi(record.doi)
        norm_title = normalize_title(record.title)
        if not norm_title:
            continue
        cleaned_record = replace(record, doi=norm_doi)

        match_idx: int | None = None
        if norm_doi and norm_doi in doi_index:
            match_idx = doi_index[norm_doi]
        elif norm_title in title_index:
            candidate_idx = title_index[norm_title]
            existing_doi = deduped[candidate_idx].doi
            existing_year = deduped[candidate_idx].year
            same_doi_or_unknown = not norm_doi or not existing_doi or norm_doi == existing_doi
            same_year_or_unknown = (
                record.year is None or existing_year is None or record.year == existing_year
            )
            if same_doi_or_unknown and same_year_or_unknown:
                match_idx = candidate_idx

        if match_idx is None:
            idx = len(deduped)
            deduped.append(cleaned_record)
            if norm_doi:
                doi_index[norm_doi] = idx
            title_index.setdefault(norm_title, idx)
        else:
            merged = _merge_records(deduped[match_idx], cleaned_record)
            deduped[match_idx] = merged
            if merged.doi:
                doi_index[merged.doi] = match_idx
            duplicates_collapsed += 1

    return deduped, duplicates_collapsed


_API_FETCHERS = {
    "openalex": fetch_openalex,
    "crossref": fetch_crossref,
    "semantic_scholar": fetch_semantic_scholar,
}


def discover_papers(
    queries: Sequence[str] | None = None,
    limit_per_query: int | None = None,
    apis: Sequence[str] | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    db_path: Path | None = None,
    max_total_papers: int | None = None,
    client: httpx.Client | None = None,
    oa_only: bool = False,
    sort_by: str | None = None,
) -> DiscoveryResult:
    """Query configured metadata APIs, deduplicate results, and optionally store in SQLite."""
    config = load_discovery_config(config_path)
    selected_queries = list(queries) if queries is not None else list(config.queries)
    selected_apis = list(apis) if apis is not None else list(config.apis)
    fetch_limit = (
        limit_per_query if limit_per_query is not None else config.per_query_fetch_limit
    )

    for api_name in selected_apis:
        if api_name not in _API_FETCHERS:
            raise ValueError(f"Unsupported discovery API: {api_name}")

    rate_limiter = RateLimiter(config.rate_limit_rps)
    raw_records: list[PaperRecord] = []
    errors: list[str] = []

    owns_client = client is None
    active_client = client or httpx.Client(timeout=config.request_timeout_s)
    try:
        for query in selected_queries:
            for api_name in selected_apis:
                fetcher = _API_FETCHERS[api_name]
                try:
                    if api_name == "openalex":
                        hits = fetch_openalex(
                            active_client,
                            query,
                            fetch_limit,
                            config,
                            rate_limiter,
                            oa_only=oa_only,
                            sort_by=sort_by,
                        )
                    else:
                        hits = fetcher(active_client, query, fetch_limit, config, rate_limiter)
                    raw_records.extend(hits)
                except Exception as exc:  # noqa: BLE001 - isolate per-API failure
                    msg = f"{api_name} failed for query {query!r}: {exc}"
                    LOGGER.warning(msg)
                    errors.append(msg)
    finally:
        if owns_client:
            active_client.close()

    deduped, duplicates_collapsed = deduplicate_papers(raw_records)
    if sort_by == "cited_by_count:desc":
        deduped.sort(
            key=lambda r: int((r.raw_metadata or {}).get("cited_by_count") or 0),
            reverse=True,
        )
    if max_total_papers is not None:
        deduped = deduped[:max_total_papers]

    db_counts: dict[str, int] = {}
    if db_path is not None:
        db_counts = upsert_papers(db_path, deduped)

    return DiscoveryResult(
        records=deduped,
        raw_count=len(raw_records),
        duplicates_collapsed=duplicates_collapsed,
        db_counts=db_counts,
        errors=errors,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for paper discovery and SQLite storage."""
    parser = argparse.ArgumentParser(description="Discover MFC literature metadata.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum deduplicated papers to retain/store (defaults to discovery.pilot_limit).",
    )
    parser.add_argument(
        "--per-query",
        type=int,
        default=None,
        help="Results fetched per query per API.",
    )
    parser.add_argument(
        "--apis",
        nargs="+",
        default=None,
        help="Optional subset of discovery APIs (e.g. openalex crossref).",
    )
    parser.add_argument(
        "--oa-only",
        action="store_true",
        help="Filter OpenAlex results to open-access works (is_oa:true).",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        default=None,
        help="OpenAlex sort key (e.g. cited_by_count:desc).",
    )
    parser.add_argument(
        "--sync-prisma",
        action="store_true",
        help="Update docs/prisma_log.csv with newly discovered candidate records.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_discovery_config(args.config)
    max_total = args.limit if args.limit is not None else config.pilot_limit

    result = discover_papers(
        limit_per_query=args.per_query,
        apis=args.apis,
        config_path=args.config,
        db_path=config.sqlite_db,
        max_total_papers=max_total,
        oa_only=args.oa_only,
        sort_by=args.sort_by,
    )
    print(
        f"Discovered {result.raw_count} raw records, collapsed {result.duplicates_collapsed} "
        f"duplicates, stored {len(result.records)} papers in {config.sqlite_db} "
        f"({result.db_counts})."
    )
    if result.errors:
        print(f"API warnings ({len(result.errors)}):")
        for err in result.errors:
            print(f"  - {err}")

    if args.sync_prisma:
        exported = export_prisma_candidates(config.sqlite_db, config.prisma_log)
        print(f"Synced {exported} candidate records to {config.prisma_log}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
