"""Academic metadata discovery and deduplication via OpenAlex, Crossref, Semantic Scholar."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PaperRecord:
    """Discovered bibliographic metadata record."""

    title: str
    doi: str | None = None
    year: int | None = None
    journal: str | None = None
    publisher: str | None = None
    abstract: str | None = None
    landing_url: str | None = None
    is_open_access: bool | None = None


def discover_papers(queries: list[str], limit_per_query: int = 5) -> list[PaperRecord]:
    """Query metadata APIs and return deduplicated candidate records (stub)."""
    raise NotImplementedError("Paper discovery will be implemented in extraction Phase 1.")
