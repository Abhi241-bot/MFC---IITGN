"""Legal open-access and user-authorized PDF retrieval stored outside Git."""

from pathlib import Path


def download_legal_pdf(
    doi: str | None,
    oa_url: str | None,
    output_dir: Path,
) -> Path | None:
    """Retrieve a legally accessible PDF without bypassing paywalls (stub)."""
    raise NotImplementedError("Legal PDF retrieval will be implemented in extraction Phase 2.")
