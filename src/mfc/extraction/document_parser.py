"""Structured PDF parsing and OCR fallback preserving pages, tables, and figure IDs."""

from pathlib import Path


def parse_document(pdf_path: Path) -> dict[str, object]:
    """Parse sections, tables, figure captions, and references from a PDF (stub)."""
    raise NotImplementedError("Document parsing will be implemented in extraction Phase 3.")
