"""SQLite provenance store and verified-only CSV/Parquet export."""

from pathlib import Path


def initialize_database(db_path: Path) -> None:
    """Initialize SQLite tables for papers, experiments, measurements, and reviews (stub)."""
    raise NotImplementedError("Database layer will be implemented in extraction Phase 1.")
