"""Checkpointed end-to-end literature discovery and extraction orchestration."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

from mfc.extraction.data_validator import validate_database_experiments
from mfc.extraction.database import (
    export_prisma_candidates,
    export_verified_observations,
    get_checkpoint,
    initialize_database,
    list_experiments,
    list_papers,
    list_unresolved_issues,
    update_paper_pdf_status,
    upsert_checkpoint,
)
from mfc.extraction.document_parser import parse_document
from mfc.extraction.figure_extractor import extract_figures
from mfc.extraction.llm_extractor import LLMProvider, extract_experiments, load_extraction_config
from mfc.extraction.paper_discovery import discover_papers
from mfc.extraction.pdf_downloader import (
    download_legal_pdf,
    ensure_outside_git,
    load_institutional_links,
    load_retrieval_config,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
STAGE_ORDER: tuple[str, ...] = (
    "discovered",
    "pdf_retrieved",
    "parsed",
    "extracted",
    "validated",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the end-to-end extraction pipeline."""

    sqlite_db: Path
    pdf_dir: Path
    prisma_log: Path
    data_processed: Path
    parsed_cache_dir: Path
    figure_output_dir: Path
    checkpoint_file: Path
    log_file: Path
    pilot_limit: int
    extract_figures: bool
    require_llm: bool
    sync_prisma: bool


@dataclass
class PipelineSummary:
    """Execution summary returned by `run_pipeline`."""

    discovered_raw: int = 0
    duplicates_collapsed: int = 0
    papers_processed: int = 0
    papers_skipped_completed: int = 0
    pdfs_downloaded: int = 0
    pdfs_unavailable_or_restricted: int = 0
    parsed_from_cache: int = 0
    parsed_fresh: int = 0
    figures_prepared: int = 0
    experiments_extracted: int = 0
    flagged_experiments: int = 0
    flagged_measurements: int = 0
    verified_exported_rows: int = 0
    pending_human_review_experiments: int = 0
    pending_human_review_measurements: int = 0
    errors: list[str] = field(default_factory=list)


def load_pipeline_config(config_path: Path = DEFAULT_CONFIG_PATH) -> PipelineConfig:
    """Load end-to-end orchestration paths and flags from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    disc = cfg["discovery"]
    parsing = cfg["parsing"]
    figures = cfg["figures"]
    pipe = cfg["pipeline"]
    return PipelineConfig(
        sqlite_db=Path(paths["sqlite_db"]),
        pdf_dir=Path(paths["pdf_dir"]),
        prisma_log=Path(paths["prisma_log"]),
        data_processed=Path(paths["data_processed"]),
        parsed_cache_dir=Path(parsing["parsed_cache_dir"]),
        figure_output_dir=Path(figures["output_dir"]),
        checkpoint_file=Path(pipe["checkpoint_file"]),
        log_file=Path(pipe["log_file"]),
        pilot_limit=int(disc["pilot_limit"]),
        extract_figures=bool(pipe["extract_figures"]),
        require_llm=bool(pipe["require_llm"]),
        sync_prisma=bool(pipe["sync_prisma"]),
    )


def _configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("mfc.extraction")
    if not any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
        for h in root.handlers
    ):
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(fh)
    root.setLevel(logging.INFO)


def _safe_cache_name(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id).strip("._") or "paper"


def _write_run_checkpoint(checkpoint_file: Path, data: dict[str, Any]) -> None:
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _stage_rank(stage: str | None) -> int:
    if stage not in STAGE_ORDER:
        return -1
    return STAGE_ORDER.index(stage)


def run_pipeline(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    limit: int | None = None,
    queries: Sequence[str] | None = None,
    apis: Sequence[str] | None = None,
    resume: bool = True,
    force: bool = False,
    skip_discovery: bool = False,
    unpaywall_email: str | None = None,
    institutional_links: dict[str, str] | None = None,
    http_client: httpx.Client | None = None,
    llm_provider: LLMProvider | Callable[[str, str], str] | None = None,
    parse_backend: str | None = None,
) -> PipelineSummary:
    """Execute discovery -> retrieval -> parsing -> extraction -> validation -> export gate."""
    cfg = load_pipeline_config(config_path)
    _configure_logging(cfg.log_file)
    initialize_database(cfg.sqlite_db)
    safe_pdf_dir = ensure_outside_git(cfg.pdf_dir)
    safe_fig_dir = ensure_outside_git(cfg.figure_output_dir)
    max_papers = limit if limit is not None else cfg.pilot_limit

    summary = PipelineSummary()

    # 1. Paper discovery + deduplication (incremental upsert)
    if not skip_discovery:
        disc_res = discover_papers(
            queries=queries,
            apis=apis,
            config_path=config_path,
            db_path=cfg.sqlite_db,
            max_total_papers=max_papers,
            client=http_client,
        )
        summary.discovered_raw = disc_res.raw_count
        summary.duplicates_collapsed = disc_res.duplicates_collapsed
        summary.errors.extend(disc_res.errors)
        if cfg.sync_prisma:
            export_prisma_candidates(cfg.sqlite_db, cfg.prisma_log)

    # Load retrieval & LLM config
    ret_cfg = load_retrieval_config(config_path)
    links = load_institutional_links(ret_cfg.institutional_links_file)
    if institutional_links:
        links.update(institutional_links)
    ext_cfg = load_extraction_config(config_path)
    llm_configured = llm_provider is not None or bool(ext_cfg.llm_model)

    papers = list_papers(cfg.sqlite_db, limit=max_papers)
    for paper in papers:
        pid = str(paper["paper_id"])
        if paper.get("screening_status") == "excluded":
            LOGGER.info("Skipping excluded paper %s", pid)
            summary.papers_skipped_completed += 1
            continue

        ckpt = None if force else get_checkpoint(cfg.sqlite_db, pid)
        last_stage = ckpt["last_stage"] if (resume and ckpt) else None
        last_status = ckpt["stage_status"] if (resume and ckpt) else None

        if resume and last_stage == "validated" and last_status == "completed":
            summary.papers_skipped_completed += 1
            continue

        summary.papers_processed += 1
        _write_run_checkpoint(
            cfg.checkpoint_file,
            {"active_paper_id": pid, "last_stage": last_stage, "status": "in_progress"},
        )

        # 2. Legal PDF retrieval (outside Git)
        local_pdf_path: Path | None = (
            Path(paper["pdf_local_path"]) if paper.get("pdf_local_path") else None
        )
        missing_cached_pdf = paper.get("pdf_status") == "downloaded" and (
            not local_pdf_path or not local_pdf_path.exists()
        )
        if (
            force
            or _stage_rank(last_stage) < _stage_rank("pdf_retrieved")
            or missing_cached_pdf
        ):
            doi_key = str(paper["doi"]) if paper.get("doi") else ""
            inst_url = links.get(pid) or (links.get(doi_key) if doi_key else None)
            raw_meta = json.loads(paper.get("raw_metadata_json") or "{}")
            extra_oa = [str(u) for u in (raw_meta.get("oa_pdf_candidates") or []) if u]
            dl_res = download_legal_pdf(
                doi=paper.get("doi"),
                oa_url=paper.get("oa_pdf_url"),
                output_dir=safe_pdf_dir,
                paper_id=pid,
                institutional_url=inst_url,
                extra_oa_urls=extra_oa,
                unpaywall_email=unpaywall_email,
                config_path=config_path,
                client=http_client,
            )
            update_paper_pdf_status(
                cfg.sqlite_db,
                pid,
                pdf_status=dl_res.status,
                pdf_local_path=str(dl_res.local_path) if dl_res.local_path else None,
                pdf_source_url=dl_res.source_url,
            )
            local_pdf_path = dl_res.local_path
            if dl_res.status == "downloaded":
                summary.pdfs_downloaded += 1
                upsert_checkpoint(
                    cfg.sqlite_db,
                    paper_id=pid,
                    last_stage="pdf_retrieved",
                    stage_status="completed",
                )
            else:
                summary.pdfs_unavailable_or_restricted += 1
                upsert_checkpoint(
                    cfg.sqlite_db,
                    paper_id=pid,
                    last_stage="pdf_retrieved",
                    stage_status="skipped",
                    error_message=dl_res.detail,
                )
                continue
        elif paper.get("pdf_status") != "downloaded":
            summary.pdfs_unavailable_or_restricted += 1
            continue

        if local_pdf_path is None or not local_pdf_path.exists():
            continue

        # 3. Document parsing & figure prep (with JSON cache)
        cache_path = cfg.parsed_cache_dir / f"{_safe_cache_name(pid)}.json"
        parsed_doc: dict[str, Any]
        if not force and cache_path.exists():
            parsed_doc = json.loads(cache_path.read_text(encoding="utf-8"))
            summary.parsed_from_cache += 1
        else:
            try:
                parsed_doc = parse_document(
                    local_pdf_path, backend=parse_backend, config_path=config_path
                )
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(parsed_doc, indent=2), encoding="utf-8")
                summary.parsed_fresh += 1
                if cfg.extract_figures:
                    figs = extract_figures(
                        local_pdf_path,
                        safe_fig_dir,
                        parsed_document=parsed_doc,
                        paper_id=pid,
                        config_path=config_path,
                    )
                    summary.figures_prepared += len(figs)
            except Exception as exc:  # noqa: BLE001
                msg = f"Parsing failed for {pid}: {exc}"
                LOGGER.exception(msg)
                summary.errors.append(msg)
                upsert_checkpoint(
                    cfg.sqlite_db,
                    paper_id=pid,
                    last_stage="parsed",
                    stage_status="failed",
                    error_message=str(exc),
                )
                continue

        upsert_checkpoint(
            cfg.sqlite_db,
            paper_id=pid,
            last_stage="parsed",
            stage_status="completed",
            parsed_cache_path=str(cache_path),
        )

        # 4. LLM structured extraction
        existing_exps = list_experiments(cfg.sqlite_db, paper_id=pid)
        if not force and _stage_rank(last_stage) >= _stage_rank("extracted") and existing_exps:
            LOGGER.info("Using previously extracted experiments for %s", pid)
        elif not llm_configured:
            if cfg.require_llm:
                raise ValueError(
                    "LLM extraction required (pipeline.require_llm=true) but no "
                    "extraction.llm_model or llm_provider is configured."
                )
            LOGGER.info("Skipping LLM extraction for %s: llm_model not configured.", pid)
            upsert_checkpoint(
                cfg.sqlite_db,
                paper_id=pid,
                last_stage="extracted",
                stage_status="skipped",
                parsed_cache_path=str(cache_path),
                error_message="No LLM model configured",
            )
            continue
        else:
            try:
                extracted = extract_experiments(
                    parsed_doc,
                    paper_id=pid,
                    doi=paper.get("doi"),
                    provider=llm_provider,
                    db_path=cfg.sqlite_db,
                    config_path=config_path,
                )
                summary.experiments_extracted += len(extracted)
                upsert_checkpoint(
                    cfg.sqlite_db,
                    paper_id=pid,
                    last_stage="extracted",
                    stage_status="completed",
                    parsed_cache_path=str(cache_path),
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"LLM extraction failed for {pid}: {exc}"
                LOGGER.exception(msg)
                summary.errors.append(msg)
                upsert_checkpoint(
                    cfg.sqlite_db,
                    paper_id=pid,
                    last_stage="extracted",
                    stage_status="failed",
                    parsed_cache_path=str(cache_path),
                    error_message=str(exc),
                )
                continue

    # 5. Non-destructive validation across stored experiments
    val_summary = validate_database_experiments(cfg.sqlite_db, config_path=config_path)
    summary.flagged_experiments = val_summary["flagged_experiments"]
    summary.flagged_measurements = val_summary["flagged_measurements"]
    for exp_rec in val_summary["records"]:
        pid = str(exp_rec["paper_id"])
        upsert_checkpoint(
            cfg.sqlite_db,
            paper_id=pid,
            last_stage="validated",
            stage_status="completed",
        )

    # 6. Human verification gate + verified-only export
    unresolved = list_unresolved_issues(cfg.sqlite_db)
    summary.pending_human_review_experiments = len(unresolved["experiments"])
    summary.pending_human_review_measurements = len(unresolved["measurements"])

    verified_df = export_verified_observations(
        cfg.sqlite_db,
        csv_path=cfg.data_processed / "verified_observations.csv",
        parquet_path=cfg.data_processed / "verified_observations.parquet",
    )
    summary.verified_exported_rows = len(verified_df)

    _write_run_checkpoint(
        cfg.checkpoint_file,
        {
            "status": "completed",
            "verified_exported_rows": summary.verified_exported_rows,
            "pending_human_review_experiments": summary.pending_human_review_experiments,
            "pending_human_review_measurements": summary.pending_human_review_measurements,
        },
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the checkpointed literature extraction pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the MFC literature discovery, extraction, and validation pipeline."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-discovery", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--unpaywall-email", type=str, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    summary = run_pipeline(
        config_path=args.config,
        limit=args.limit,
        skip_discovery=args.skip_discovery,
        resume=not args.no_resume,
        force=args.force,
        unpaywall_email=args.unpaywall_email,
    )
    print(f"Pipeline summary: {summary}")
    if (
        summary.pending_human_review_experiments > 0
        or summary.pending_human_review_measurements > 0
    ):
        print(
            "Human verification required before model training. Launch dashboard:\n"
            "  streamlit run src/mfc/extraction/review_dashboard.py"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
