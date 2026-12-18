"""Phase 7 end-to-end tests for checkpointed, resumable, incremental pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import pymupdf
import yaml

from mfc.extraction.database import (
    get_checkpoint,
    list_experiments,
    review_experiment,
    review_measurement,
    update_paper_screening,
)
from mfc.extraction.pipeline import run_pipeline


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _write_test_config(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "pipeline_cfg.yaml"
    cfg = {
        "project": {"name": "mfc-pinn-test", "seed": 42},
        "paths": {
            "data_raw": str(tmp_path / "raw"),
            "data_search": str(tmp_path / "raw/search"),
            "data_interim": str(tmp_path / "interim"),
            "data_processed": str(tmp_path / "processed"),
            "vocab_dir": str(tmp_path / "vocab"),
            "prisma_log": str(tmp_path / "prisma_log.csv"),
            "pdf_dir": str(tmp_path / "external_pdfs"),
            "sqlite_db": str(tmp_path / "interim/mfc.sqlite"),
            "results_dir": str(tmp_path / "results"),
        },
        "discovery": {
            "apis": ["openalex"],
            "api_endpoints": {
                "openalex": "https://api.openalex.org/works",
                "crossref": "https://api.crossref.org/works",
                "semantic_scholar": "https://api.semanticscholar.org/graph/v1/paper/search",
            },
            "user_agent": "mfc-test/0.1",
            "queries": ["microbial fuel cell power density"],
            "pilot_limit": 5,
            "per_query_fetch_limit": 5,
            "request_timeout_s": 10,
            "max_retries": 2,
            "rate_limit_rps": 100.0,
        },
        "retrieval": {
            "unpaywall_api_url": "https://api.unpaywall.org/v2",
            "unpaywall_email_env": "UNPAYWALL_EMAIL",
            "institutional_links_file": str(tmp_path / "institutional_links.csv"),
            "user_agent": "mfc-test/0.1",
            "request_timeout_s": 10,
            "max_retries": 2,
            "rate_limit_rps": 100.0,
            "max_pdf_size_mb": 50,
        },
        "parsing": {
            "preferred_backend": "pymupdf",
            "min_chars_per_page_for_text": 20,
            "ocr_dpi": 150,
            "parsed_cache_dir": str(tmp_path / "interim/parsed"),
        },
        "figures": {
            "output_dir": str(tmp_path / "external_pdfs/figures"),
            "render_dpi": 150,
            "polarization_keywords": ["polarization"],
            "power_density_keywords": ["power density"],
            "voltage_current_keywords": ["voltage-current"],
        },
        "extraction": {
            "llm_provider": "custom",
            "llm_model": "mock-model",
            "temperature": 0.0,
            "max_tokens": 2048,
            "max_retries": 2,
            "low_confidence_threshold": 0.7,
            "require_human_approval": True,
        },
        "validation": {
            "coulombic_efficiency_bounds": [0.0, 100.0],
            "cod_removal_bounds": [0.0, 100.0],
            "cod_mg_l_bounds": [0.0, 200000.0],
            "ocv_plausible_bounds_v": [0.05, 1.5],
            "ph_bounds": [0.0, 14.0],
            "temperature_c_bounds": [0.0, 100.0],
            "pmax_mw_m2_bounds": [0.0, 50000.0],
            "pmax_w_m3_bounds": [0.0, 5000.0],
            "vip_upper_tolerance": 0.25,
            "vip_lower_factor": 0.05,
        },
        "pipeline": {
            "checkpoint_file": str(tmp_path / "interim/pipeline_checkpoint.json"),
            "log_file": str(tmp_path / "interim/pipeline.log"),
            "extract_figures": True,
            "require_llm": True,
            "sync_prisma": True,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def _llm_json_for_paper(pmax: float, label: str) -> str:
    payload = {
        "is_primary_experimental_study": True,
        "experiments": [
            {
                "experiment_label": label,
                "pmax_basis": "anode_area",
                "pmax_measurement_method": "polarization_curve",
                "reactor_configuration": {
                    "raw_value": "single-chamber",
                    "reported": True,
                    "page_number": 1,
                    "source_location": "Abstract",
                    "source_text": "Single-chamber MFC fed with acetate.",
                    "extraction_confidence": 0.95,
                },
                "substrate": {
                    "raw_value": "acetate",
                    "reported": True,
                    "page_number": 1,
                    "source_location": "Abstract",
                    "source_text": "Single-chamber MFC fed with acetate.",
                    "extraction_confidence": 0.95,
                },
                "maximum_power_density": {
                    "raw_value": str(pmax),
                    "raw_numeric": pmax,
                    "raw_unit": "mW/m2",
                    "reported": True,
                    "page_number": 1,
                    "source_location": "Results",
                    "source_text": f"Maximum power density reached {pmax} mW/m2.",
                    "extraction_confidence": 0.95,
                },
            }
        ],
    }
    return json.dumps(payload)


def test_end_to_end_pipeline_checkpoint_resume_incremental_and_export(tmp_path: Path) -> None:
    """Runs full pipeline with interruption recovery, caching, incremental paper, and export."""
    cfg_path = _write_test_config(tmp_path)
    pdf1 = _make_pdf_bytes(
        "Abstract\nSingle-chamber MFC fed with acetate. Maximum power density reached 400 mW/m2.\n"
        "Fig. 1 Polarization and power density curve."
    )
    pdf2 = _make_pdf_bytes(
        "Abstract\nSingle-chamber MFC fed with acetate. Maximum power density reached 520 mW/m2."
    )
    pdf3 = _make_pdf_bytes(
        "Abstract\nSingle-chamber MFC fed with acetate. Maximum power density reached 610 mW/m2."
    )

    discovery_batch = {"include_third": False}

    def http_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.openalex.org" in url:
            works = [
                {
                    "id": "https://openalex.org/W1",
                    "display_name": "MFC Study One",
                    "doi": "10.1000/pipe.1",
                    "publication_year": 2022,
                    "open_access": {"is_oa": True, "oa_url": "https://oa.example/p1.pdf"},
                    "best_oa_location": {"pdf_url": "https://oa.example/p1.pdf"},
                },
                {
                    "id": "https://openalex.org/W2",
                    "display_name": "MFC Study Two",
                    "doi": "10.1000/pipe.2",
                    "publication_year": 2023,
                    "open_access": {"is_oa": True, "oa_url": "https://oa.example/p2.pdf"},
                    "best_oa_location": {"pdf_url": "https://oa.example/p2.pdf"},
                },
            ]
            if discovery_batch["include_third"]:
                works.append(
                    {
                        "id": "https://openalex.org/W3",
                        "display_name": "MFC Study Three",
                        "doi": "10.1000/pipe.3",
                        "publication_year": 2024,
                        "open_access": {"is_oa": True, "oa_url": "https://oa.example/p3.pdf"},
                        "best_oa_location": {"pdf_url": "https://oa.example/p3.pdf"},
                    }
                )
            return httpx.Response(200, json={"results": works})
        if url == "https://oa.example/p1.pdf":
            return httpx.Response(200, content=pdf1)
        if url == "https://oa.example/p2.pdf":
            return httpx.Response(200, content=pdf2)
        if url == "https://oa.example/p3.pdf":
            return httpx.Response(200, content=pdf3)
        return httpx.Response(404)

    fail_state = {"fail_p2": True}

    def flaky_llm(system_prompt: str, user_prompt: str) -> str:
        if "doi:10.1000/pipe.2" in user_prompt and fail_state["fail_p2"]:
            raise RuntimeError("Simulated LLM outage on paper 2")
        if "doi:10.1000/pipe.1" in user_prompt:
            return _llm_json_for_paper(400.0, "Exp 1")
        if "doi:10.1000/pipe.2" in user_prompt:
            return _llm_json_for_paper(520.0, "Exp 2")
        return _llm_json_for_paper(610.0, "Exp 3")

    db_path = tmp_path / "interim/mfc.sqlite"

    with httpx.Client(transport=httpx.MockTransport(http_handler)) as client:
        # Run 1: Paper 1 completes; Paper 2 parses + caches, then fails at LLM extraction
        sum1 = run_pipeline(
            cfg_path,
            http_client=client,
            llm_provider=flaky_llm,
            parse_backend="pymupdf",
        )
        assert sum1.papers_processed == 2
        assert sum1.pdfs_downloaded == 2
        assert sum1.parsed_fresh == 2
        assert sum1.figures_prepared == 1
        assert sum1.experiments_extracted == 1
        assert len(sum1.errors) == 1
        assert sum1.verified_exported_rows == 0  # Human verification gate!
        assert (tmp_path / "interim/pipeline.log").exists()
        assert (tmp_path / "interim/pipeline_checkpoint.json").exists()

        ckpt1 = get_checkpoint(db_path, "doi:10.1000/pipe.1")
        ckpt2 = get_checkpoint(db_path, "doi:10.1000/pipe.2")
        assert ckpt1 is not None and ckpt1["last_stage"] == "validated"
        assert ckpt2 is not None and ckpt2["last_stage"] == "extracted"
        assert ckpt2["stage_status"] == "failed"

        # Run 2 (Resume after outage): Paper 1 skipped; Paper 2 loads parsed cache & completes
        fail_state["fail_p2"] = False
        sum2 = run_pipeline(
            cfg_path,
            skip_discovery=True,
            resume=True,
            http_client=client,
            llm_provider=flaky_llm,
            parse_backend="pymupdf",
        )
        assert sum2.papers_skipped_completed == 1
        assert sum2.papers_processed == 1
        assert sum2.parsed_from_cache == 1
        assert sum2.parsed_fresh == 0
        assert sum2.experiments_extracted == 1
        assert sum2.errors == []

        # Run 3 (Incremental new paper + human approval export gate)
        exps_p1 = list_experiments(db_path, paper_id="doi:10.1000/pipe.1")
        exp1_id = exps_p1[0]["experiment_id"]
        review_experiment(db_path, exp1_id, "approved", reviewer="researcher")
        update_paper_screening(
            db_path, "doi:10.1000/pipe.1", "included", reviewer="researcher"
        )
        for m in exps_p1[0]["measurements"]:
            if m["reported"]:
                review_measurement(
                    db_path, m["measurement_id"], "approved", reviewer="researcher", clear_flag=True
                )

        discovery_batch["include_third"] = True
        sum3 = run_pipeline(
            cfg_path,
            resume=True,
            http_client=client,
            llm_provider=flaky_llm,
            parse_backend="pymupdf",
        )
        assert sum3.papers_skipped_completed == 2
        assert sum3.papers_processed == 1
        assert sum3.experiments_extracted == 1
        # Only paper 1's 3 approved measurements enter final dataset; papers 2 & 3 remain gated
        assert sum3.verified_exported_rows == 3
        exported_csv = pd.read_csv(tmp_path / "processed/verified_observations.csv")
        assert set(exported_csv["paper_id"]) == {"doi:10.1000/pipe.1"}
        assert (tmp_path / "processed/verified_observations.parquet").exists()
