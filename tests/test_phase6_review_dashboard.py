"""Phase 6 unit tests for human verification dashboard, editing audit logs, and export gating."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from streamlit.testing.v1 import AppTest

from mfc.extraction.database import (
    PaperRecord,
    edit_experiment_metadata,
    edit_measurement_value,
    export_verified_observations,
    get_pipeline_overview,
    list_experiments,
    list_unresolved_issues,
    list_verification_records,
    review_experiment,
    review_measurement,
    save_extracted_experiments,
    update_paper_screening,
    upsert_papers,
)
from mfc.extraction.review_dashboard import build_evidence_dataframe, load_dashboard_paths


def _seed_review_db(db_path: Path) -> str:
    paper_id = "doi:10.1000/rev.1"
    upsert_papers(
        db_path,
        [
            PaperRecord(
                title="Review Dashboard MFC Test",
                doi="10.1000/rev.1",
                source_apis=("openalex",),
            )
        ],
    )
    experiments = [
        {
            "experiment_id": f"{paper_id}::exp_1",
            "paper_id": paper_id,
            "experiment_label": "Reactor 1",
            "reactor_configuration": "single-chamber",
            "substrate": "acetate",
            "anode_material": "carbon cloth",
            "cathode_material": "Pt/C",
            "pmax_basis": "anode_area",
            "pmax_measurement_method": "polarization_curve",
            "verification_status": "needs_review",
            "measurements": {
                "maximum_power_density": {
                    "raw_value": "480",
                    "raw_numeric": 480.0,
                    "raw_unit": "mW/m2",
                    "reported": True,
                    "extraction_method": "reported",
                    "page_number": 4,
                    "source_location": "Table 1",
                    "table_or_figure_id": "Table 1",
                    "source_text": "Reactor 1 achieved 480 mW/m2.",
                    "extraction_confidence": 0.92,
                    "is_flagged": True,
                    "flag_reason": "Check unit normalization",
                    "verification_status": "needs_review",
                },
                "ocv": {
                    "raw_value": "0.70",
                    "raw_numeric": 0.70,
                    "raw_unit": "V",
                    "reported": True,
                    "extraction_method": "reported",
                    "page_number": 4,
                    "source_location": "Results",
                    "source_text": "OCV stabilized at 0.70 V.",
                    "extraction_confidence": 0.90,
                    "is_flagged": False,
                    "verification_status": "pending",
                },
            },
        }
    ]
    save_extracted_experiments(
        db_path,
        paper_id=paper_id,
        doi="10.1000/rev.1",
        experiments=experiments,
        extractor="llm:test",
    )
    return paper_id


def test_edit_review_and_verified_only_export(tmp_path: Path) -> None:
    """Edits log before/after snapshots and only approved measurements enter exports."""
    db_path = tmp_path / "mfc.sqlite"
    paper_id = _seed_review_db(db_path)
    exp_id = f"{paper_id}::exp_1"
    pmax_mid = f"{exp_id}::maximum_power_density"
    ocv_mid = f"{exp_id}::ocv"

    overview = get_pipeline_overview(db_path)
    assert overview["total_papers"] == 1
    assert overview["flagged_measurements"] == 1

    issues = list_unresolved_issues(db_path)
    assert len(issues["experiments"]) == 1
    assert len(issues["measurements"]) == 2

    # Edit incorrect Pmax value and verify audit log + reset to pending
    edit_measurement_value(
        db_path,
        pmax_mid,
        reviewer="alice",
        raw_value="485",
        raw_numeric=485.0,
        comment="Corrected OCR misread from Table 1",
    )
    edit_experiment_metadata(
        db_path,
        exp_id,
        reviewer="alice",
        pmax_basis="cathode_area",
        comment="Table 1 footnote normalizes by cathode area",
    )
    # Still 0 approved rows before explicit approval
    assert export_verified_observations(db_path).empty

    # Approve experiment + Pmax, reject OCV
    review_experiment(db_path, exp_id, "approved", reviewer="alice")
    review_measurement(db_path, pmax_mid, "approved", reviewer="alice", clear_flag=True)
    review_measurement(db_path, ocv_mid, "rejected", reviewer="alice", comment="Estimated value")

    update_paper_screening(db_path, paper_id, "included", reviewer="alice")
    csv_out = tmp_path / "verified.csv"
    pq_out = tmp_path / "verified.parquet"
    df = export_verified_observations(db_path, csv_path=csv_out, parquet_path=pq_out)
    assert len(df) == 1
    assert df.loc[0, "measurement_id"] == pmax_mid
    assert df.loc[0, "raw_value"] == "485"
    assert df.loc[0, "pmax_basis"] == "cathode_area"
    assert csv_out.exists() and pq_out.exists()

    # Check unresolved queue and audit history
    issues_after = list_unresolved_issues(db_path)
    assert len(issues_after["experiments"]) == 0
    assert len(issues_after["measurements"]) == 0

    history = list_verification_records(db_path)
    assert any(h["decision"] == "edited" and h["target_id"] == pmax_mid for h in history)
    edited_entry = next(
        h for h in history if h["decision"] == "edited" and h["target_id"] == pmax_mid
    )
    assert json.loads(edited_entry["previous_value"])["raw_value"] == "480"
    assert json.loads(edited_entry["new_value"])["raw_value"] == "485"


def test_evidence_dataframe_and_streamlit_app_renders(tmp_path: Path) -> None:
    """Evidence formatter works and Streamlit dashboard renders cleanly via AppTest."""
    db_path = tmp_path / "mfc.sqlite"
    _seed_review_db(db_path)
    exps = list_experiments(db_path)
    ev_df = build_evidence_dataframe(exps[0]["measurements"])
    expected_cols = {"parameter", "raw_value", "source_text", "flag_reason", "status"}
    assert expected_cols.issubset(ev_df.columns)

    paths = load_dashboard_paths()
    assert paths["sqlite_db"].name == "mfc_literature.sqlite"

    cfg_path = tmp_path / "dash_cfg.yaml"
    cfg_data = {
        "paths": {
            "sqlite_db": str(db_path),
            "prisma_log": str(tmp_path / "prisma_log.csv"),
            "data_processed": str(tmp_path / "processed"),
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    script_path = Path(__file__).resolve().parents[1] / "src/mfc/extraction/review_dashboard.py"
    at = AppTest.from_file(str(script_path))
    # Inject config argument by calling render_dashboard via wrapper script isn't needed if default,
    # so test AppTest against a tiny runner pointing to cfg_path
    runner = tmp_path / "run_dash.py"
    runner.write_text(
        "from pathlib import Path\n"
        "from mfc.extraction.review_dashboard import render_dashboard\n"
        f"render_dashboard(Path({repr(str(cfg_path))}))\n",
        encoding="utf-8",
    )
    at = AppTest.from_file(str(runner))
    at.run(timeout=30)
    assert not at.exception
    assert any("MFC Literature Extraction" in t.value for t in at.title)

    # Filtering to a status with zero matches must not raise StopIteration
    at.multiselect[0].select("duplicate").run(timeout=30)
    assert not at.exception
    assert any("No papers match" in m.value for m in at.info)
