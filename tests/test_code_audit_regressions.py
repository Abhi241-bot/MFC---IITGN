"""Regression tests for the 2026-12-18 code audit (docs/code_audit_2026-12-18.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mfc.baselines import build_baseline, evaluate_baselines_cv, load_baseline_hyperparams
from mfc.explain import compute_heldout_shap
from mfc.extraction.data_validator import (
    parse_numeric_string,
    validate_extracted_records,
)
from mfc.extraction.database import (
    PaperRecord,
    edit_experiment_metadata,
    export_verified_observations,
    list_papers,
    review_experiment,
    review_measurement,
    save_extracted_experiments,
    update_paper_screening,
    upsert_papers,
)
from mfc.extraction.llm_extractor import (
    PaperExtractionResponse,
    _coerce_numeric,
    enforce_extraction_integrity,
)
from mfc.extraction.paper_discovery import deduplicate_papers
from mfc.harmonize import harmonize_dataset, normalize_unit
from mfc.run_all import run_cross_study_validation
from mfc.schema import assert_training_rows_approved, pivot_verified_long_to_wide

# --------------------------------------------------------------------------------------
# A1: human-approval gate enforced at every training / validation entry point
# --------------------------------------------------------------------------------------


def _tiny_training_df(status: str | None) -> pd.DataFrame:
    rows = []
    for p_idx in range(6):
        for r_idx in range(2):
            row: dict[str, Any] = {
                "experiment_id": f"e{p_idx}_{r_idx}",
                "paper_id": f"paper_{p_idx}",
                "substrate": "acetate",
                "anode_area_m2": 1e-3 * (p_idx + 1),
                "log10_Pmax_mW_m2_anode": 2.0 + 0.1 * p_idx + 0.01 * r_idx,
            }
            if status is not None:
                row["verification_status"] = status
            rows.append(row)
    return pd.DataFrame(rows)


def test_assert_training_rows_approved_rejects_unverified_rows() -> None:
    """Pending/needs_review rows or a missing status column must block training."""
    assert_training_rows_approved(_tiny_training_df("approved"))
    with pytest.raises(ValueError, match="not human-approved"):
        assert_training_rows_approved(_tiny_training_df("pending"))
    with pytest.raises(ValueError, match="lacks 'verification_status'"):
        assert_training_rows_approved(_tiny_training_df(None))
    mixed = _tiny_training_df("approved")
    mixed.loc[3, "verification_status"] = "needs_review"
    with pytest.raises(ValueError, match="1 training row"):
        assert_training_rows_approved(mixed)


def test_training_entry_points_refuse_unapproved_rows(tmp_path: Path) -> None:
    """run_all, baselines CV and held-out explanations all refuse unverified data."""
    df = _tiny_training_df("pending")
    with pytest.raises(ValueError, match="not human-approved"):
        run_cross_study_validation(
            df, output_dir=tmp_path / "res", n_seeds=1, n_splits=2, models=("global_median",)
        )
    with pytest.raises(ValueError, match="not human-approved"):
        evaluate_baselines_cv(df, baseline_names=("global_median",), n_splits=2)
    with pytest.raises(ValueError, match="not human-approved"):
        compute_heldout_shap(df, model_name="random_forest", n_splits=2)


# --------------------------------------------------------------------------------------
# A2: verified export excludes duplicate-status and review papers
# --------------------------------------------------------------------------------------


def _approved_experiment(db_path: Path, paper_id: str, doi: str) -> None:
    exp_id = f"{paper_id}::exp_1"
    save_extracted_experiments(
        db_path,
        paper_id=paper_id,
        doi=doi,
        extractor="human",
        experiments=[
            {
                "experiment_id": exp_id,
                "pmax_basis": "anode_area",
                "measurements": {
                    "maximum_power_density": {
                        "raw_value": "500",
                        "raw_numeric": 500.0,
                        "raw_unit": "mW/m2",
                        "reported": True,
                        "page_number": 3,
                        "source_text": "Pmax was 500 mW/m2.",
                    }
                },
            }
        ],
    )
    review_experiment(db_path, exp_id, "approved", reviewer="tester")
    review_measurement(
        db_path, f"{exp_id}::maximum_power_density", "approved", reviewer="tester"
    )


def test_export_excludes_duplicate_and_review_papers(tmp_path: Path) -> None:
    """Approved rows from duplicate-status or review-type papers never reach the export."""
    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(
        db_path,
        [
            PaperRecord(title="Primary MFC study", doi="10.1/primary", year=2020),
            PaperRecord(title="Duplicate MFC record", doi="10.1/dup", year=2020),
            PaperRecord(
                title="A review of MFC power", doi="10.1/review", year=2020,
                publication_type="review",
            ),
        ],
    )
    for doi in ("10.1/primary", "10.1/dup", "10.1/review"):
        _approved_experiment(db_path, f"doi:{doi}", doi)
    update_paper_screening(db_path, "doi:10.1/dup", "duplicate", reviewer="tester")
    for pid in ("doi:10.1/primary", "doi:10.1/review"):
        update_paper_screening(db_path, pid, "included", reviewer="tester")

    df = export_verified_observations(db_path)
    assert set(df["paper_id"]) == {"doi:10.1/primary"}


# --------------------------------------------------------------------------------------
# A3: LLM paper-level "not a primary study" flags every experiment
# --------------------------------------------------------------------------------------


def test_non_primary_paper_flags_experiments_for_review() -> None:
    """is_primary_experimental_study=False must push experiments to needs_review."""
    resp = PaperExtractionResponse.model_validate(
        {
            "is_primary_experimental_study": False,
            "experiments": [
                {
                    "pmax_basis": "anode_area",
                    "maximum_power_density": {
                        "raw_value": "300",
                        "raw_unit": "mW/m2",
                        "reported": True,
                        "page_number": 2,
                        "source_text": "Pmax reached 300 mW/m2",
                        "extraction_confidence": 0.95,
                    },
                }
            ],
        }
    )
    recs = enforce_extraction_integrity(
        resp, paper_id="p1", doi=None, low_confidence_threshold=0.7
    )
    assert recs[0]["verification_status"] == "needs_review"
    assert any("is_primary_experimental_study=false" in a for a in recs[0]["ambiguities"])


# --------------------------------------------------------------------------------------
# A4: deduplication never merges distinct DOIs or different years
# --------------------------------------------------------------------------------------


def test_upsert_does_not_merge_distinct_dois_or_years(tmp_path: Path) -> None:
    """Same normalized title with a different DOI or year stays a separate paper."""
    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(db_path, [PaperRecord(title="Same Title", doi="10.1/a", year=2019)])
    res = upsert_papers(
        db_path,
        [
            PaperRecord(title="Same Title", doi="10.1/b", year=2019),
            PaperRecord(title="Same Title", year=2021),
        ],
    )
    assert res == {"inserted": 2, "updated": 0}
    assert {p["doi"] for p in list_papers(db_path)} == {"10.1/a", "10.1/b", None}

    # A DOI-less record of the same title and year still merges (deterministic dedup).
    res2 = upsert_papers(db_path, [PaperRecord(title="Same Title", year=2019)])
    assert res2["updated"] == 1


def test_in_memory_dedup_respects_year() -> None:
    """In-memory dedup keeps same-title records from different years separate."""
    deduped, collapsed = deduplicate_papers(
        [
            PaperRecord(title="MFC paper", year=2018),
            PaperRecord(title="MFC paper", year=2020),
            PaperRecord(title="MFC paper", year=2018),
        ]
    )
    assert len(deduped) == 2
    assert collapsed == 1


# --------------------------------------------------------------------------------------
# A5: experiment metadata edits void a previous approval
# --------------------------------------------------------------------------------------


def test_experiment_metadata_edit_requires_reapproval(tmp_path: Path) -> None:
    """Changing pmax_basis on an approved experiment removes it from the export."""
    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(db_path, [PaperRecord(title="Edit test", doi="10.1/edit")])
    _approved_experiment(db_path, "doi:10.1/edit", "10.1/edit")
    update_paper_screening(db_path, "doi:10.1/edit", "included", reviewer="tester")
    assert len(export_verified_observations(db_path)) == 1

    edit_experiment_metadata(
        db_path, "doi:10.1/edit::exp_1", reviewer="tester", pmax_basis="cathode_area"
    )
    assert export_verified_observations(db_path).empty

    review_experiment(db_path, "doi:10.1/edit::exp_1", "approved", reviewer="tester")
    out = export_verified_observations(db_path)
    assert out.loc[0, "pmax_basis"] == "cathode_area"


# --------------------------------------------------------------------------------------
# A6: long->wide pivot never places a value into a column whose unit it does not match
# --------------------------------------------------------------------------------------


def _long_row(param: str, value: float, unit: str | None) -> dict[str, Any]:
    return {
        "experiment_id": "exp_u",
        "paper_id": "doi:10.1/u",
        "doi": "10.1/u",
        "parameter_name": param,
        "raw_value": str(value),
        "raw_numeric": value,
        "raw_unit": unit,
        "harmonized_value": None,
        "harmonized_unit": None,
        "reported": True,
        "figure_digitized_flag": False,
        "source_location": "Table 1",
        "extractor": "human",
        "experiment_verification_status": "approved",
    }


def test_pivot_converts_or_nulls_fixed_unit_columns() -> None:
    """kOhm, uS/cm, K and mV are converted; an unknown unit is left null with a warning."""
    long_df = pd.DataFrame(
        [
            _long_row("external_resistance", 1.0, "kΩ"),
            _long_row("conductivity", 1500.0, "µS/cm"),
            _long_row("temperature", 303.15, "K"),
            _long_row("ocv", 650.0, "mV"),
        ]
    )
    wide = pivot_verified_long_to_wide(long_df)
    assert wide.loc[0, "external_resistance_ohm"] == pytest.approx(1000.0)
    assert wide.loc[0, "conductivity_ms_cm"] == pytest.approx(1.5)
    assert wide.loc[0, "temperature_c"] == pytest.approx(30.0)
    assert wide.loc[0, "ocv_v"] == pytest.approx(0.65)

    with pytest.warns(UserWarning, match="not a recognised unit"):
        wide_bad = pivot_verified_long_to_wide(
            pd.DataFrame([_long_row("external_resistance", 2.0, "furlongs")])
        )
    assert pd.isna(wide_bad.loc[0, "external_resistance_ohm"])


# --------------------------------------------------------------------------------------
# A7/A8: harmonization COD double conversion and mega/milli-ohm collision
# --------------------------------------------------------------------------------------


def _harm_row(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "experiment_id": "exp_h",
        "paper_id": "paper_h",
        "extractor": "human",
        "verification_status": "approved",
        "substrate": "acetate",
        "anode_area_raw": 10.0,
        "anode_area_unit": "cm2",
        "pmax_raw": 100.0,
        "pmax_unit": "mW/m2",
        "pmax_basis": "anode_area",
    }
    base.update(overrides)
    return base


def test_substrate_concentration_in_cod_units_is_not_reconverted() -> None:
    """1000 mg COD/L of acetate is 1000 mg/L COD, not 780 (no second stoichiometric factor)."""
    df = pd.DataFrame(
        [
            _harm_row(substrate_concentration=1000.0, substrate_concentration_unit="mg COD/L"),
            _harm_row(
                experiment_id="exp_h2",
                substrate_concentration=1000.0,
                substrate_concentration_unit="mg/L",
            ),
        ]
    )
    out = harmonize_dataset(df)
    assert out.loc[0, "COD_mg_L"] == pytest.approx(1000.0)
    assert not bool(out.loc[0, "cod_converted_flag"])
    assert out.loc[1, "COD_mg_L"] == pytest.approx(780.0)
    assert bool(out.loc[1, "cod_converted_flag"])


def test_megaohm_and_milliohm_are_not_conflated() -> None:
    """'MΩ' normalizes to mega-ohm while 'mΩ' stays milli-ohm."""
    assert normalize_unit("MΩ") == "megaohm"
    assert normalize_unit("mΩ") == "mohm"
    df = pd.DataFrame(
        [
            _harm_row(internal_resistance_raw=2.0, internal_resistance_unit="MΩ"),
            _harm_row(
                experiment_id="exp_h2", internal_resistance_raw=2.0, internal_resistance_unit="mΩ"
            ),
        ]
    )
    out = harmonize_dataset(df)
    assert out.loc[0, "R_int_ohm"] == pytest.approx(2.0e6)
    assert out.loc[1, "R_int_ohm"] == pytest.approx(2.0e-3)


# --------------------------------------------------------------------------------------
# A9/A10: validator unit allow-lists and decimal-comma parsing
# --------------------------------------------------------------------------------------


def _meas(value: float, unit: str) -> dict[str, Any]:
    return {
        "raw_value": str(value),
        "raw_numeric": value,
        "raw_unit": unit,
        "reported": True,
        "page_number": 1,
        "source_text": "quoted",
    }


def test_validator_accepts_normalized_cod_and_area_resistance_units() -> None:
    """'mg COD/L' and 'Ω·cm²' are recognised; V-I-P check runs for area resistance."""
    rec = {
        "experiment_id": "e1",
        "paper_id": "p1",
        "pmax_basis": "anode_area",
        "measurements": {
            "cod": _meas(1000.0, "mg COD/L"),
            "temperature": _meas(30.0, "°C"),
            "ocv": _meas(0.8, "V"),
            "internal_resistance": _meas(10.0, "Ω·cm²"),
            # OCV^2/(4 R) = 0.64/(4*1e-3) W/m2 = 160 W/m2 -> reported 500 W/m2 exceeds bound
            "maximum_power_density": _meas(500.0, "W/m²"),
        },
    }
    out = validate_extracted_records([rec])[0]
    codes = {i["code"] for i in out["validation_issues"]}
    unit_msgs = [i["message"] for i in out["validation_issues"] if i["code"] == "unit_consistency"]
    for param in ("cod", "temperature", "internal_resistance"):
        assert not any(param in m for m in unit_msgs)
    assert "vip_exceeds_circuit_bound" in codes


def test_decimal_comma_is_not_read_as_thousands() -> None:
    """'0,5' is ambiguous (left None for review); '1,234' is a thousands separator."""
    assert parse_numeric_string("0,5") is None
    assert parse_numeric_string("1,234") == pytest.approx(1234.0)
    assert parse_numeric_string("12,345.6") == pytest.approx(12345.6)
    assert _coerce_numeric("0,5") is None
    assert _coerce_numeric("2.5") == pytest.approx(2.5)


# --------------------------------------------------------------------------------------
# A11: baseline hyperparameters come from YAML config
# --------------------------------------------------------------------------------------


def test_baseline_hyperparameters_are_loaded_from_config(tmp_path: Path) -> None:
    """Changing modeling.baselines in YAML changes the constructed estimator."""
    import yaml

    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    cfg["modeling"]["baselines"]["ridge"]["alpha"] = 7.5
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert load_baseline_hyperparams(cfg_path)["ridge"]["alpha"] == 7.5
    ridge = build_baseline("ridge", config_path=cfg_path)
    assert ridge.get_params()["alpha"] == 7.5
    mlp = build_baseline("mlp", seed=3)
    assert mlp.get_params()["hidden_layer_sizes"] == (64, 32)
    assert mlp.get_params()["random_state"] == 3
