"""Phase 5 unit tests for non-destructive MFC extraction validation."""

from __future__ import annotations

from pathlib import Path

from mfc.extraction.data_validator import (
    validate_database_experiments,
    validate_extracted_records,
)
from mfc.extraction.database import (
    PaperRecord,
    list_experiments,
    save_digitized_figure,
    save_extracted_experiments,
    upsert_papers,
)


def _valid_measurement(
    raw_value: str | float,
    raw_unit: str | None,
    *,
    source_text: str = "Reported in Table 1.",
    page_number: int = 3,
) -> dict[str, object]:
    raw_num = float(raw_value) if isinstance(raw_value, (int, float)) else None
    if raw_num is None and isinstance(raw_value, str):
        try:
            raw_num = float(raw_value)
        except ValueError:
            raw_num = None
    return {
        "raw_value": str(raw_value),
        "raw_numeric": raw_num,
        "raw_unit": raw_unit,
        "reported": True,
        "extraction_method": "reported",
        "page_number": page_number,
        "source_location": "Table 1",
        "table_or_figure_id": "Table 1",
        "source_text": source_text,
        "extraction_confidence": 0.95,
        "verification_status": "pending",
    }


def _clean_experiment(paper_id: str = "doi:10.1000/clean.1") -> dict[str, object]:
    return {
        "experiment_id": f"{paper_id}::exp_1",
        "paper_id": paper_id,
        "experiment_label": "Acetate MFC",
        "reactor_configuration": "dual-chamber",
        "substrate": "sodium acetate",
        "anode_material": "carbon brush",
        "cathode_material": "Pt/carbon cloth",
        "pmax_basis": "anode_area",
        "verification_status": "pending",
        "measurements": {
            "reactor_configuration": {
                "raw_value": "dual-chamber",
                "raw_numeric": None,
                "raw_unit": None,
                "reported": True,
                "page_number": 2,
                "source_text": "A dual-chamber MFC was constructed.",
                "verification_status": "pending",
            },
            "substrate": {
                "raw_value": "sodium acetate",
                "raw_numeric": None,
                "raw_unit": None,
                "reported": True,
                "page_number": 2,
                "source_text": "Sodium acetate served as electron donor.",
                "verification_status": "pending",
            },
            "anode_area": _valid_measurement(10.0, "cm2"),
            "temperature": _valid_measurement(30.0, "C"),
            "ph": _valid_measurement(7.0, "unitless"),
            "ocv": _valid_measurement(0.6, "V"),
            "internal_resistance": _valid_measurement(100.0, "ohm"),
            "maximum_power_density": _valid_measurement(650.0, "mW/m2"),
            "coulombic_efficiency": _valid_measurement(35.0, "%"),
            "cod_removal": _valid_measurement(82.0, "%"),
        },
    }


def test_clean_experiment_passes_without_flags() -> None:
    """Physically consistent record with complete provenance produces no flags."""
    validated = validate_extracted_records([_clean_experiment()])
    assert len(validated) == 1
    assert validated[0]["is_flagged"] is False
    assert validated[0]["validation_issues"] == []
    assert validated[0]["verification_status"] == "pending"


def test_flags_basis_mismatch_and_unit_issues_without_overwriting_raw() -> None:
    """Volumetric unit with anode_area basis is flagged and raw values stay intact."""
    exp = _clean_experiment()
    exp["measurements"]["maximum_power_density"] = _valid_measurement(42.5, "W/m3")
    validated = validate_extracted_records([exp])
    codes = {issue["code"] for issue in validated[0]["validation_issues"]}
    assert "pmax_unit_basis_mismatch" in codes
    pmax = validated[0]["measurements"]["maximum_power_density"]
    assert pmax["raw_value"] == "42.5"
    assert pmax["raw_unit"] == "W/m3"
    assert pmax["is_flagged"] is True


def test_flags_impossible_values_invalid_ce_cod_and_vip_violation() -> None:
    """Out-of-range CE, COD removal, pH, OCV, and V-I-P circuit violations are flagged."""
    exp = _clean_experiment()
    exp["measurements"]["coulombic_efficiency"] = _valid_measurement(125.0, "%")
    exp["measurements"]["cod_removal"] = _valid_measurement(-4.0, "%")
    exp["measurements"]["ph"] = _valid_measurement(15.2, "unitless")
    exp["measurements"]["ocv"] = _valid_measurement(0.6, "V")
    exp["measurements"]["internal_resistance"] = _valid_measurement(100.0, "ohm")
    exp["measurements"]["anode_area"] = _valid_measurement(10.0, "cm2")
    # Theoretical max = 0.6^2 / (4 * 100) / 0.001 m2 * 1000 = 900 mW/m2; 5000 violates bound
    exp["measurements"]["maximum_power_density"] = _valid_measurement(5000.0, "mW/m2")

    validated = validate_extracted_records([exp])
    codes = {issue["code"] for issue in validated[0]["validation_issues"]}
    assert {
        "invalid_ce_range",
        "invalid_cod_removal_range",
        "ph_out_of_range",
        "vip_exceeds_circuit_bound",
    }.issubset(codes)
    # Raw values never overwritten
    assert validated[0]["measurements"]["coulombic_efficiency"]["raw_numeric"] == 125.0
    assert validated[0]["measurements"]["maximum_power_density"]["raw_numeric"] == 5000.0
    assert validated[0]["verification_status"] == "needs_review"


def test_flags_duplicate_experiments_within_and_across_papers() -> None:
    """Duplicate records within or across papers are flagged without merging."""
    exp1 = _clean_experiment("doi:10.1000/p1")
    exp2 = _clean_experiment("doi:10.1000/p1")
    exp2["experiment_id"] = "doi:10.1000/p1::exp_2"
    exp3 = _clean_experiment("doi:10.1000/p2")

    validated = validate_extracted_records([exp1, exp2, exp3])
    codes_2 = {i["code"] for i in validated[1]["validation_issues"]}
    codes_3 = {i["code"] for i in validated[2]["validation_issues"]}
    assert "duplicate_experiment_in_paper" in codes_2
    assert "potential_cross_paper_duplicate" in codes_3


def test_flags_missing_critical_fields_and_digitized_ocv_mismatch(tmp_path: Path) -> None:
    """Missing critical fields, missing quotes, and digitized curve mismatch are flagged."""
    db_path = tmp_path / "mfc.sqlite"
    upsert_papers(
        db_path,
        [PaperRecord(title="Curve Check Paper", doi="10.1000/curve.1", source_apis=("openalex",))],
    )
    save_digitized_figure(
        db_path,
        paper_id="doi:10.1000/curve.1",
        figure_id="Fig. 1",
        original_figure_path="/tmp/fig1.png",
        x_axis_unit="mA/m2",
        y_axis_unit="V",
        digitized_points=[{"x": 0.0, "y": 0.90}, {"x": 200.0, "y": 0.45}],
    )

    exp = _clean_experiment("doi:10.1000/curve.1")
    # Missing substrate + missing source_text on temperature + OCV mismatch vs Fig 1 (0.45 vs 0.90)
    exp["measurements"]["substrate"] = {
        "raw_value": None,
        "raw_numeric": None,
        "raw_unit": None,
        "reported": False,
        "verification_status": "pending",
    }
    exp["measurements"]["temperature"] = _valid_measurement(25.0, "C", source_text="")
    exp["measurements"]["ocv"] = _valid_measurement(0.45, "V")
    exp["measurements"]["maximum_power_density"] = _valid_measurement(200.0, "mW/m2")

    save_extracted_experiments(
        db_path,
        paper_id="doi:10.1000/curve.1",
        doi="10.1000/curve.1",
        experiments=[exp],
        extractor="test",
    )
    summary = validate_database_experiments(db_path)
    assert summary["total_experiments"] == 1
    assert summary["flagged_experiments"] == 1
    assert summary["flagged_measurements"] >= 2

    codes = {i["code"] for i in summary["records"][0]["validation_issues"]}
    assert "missing_critical_field" in codes
    assert "missing_provenance_quote" in codes
    assert "vip_figure_ocv_mismatch" in codes

    stored = list_experiments(db_path, paper_id="doi:10.1000/curve.1")
    assert stored[0]["verification_status"] == "needs_review"
    ocv_row = next(m for m in stored[0]["measurements"] if m["parameter_name"] == "ocv")
    assert ocv_row["raw_value"] == "0.45"
    assert ocv_row["is_flagged"] == 1
