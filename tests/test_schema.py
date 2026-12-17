"""Unit tests for Pandera MFC schema, controlled vocabularies, and long-to-wide bridge."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import pytest

from mfc.schema import (
    load_vocabularies,
    pivot_verified_long_to_wide,
    validate_dataframe,
    validate_dataset,
)
from mfc.schema import main as schema_main


def _three_fixture_rows() -> pd.DataFrame:
    """Three in-memory unit-test fixture rows (never used as training data)."""
    return pd.DataFrame(
        [
            {
                "experiment_id": "p1::exp_1",
                "paper_id": "doi:10.1000/test.1",
                "doi": "10.1000/test.1",
                "lab_group": "Logan_PSU",
                "extractor": "human_pilot",
                "verification_status": "approved",
                "source_location": "Table 1",
                "figure_digitized_flag": False,
                "reactor_configuration": "single_chamber",
                "substrate": "acetate",
                "substrate_concentration": 1000.0,
                "substrate_concentration_unit": "mg/L",
                "cod_raw": 780.0,
                "cod_unit": "mg/L",
                "anode_material": "carbon_brush",
                "cathode_material": "pt_carbon_cloth",
                "anode_area_raw": 25.0,
                "anode_area_unit": "cm2",
                "cathode_area_raw": 7.0,
                "cathode_area_unit": "cm2",
                "reactor_volume_raw": 28.0,
                "reactor_volume_unit": "mL",
                "temperature_c": 30.0,
                "ph": 7.0,
                "conductivity_ms_cm": 5.2,
                "external_resistance_ohm": 1000.0,
                "ocv_v": 0.72,
                "ocv_reported": True,
                "internal_resistance_raw": 45.0,
                "internal_resistance_unit": "ohm",
                "internal_resistance_reported": True,
                "pmax_raw": 1150.0,
                "pmax_unit": "mW/m2",
                "pmax_basis": "cathode_area",
                "pmax_measurement_method": "polarization_curve",
                "coulombic_efficiency_pct": 38.0,
                "cod_removal_pct": 85.0,
            },
            {
                "experiment_id": "p2::exp_1",
                "paper_id": "doi:10.1000/test.2",
                "doi": "10.1000/test.2",
                "lab_group": "Rabaey_UGent",
                "extractor": "human_pilot",
                "verification_status": "approved",
                "source_location": "Fig. 2",
                "figure_digitized_flag": True,
                "reactor_configuration": "dual_chamber",
                "substrate": "glucose",
                "anode_material": "carbon_felt",
                "cathode_material": "graphite_plate",
                "anode_area_raw": 16.0,
                "anode_area_unit": "cm2",
                "reactor_volume_raw": 250.0,
                "reactor_volume_unit": "mL",
                "temperature_c": 25.0,
                "ph": 6.8,
                "ocv_v": None,
                "ocv_reported": False,
                "internal_resistance_raw": None,
                "internal_resistance_reported": False,
                "pmax_raw": 420.0,
                "pmax_unit": "mW/m2",
                "pmax_basis": "anode_area",
                "pmax_measurement_method": "polarization_curve",
                "coulombic_efficiency_pct": 24.5,
                "cod_removal_pct": 72.0,
            },
            {
                "experiment_id": "p3::exp_1",
                "paper_id": "doi:10.1000/test.3",
                "doi": "10.1000/test.3",
                "lab_group": None,
                "extractor": "human_pilot",
                "verification_status": "approved",
                "source_location": "Table 2",
                "figure_digitized_flag": False,
                "reactor_configuration": "tubular",
                "substrate": "domestic_wastewater",
                "anode_material": "graphite_granules",
                "cathode_material": "activated_carbon",
                "reactor_volume_raw": 1.2,
                "reactor_volume_unit": "L",
                "temperature_c": 22.0,
                "ph": 7.2,
                "ocv_v": 0.65,
                "ocv_reported": True,
                "internal_resistance_raw": None,
                "internal_resistance_reported": False,
                "pmax_raw": 18.5,
                "pmax_unit": "W/m3",
                "pmax_basis": "reactor_volume",
                "pmax_measurement_method": "fixed_load_steady_state",
                "coulombic_efficiency_pct": 14.0,
                "cod_removal_pct": 68.0,
            },
        ]
    )


def test_vocabularies_load_and_three_rows_pass_with_coverage() -> None:
    """Controlled vocabularies load cleanly and 3 fixture rows pass with expected coverage."""
    vocab = load_vocabularies()
    assert "anode_area" in vocab["pmax_bases"]
    assert "acetate" in vocab["substrates"]

    df = _three_fixture_rows()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = validate_dataframe(df, require_approved=True)

    assert res.n_rows == 3
    assert res.n_papers == 3
    assert caught == []
    assert res.coverage["ocv_fraction"] == pytest.approx(2.0 / 3.0)
    assert res.coverage["r_int_fraction"] == pytest.approx(1.0 / 3.0)
    assert res.coverage["both_physics_fraction"] == pytest.approx(1.0 / 3.0)


def test_plausible_pmax_out_of_range_warns_without_failing() -> None:
    """Unusually high Pmax triggers a UserWarning rather than a Pandera SchemaError."""
    df = _three_fixture_rows()
    df.loc[1, "pmax_raw"] = 75000.0  # > 50,000 mW/m2 plausible upper warning threshold

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = validate_dataframe(df)

    assert res.n_rows == 3
    assert len(res.warnings) == 1
    assert "outside plausible" in res.warnings[0]
    assert len(caught) == 1


def test_schema_rejects_invalid_ranges_vocabs_and_unapproved() -> None:
    """Schema raises SchemaErrors on invalid CE, non-positive area, bad vocab, or unapproved."""
    base = _three_fixture_rows()

    bad_ce = base.copy()
    bad_ce.loc[0, "coulombic_efficiency_pct"] = 120.0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(bad_ce)

    bad_area = base.copy()
    bad_area.loc[0, "anode_area_raw"] = -5.0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(bad_area)

    bad_vocab = base.copy()
    bad_vocab.loc[0, "substrate"] = "unknown_chemical_xyz"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(bad_vocab)

    unapproved = base.copy()
    unapproved.loc[0, "verification_status"] = "pending"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(unapproved, require_approved=True)


def test_long_to_wide_pivot_and_cli_validation(tmp_path: Path) -> None:
    """Long verified export pivots cleanly with alias canonicalization and CLI validates CSV."""
    long_df = pd.DataFrame(
        [
            {
                "experiment_id": "exp_long_1",
                "paper_id": "doi:10.1000/long.1",
                "doi": "10.1000/long.1",
                "reactor_configuration": "single-chamber",
                "substrate": "sodium acetate",
                "anode_material": "carbon brush",
                "cathode_material": "Pt/C",
                "pmax_basis": "anode_area",
                "pmax_measurement_method": "polarization curve",
                "parameter_name": "maximum_power_density",
                "raw_value": "550",
                "raw_numeric": 550.0,
                "raw_unit": "mW/m2",
                "harmonized_value": None,
                "harmonized_unit": None,
                "reported": True,
                "figure_digitized_flag": False,
                "source_location": "Table 1",
                "extractor": "human_pilot",
                "experiment_verification_status": "approved",
            },
            {
                "experiment_id": "exp_long_1",
                "paper_id": "doi:10.1000/long.1",
                "doi": "10.1000/long.1",
                "reactor_configuration": "single-chamber",
                "substrate": "sodium acetate",
                "anode_material": "carbon brush",
                "cathode_material": "Pt/C",
                "pmax_basis": "anode_area",
                "pmax_measurement_method": "polarization curve",
                "parameter_name": "coulombic_efficiency",
                "raw_value": "31",
                "raw_numeric": 31.0,
                "raw_unit": "%",
                "harmonized_value": None,
                "harmonized_unit": None,
                "reported": True,
                "figure_digitized_flag": False,
                "source_location": "Table 1",
                "extractor": "human_pilot",
                "experiment_verification_status": "approved",
            },
        ]
    )
    wide = pivot_verified_long_to_wide(long_df)
    assert len(wide) == 1
    assert wide.loc[0, "reactor_configuration"] == "single_chamber"
    assert wide.loc[0, "substrate"] == "acetate"
    assert wide.loc[0, "anode_material"] == "carbon_brush"
    assert wide.loc[0, "cathode_material"] == "pt_carbon_cloth"

    csv_path = tmp_path / "verified.csv"
    long_df.to_csv(csv_path, index=False)
    res = validate_dataset(csv_path, require_approved=True)
    assert res.n_rows == 1
    assert schema_main([str(csv_path), "--require-approved"]) == 0
