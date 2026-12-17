"""Unit tests for unit harmonization, separated bases, COD flags, and data-quality reports."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfc.harmonize import (
    build_data_quality_report,
    harmonize_dataset,
    write_harmonized_outputs,
)
from mfc.harmonize import main as harmonize_main


def _sample_verified_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment_id": "exp_anode",
                "paper_id": "paper_1",
                "doi": "10.1000/h.1",
                "lab_group": "Lab_A",
                "extractor": "human",
                "verification_status": "approved",
                "reactor_configuration": "single_chamber",
                "substrate": "acetate",
                "substrate_concentration": 1000.0,
                "substrate_concentration_unit": "mg/L",
                "cod_raw": None,
                "cod_unit": None,
                "anode_material": "carbon_brush",
                "cathode_material": "pt_carbon_cloth",
                "anode_area_raw": 20.0,
                "anode_area_unit": "cm2",
                "cathode_area_raw": 10.0,
                "cathode_area_unit": "cm2",
                "reactor_volume_raw": 50.0,
                "reactor_volume_unit": "mL",
                "ocv_v": 0.6,
                "internal_resistance_raw": 50.0,
                "internal_resistance_unit": "ohm",
                "pmax_raw": 0.5,
                "pmax_unit": "W/m2",
                "pmax_basis": "anode_area",
            },
            {
                "experiment_id": "exp_cathode_no_anode",
                "paper_id": "paper_2",
                "doi": "10.1000/h.2",
                "lab_group": "Lab_B",
                "extractor": "human",
                "verification_status": "approved",
                "reactor_configuration": "single_chamber",
                "substrate": "domestic_wastewater",
                "substrate_concentration": 500.0,
                "substrate_concentration_unit": "mg/L",
                "cod_raw": None,
                "cod_unit": None,
                "anode_area_raw": None,
                "anode_area_unit": None,
                "cathode_area_raw": 7.0,
                "cathode_area_unit": "cm2",
                "reactor_volume_raw": None,
                "reactor_volume_unit": None,
                "pmax_raw": 800.0,
                "pmax_unit": "mW/m2",
                "pmax_basis": "cathode_area",
            },
            {
                "experiment_id": "exp_volume_with_anode",
                "paper_id": "paper_2",
                "doi": "10.1000/h.2",
                "lab_group": "Lab_B",
                "extractor": "human",
                "verification_status": "approved",
                "reactor_configuration": "dual_chamber",
                "substrate": "glucose",
                "cod_raw": 1.5,
                "cod_unit": "g/L",
                "anode_area_raw": 10.0,
                "anode_area_unit": "cm2",
                "cathode_area_raw": None,
                "cathode_area_unit": None,
                "reactor_volume_raw": 0.2,
                "reactor_volume_unit": "L",
                "internal_resistance_raw": 100.0,
                "internal_resistance_unit": "ohm*cm2",
                "pmax_raw": 25.0,
                "pmax_unit": "W/m3",
                "pmax_basis": "reactor_volume",
            },
        ]
    )


def test_hand_calculated_power_geometry_and_resistance_conversions() -> None:
    """Verify exact unit math and strict preservation of raw columns."""
    df_in = _sample_verified_df()
    df = harmonize_dataset(df_in, require_approved=True)

    # Raw columns remain completely untouched
    assert df.loc[0, "pmax_raw"] == pytest.approx(0.5)
    assert df.loc[0, "pmax_unit"] == "W/m2"
    assert df.loc[0, "anode_area_raw"] == pytest.approx(20.0)
    assert df.loc[0, "anode_area_unit"] == "cm2"

    # Row 0: 0.5 W/m2 anode, A_anode=0.002 m2, A_cathode=0.001 m2, V=5e-5 m3
    assert df.loc[0, "anode_area_m2"] == pytest.approx(0.002)
    assert df.loc[0, "cathode_area_m2"] == pytest.approx(0.001)
    assert df.loc[0, "reactor_volume_m3"] == pytest.approx(5e-5)
    assert df.loc[0, "Pmax_mW_m2_anode"] == pytest.approx(500.0)
    assert df.loc[0, "Pmax_W_m2_anode"] == pytest.approx(0.5)
    assert df.loc[0, "log10_Pmax_mW_m2_anode"] == pytest.approx(math.log10(500.0))
    assert df.loc[0, "Pmax_mW_m2_cathode"] == pytest.approx(1000.0)
    assert df.loc[0, "Pmax_W_m3_volume"] == pytest.approx(20.0)
    assert df.loc[0, "pmax_anode_conversion_source"] == "direct"
    assert df.loc[0, "R_int_ohm"] == pytest.approx(50.0)
    assert df.loc[0, "R_area_ohm_m2"] == pytest.approx(0.1)

    # Row 1: cathode basis without anode_area must leave anode power blank (never mixed)
    assert df.loc[1, "Pmax_mW_m2_cathode"] == pytest.approx(800.0)
    assert np.isnan(df.loc[1, "Pmax_mW_m2_anode"])
    assert np.isnan(df.loc[1, "log10_Pmax_mW_m2_anode"])
    assert np.isnan(df.loc[1, "Pmax_W_m3_volume"])

    # Row 2: 25 W/m3 * 0.0002 m3 = 0.005 W -> / 0.001 m2 = 5 W/m2 = 5000 mW/m2
    assert df.loc[2, "Pmax_W_m3_volume"] == pytest.approx(25.0)
    assert df.loc[2, "Pmax_mW_m2_anode"] == pytest.approx(5000.0)
    assert df.loc[2, "pmax_anode_conversion_source"] == "converted_from_reactor_volume"
    assert df.loc[2, "R_area_ohm_m2"] == pytest.approx(0.01)
    assert df.loc[2, "R_int_ohm"] == pytest.approx(10.0)


def test_cod_conversion_only_when_defensible_and_flagged() -> None:
    """Stoichiometric COD conversion applies to acetate; complex wastewater remains null."""
    df = harmonize_dataset(_sample_verified_df(), require_approved=True)

    # Acetate 1000 mg/L * 0.78 = 780 mg COD/L, flagged
    assert df.loc[0, "COD_mg_L"] == pytest.approx(780.0)
    assert bool(df.loc[0, "cod_converted_flag"]) is True
    assert df.loc[0, "cod_conversion_method"] == "stoichiometric_acetate"

    # Domestic wastewater without reported COD stays NaN
    assert np.isnan(df.loc[1, "COD_mg_L"])
    assert bool(df.loc[1, "cod_converted_flag"]) is False

    # Direct COD 1.5 g/L -> 1500 mg/L, not flagged as converted
    assert df.loc[2, "COD_mg_L"] == pytest.approx(1500.0)
    assert bool(df.loc[2, "cod_converted_flag"]) is False
    assert df.loc[2, "cod_conversion_method"] == "direct_cod"


def test_data_quality_report_outputs_and_cli(tmp_path: Path) -> None:
    """Generates dataset_v1.parquet, data dictionary CSV, and data-quality JSON report."""
    df_in = _sample_verified_df()
    df_harm = harmonize_dataset(df_in, require_approved=True)
    report = build_data_quality_report(df_harm)

    assert report["n_rows"] == 3
    assert report["n_papers"] == 2
    assert report["n_labs"] == 2
    assert report["rows_per_paper"] == {"paper_2": 2, "paper_1": 1}
    assert report["physics_coverage"]["both_ocv_and_R_area"] == pytest.approx(1.0 / 3.0)

    pq_out = tmp_path / "dataset_v1.parquet"
    dict_out = tmp_path / "data_dictionary.csv"
    rep_out = tmp_path / "data_quality_report.json"
    write_harmonized_outputs(
        df_harm, report, parquet_path=pq_out, dictionary_path=dict_out, report_path=rep_out
    )
    assert pq_out.exists()
    assert dict_out.exists()
    assert rep_out.exists()
    assert pd.read_parquet(pq_out).shape[0] == 3
    assert "Pmax_mW_m2_anode" in pd.read_csv(dict_out)["column_name"].tolist()
    assert json.loads(rep_out.read_text(encoding="utf-8"))["n_rows"] == 3

    # CLI test
    csv_in = tmp_path / "verified.csv"
    df_in.to_csv(csv_in, index=False)
    cli_pq = tmp_path / "cli_v1.parquet"
    assert (
        harmonize_main(
            [
                str(csv_in),
                "--output",
                str(cli_pq),
                "--dictionary",
                str(tmp_path / "cli_dict.csv"),
                "--report",
                str(tmp_path / "cli_rep.json"),
            ]
        )
        == 0
    )
    assert cli_pq.exists()
