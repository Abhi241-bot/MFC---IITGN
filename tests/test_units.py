"""Exponent-style units ("mW m-2") must be read like slash-style units ("mW/m2")."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from mfc.extraction.data_validator import validate_extracted_records
from mfc.harmonize import _AREA_POWER_TO_MW_M2, _VOL_POWER_TO_W_M3, normalize_unit
from mfc.units import normalize_unit_string


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("mW m-2", "mw/m2"),
        ("mW m\u22122", "mw/m2"),
        ("mW m^-2", "mw/m2"),
        ("mW/m2", "mw/m2"),
        ("W m-2", "w/m2"),
        ("Wm-3", "w/m3"),
        ("W m-3", "w/m3"),
        ("mW cm-2", "mw/cm2"),
        ("\u03bcW cm-2", "uw/cm2"),
        ("mg L-1", "mg/l"),
        ("mS cm-1", "ms/cm"),
        ("mg O2 L-1", "mgo2/l"),
        ("kg COD m-3 d-1", "kgcod/m3/d"),
        ("MΩ", "megaohm"),
        ("mΩ", "mohm"),
        ("Ω cm2", "ohmcm2"),
    ],
)
def test_exponent_and_slash_units_share_one_key(raw: str, key: str) -> None:
    assert normalize_unit_string(raw) == key


def test_blank_and_missing_units() -> None:
    assert normalize_unit_string(None) == ""
    assert normalize_unit_string(math.nan) == ""
    assert normalize_unit("") == ""
    assert normalize_unit(pd.NA) == ""


@pytest.mark.parametrize(
    "unit", ["mW m-2", "W m\u22122", "mW cm-2", "\u03bcW cm-2", "Wm-3", "W m-3", "mW/m2"]
)
def test_every_pilot_pmax_unit_is_harmonizable(unit: str) -> None:
    key = normalize_unit(unit)
    assert key in _AREA_POWER_TO_MW_M2 or key in _VOL_POWER_TO_W_M3


def _record(**measurements: dict) -> dict:
    return {
        "experiment_id": "p::exp_1",
        "paper_id": "p",
        "pmax_basis": "anode_area",
        "verification_status": "pending",
        "measurements": {
            name: {"reported": True, "page_number": 1, "source_text": "quote", **m}
            for name, m in measurements.items()
        },
    }


def _flags(record: dict) -> dict[str, str]:
    out = validate_extracted_records([record])[0]
    return {
        name: m.get("flag_reason") or ""
        for name, m in out["measurements"].items()
        if m.get("is_flagged")
    }


def test_exponent_units_are_not_flagged_as_unrecognized() -> None:
    flags = _flags(
        _record(
            maximum_power_density={"raw_value": "450", "raw_numeric": 450.0, "raw_unit": "mW m-2"},
            cod={"raw_value": "1200", "raw_numeric": 1200.0, "raw_unit": "mg O2 L-1"},
            conductivity={"raw_value": "2.5", "raw_numeric": 2.5, "raw_unit": "mS cm-1"},
        )
    )
    assert not any("unrecognized unit" in reason for reason in flags.values())


def test_exponent_unit_pmax_is_range_checked() -> None:
    flags = _flags(
        _record(
            maximum_power_density={
                "raw_value": "256.4",
                "raw_numeric": 256.4,
                "raw_unit": "mW cm-2",
            }
        )
    )
    assert "outside" in flags["maximum_power_density"]


@pytest.mark.parametrize("raw", ["54.88 to 70.39", "-369±97", "5.2-7.3", "ca. 400", "1, 2, 3"])
def test_values_that_are_not_one_number_are_flagged(raw: str) -> None:
    flags = _flags(_record(ocv={"raw_value": raw, "raw_unit": "mV"}))
    assert "not a single number" in flags["ocv"]


@pytest.mark.parametrize("raw", ["0.72", "\u22120.35", "1,250", "1e3"])
def test_plain_numbers_and_text_fields_are_not_flagged(raw: str) -> None:
    flags = _flags(
        _record(
            external_resistance={"raw_value": raw, "raw_unit": "ohm"},
            substrate={"raw_value": "sodium acetate and peptone"},
        )
    )
    assert "external_resistance" not in flags or "single number" not in flags[
        "external_resistance"
    ]
    assert "substrate" not in flags
