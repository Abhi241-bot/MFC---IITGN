"""Non-destructive validation flagging unit, range, basis, and consistency issues."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mfc.extraction.database import (
    apply_validation_flags,
    list_digitized_figures,
    list_experiments,
)
from mfc.units import normalize_unit_string

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

_AREA_UNITS_TO_M2: dict[str, float] = {
    "m2": 1.0,
    "m^2": 1.0,
    "cm2": 1e-4,
    "cm^2": 1e-4,
    "mm2": 1e-6,
    "mm^2": 1e-6,
}

_VOLUME_UNITS_TO_M3: dict[str, float] = {
    "m3": 1.0,
    "m^3": 1.0,
    "l": 1e-3,
    "ml": 1e-6,
    "ul": 1e-9,
    "cm3": 1e-6,
    "cm^3": 1e-6,
}

_OHM_UNITS_TO_OHM: dict[str, float] = {
    "ohm": 1.0,
    "ohms": 1.0,
    "ω": 1.0,
    "kohm": 1e3,
    "mohm": 1e-3,  # milli-ohm; mega-ohm is normalized to "megaohm" by normalize_unit_token
    "megaohm": 1e6,
}

_AREA_RESISTANCE_UNITS_TO_OHM_M2: dict[str, float] = {
    "ohm·m2": 1.0,
    "ohm*m2": 1.0,
    "ohmm2": 1.0,
    "ohm·m^2": 1.0,
    "ohm*m^2": 1.0,
    "ohmm^2": 1.0,
    "ohm·cm2": 1e-4,
    "ohm*cm2": 1e-4,
    "ohmcm2": 1e-4,
    "ohm·cm^2": 1e-4,
    "ohm*cm^2": 1e-4,
    "ohmcm^2": 1e-4,
}

_AREA_POWER_UNITS_TO_MW_M2: dict[str, float] = {
    "mw/m2": 1.0,
    "mw/m^2": 1.0,
    "w/m2": 1e3,
    "w/m^2": 1e3,
    "mw/cm2": 1e4,
    "mw/cm^2": 1e4,
    "uw/cm2": 10.0,
    "uw/cm^2": 10.0,
}

_VOL_POWER_UNITS_TO_W_M3: dict[str, float] = {
    "w/m3": 1.0,
    "w/m^3": 1.0,
    "mw/m3": 1e-3,
    "mw/m^3": 1e-3,
    "w/l": 1e3,
    "mw/l": 1.0,
}

_ALLOWED_UNITS_BY_PARAM: dict[str, frozenset[str]] = {
    "substrate_concentration": frozenset(
        {
            "mg/l", "g/l", "mm", "mmol/l", "m", "mol/l", "g/l cod",
            "mg cod/l", "mg-cod/l", "g cod/l", "g-cod/l", "mg o2/l",
        }
    ),
    "cod": frozenset(
        {"mg/l", "g/l", "mg cod/l", "g cod/l", "mg-cod/l", "g-cod/l", "mg o2/l", "g o2/l"}
    ),
    "anode_area": frozenset(_AREA_UNITS_TO_M2),
    "cathode_area": frozenset(_AREA_UNITS_TO_M2),
    "reactor_volume": frozenset(_VOLUME_UNITS_TO_M3),
    "temperature": frozenset({"c", "degc", "°c", "k"}),
    "ph": frozenset({"", "ph", "unitless"}),
    "conductivity": frozenset({"ms/cm", "us/cm", "µs/cm", "s/m", "ms/m"}),
    "external_resistance": frozenset(_OHM_UNITS_TO_OHM),
    "ocv": frozenset({"v", "mv"}),
    "internal_resistance": frozenset(
        {*_OHM_UNITS_TO_OHM, *_AREA_RESISTANCE_UNITS_TO_OHM_M2}
    ),
    "maximum_power_density": frozenset(
        {*_AREA_POWER_UNITS_TO_MW_M2, *_VOL_POWER_UNITS_TO_W_M3}
    ),
    "coulombic_efficiency": frozenset({"%", "percent", "fraction"}),
    "cod_removal": frozenset({"%", "percent", "fraction"}),
}


@dataclass(frozen=True)
class ValidationConfig:
    """Bounds and consistency tolerances loaded from YAML."""

    coulombic_efficiency_bounds: tuple[float, float]
    cod_removal_bounds: tuple[float, float]
    cod_mg_l_bounds: tuple[float, float]
    ocv_plausible_bounds_v: tuple[float, float]
    ph_bounds: tuple[float, float]
    temperature_c_bounds: tuple[float, float]
    pmax_mw_m2_bounds: tuple[float, float]
    pmax_w_m3_bounds: tuple[float, float]
    vip_upper_tolerance: float
    vip_lower_factor: float


def load_validation_config(config_path: Path = DEFAULT_CONFIG_PATH) -> ValidationConfig:
    """Load validation bounds and tolerances from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val = cfg["validation"]
    return ValidationConfig(
        coulombic_efficiency_bounds=(
            float(val["coulombic_efficiency_bounds"][0]),
            float(val["coulombic_efficiency_bounds"][1]),
        ),
        cod_removal_bounds=(
            float(val["cod_removal_bounds"][0]),
            float(val["cod_removal_bounds"][1]),
        ),
        cod_mg_l_bounds=(
            float(val["cod_mg_l_bounds"][0]),
            float(val["cod_mg_l_bounds"][1]),
        ),
        ocv_plausible_bounds_v=(
            float(val["ocv_plausible_bounds_v"][0]),
            float(val["ocv_plausible_bounds_v"][1]),
        ),
        ph_bounds=(float(val["ph_bounds"][0]), float(val["ph_bounds"][1])),
        temperature_c_bounds=(
            float(val["temperature_c_bounds"][0]),
            float(val["temperature_c_bounds"][1]),
        ),
        pmax_mw_m2_bounds=(
            float(val["pmax_mw_m2_bounds"][0]),
            float(val["pmax_mw_m2_bounds"][1]),
        ),
        pmax_w_m3_bounds=(
            float(val["pmax_w_m3_bounds"][0]),
            float(val["pmax_w_m3_bounds"][1]),
        ),
        vip_upper_tolerance=float(val["vip_upper_tolerance"]),
        vip_lower_factor=float(val["vip_lower_factor"]),
    )


def normalize_unit_token(unit: str | None) -> str:
    """Normalize unit notation for comparison without modifying raw data (see mfc.units)."""
    return normalize_unit_string(unit)


# Allowed-unit sets are compared against normalized tokens, so normalize them the same way
# (e.g. "mg cod/l" -> "mgcod/l", "°c" -> "c"); otherwise such entries could never match.
_ALLOWED_UNITS_BY_PARAM = {
    param: frozenset(normalize_unit_token(u) for u in units)
    for param, units in _ALLOWED_UNITS_BY_PARAM.items()
}

_THOUSANDS_SEP_RE = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


def parse_numeric_string(raw: str) -> float | None:
    """Parse a numeric string; commas are accepted only as thousands separators.

    A decimal comma such as "0,5" is ambiguous and returns None (left for human review)
    instead of being silently read as 5.
    """
    cleaned = raw.strip().replace("\u2212", "-")
    if "," in cleaned:
        if not _THOUSANDS_SEP_RE.match(cleaned):
            return None
        cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _measurements_as_dict(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_meas = record.get("measurements") or {}
    if isinstance(raw_meas, dict):
        return raw_meas
    return {str(m["parameter_name"]): m for m in raw_meas if "parameter_name" in m}


def _to_float(m: dict[str, Any] | None) -> float | None:
    if not m or not m.get("reported", False):
        return None
    val = m.get("raw_numeric")
    if val is not None:
        return float(val)
    raw_val = m.get("raw_value")
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return float(raw_val)
    if isinstance(raw_val, str):
        return parse_numeric_string(raw_val)
    return None


def _add_issue(
    issues: list[dict[str, str]],
    meas: dict[str, Any] | None,
    *,
    code: str,
    message: str,
) -> None:
    issues.append({"code": code, "message": message})
    if meas is not None:
        meas["is_flagged"] = True
        existing = (meas.get("flag_reason") or "").strip()
        if message not in existing:
            meas["flag_reason"] = f"{existing}; {message}".strip("; ") if existing else message
        if meas.get("verification_status") in (None, "pending"):
            meas["verification_status"] = "needs_review"


def _convert_percentage_value(val: float, unit_tok: str) -> float:
    if unit_tok == "fraction":
        return val * 100.0
    return val


def _convert_temperature_c(val: float, unit_tok: str) -> float | None:
    if unit_tok in {"", "c", "degc"}:
        return val
    if unit_tok == "k":
        return val - 273.15
    return None


def _convert_ocv_v(val: float, unit_tok: str) -> float | None:
    if unit_tok in {"", "v"}:
        return val
    if unit_tok == "mv":
        return val / 1000.0
    return None


def _convert_cod_mg_l(val: float, unit_tok: str) -> float | None:
    if unit_tok in {"", "mg/l", "mgcod/l"}:
        return val
    if unit_tok in {"g/l", "gcod/l"}:
        return val * 1000.0
    return None


def _check_unit_and_basis(
    exp: dict[str, Any],
    meas_map: dict[str, dict[str, Any]],
    issues: list[dict[str, str]],
) -> None:
    pmax_basis = exp.get("pmax_basis")
    pmax_m = meas_map.get("maximum_power_density")
    if pmax_m and pmax_m.get("reported"):
        if pmax_basis not in {"anode_area", "cathode_area", "reactor_volume"}:
            _add_issue(
                issues,
                pmax_m,
                code="missing_pmax_basis",
                message="Reported maximum_power_density lacks valid pmax_basis "
                "(anode_area, cathode_area, or reactor_volume).",
            )
        pmax_unit = normalize_unit_token(pmax_m.get("raw_unit"))
        if pmax_basis in {"anode_area", "cathode_area"} and pmax_unit in _VOL_POWER_UNITS_TO_W_M3:
            _add_issue(
                issues,
                pmax_m,
                code="pmax_unit_basis_mismatch",
                message=f"Volumetric unit {pmax_m.get('raw_unit')!r} conflicts with "
                f"area-based pmax_basis={pmax_basis!r}.",
            )
        elif pmax_basis == "reactor_volume" and pmax_unit in _AREA_POWER_UNITS_TO_MW_M2:
            _add_issue(
                issues,
                pmax_m,
                code="pmax_unit_basis_mismatch",
                message=f"Area-based unit {pmax_m.get('raw_unit')!r} conflicts with "
                "pmax_basis='reactor_volume'.",
            )

    for param_name, meas in meas_map.items():
        if not meas.get("reported"):
            continue
        allowed = _ALLOWED_UNITS_BY_PARAM.get(param_name)
        if allowed is None:
            continue
        unit_tok = normalize_unit_token(meas.get("raw_unit"))
        if param_name == "ph":
            if unit_tok not in allowed:
                _add_issue(
                    issues,
                    meas,
                    code="unexpected_unit",
                    message=f"Unexpected unit {meas.get('raw_unit')!r} for {param_name}.",
                )
        elif not unit_tok or unit_tok not in allowed:
            _add_issue(
                issues,
                meas,
                code="unit_consistency",
                message=f"Missing or unrecognized unit {meas.get('raw_unit')!r} for {param_name}.",
            )


# Fields whose raw value is text by nature; every other extraction field must be one number.
_TEXT_FIELDS = frozenset(
    {"substrate", "reactor_configuration", "anode_material", "cathode_material"}
)


def _check_single_number(
    meas_map: dict[str, dict[str, Any]],
    issues: list[dict[str, str]],
) -> None:
    """Flag reported numeric fields whose raw value is not one plain number.

    Ranges ("54.88 to 70.39"), mean ± SD ("-369±97") and free text cannot be used as a
    single training value; a reviewer must choose, split, or reject them. Nothing is changed.
    """
    for param_name, meas in meas_map.items():
        if param_name in _TEXT_FIELDS or not meas.get("reported"):
            continue
        raw_val = meas.get("raw_value")
        if raw_val is None or isinstance(raw_val, (int, float)):
            continue
        text = str(raw_val).strip()
        if text and parse_numeric_string(text) is None:
            _add_issue(
                issues,
                meas,
                code="not_single_number",
                message=f"Raw value {text!r} for {param_name} is not a single number "
                "(range, ± or text); a reviewer must choose, split or reject it.",
            )


def _check_missing_and_provenance(
    exp: dict[str, Any],
    meas_map: dict[str, dict[str, Any]],
    issues: list[dict[str, str]],
) -> None:
    for required_param in ("maximum_power_density", "substrate", "reactor_configuration"):
        m = meas_map.get(required_param)
        if not m or not m.get("reported"):
            _add_issue(
                issues,
                m,
                code="missing_critical_field",
                message=f"Critical field {required_param!r} is missing (left null).",
            )

    for param_name, meas in meas_map.items():
        if meas.get("reported"):
            if not (meas.get("source_text") or "").strip():
                _add_issue(
                    issues,
                    meas,
                    code="missing_provenance_quote",
                    message=f"Reported {param_name} lacks supporting source_text.",
                )
            if meas.get("page_number") is None and not meas.get("table_or_figure_id"):
                _add_issue(
                    issues,
                    meas,
                    code="missing_provenance_location",
                    message=f"Reported {param_name} lacks page_number or table_or_figure_id.",
                )
        elif meas.get("raw_value") is not None or meas.get("raw_numeric") is not None:
            _add_issue(
                issues,
                meas,
                code="unreported_non_null",
                message=f"Unreported {param_name} unexpectedly contains a non-null raw value.",
            )

    if not exp.get("paper_id"):
        _add_issue(issues, None, code="missing_paper_id", message="Experiment lacks paper_id.")


def _check_ranges_and_physics(
    exp: dict[str, Any],
    meas_map: dict[str, dict[str, Any]],
    cfg: ValidationConfig,
    issues: list[dict[str, str]],
) -> None:
    # Strictly positive geometry/resistance checks
    for pos_param in ("anode_area", "cathode_area", "reactor_volume", "internal_resistance"):
        m = meas_map.get(pos_param)
        val = _to_float(m)
        if val is not None and val <= 0.0:
            _add_issue(
                issues,
                m,
                code="non_positive_value",
                message=f"{pos_param} must be > 0 (observed {val}).",
            )

    for nonneg_param in (
        "external_resistance",
        "conductivity",
        "substrate_concentration",
        "cod",
    ):
        m = meas_map.get(nonneg_param)
        val = _to_float(m)
        if val is not None and val < 0.0:
            _add_issue(
                issues,
                m,
                code="negative_value",
                message=f"{nonneg_param} cannot be negative (observed {val}).",
            )

    # Temperature
    temp_m = meas_map.get("temperature")
    temp_val = _to_float(temp_m)
    if temp_val is not None and temp_m is not None:
        temp_c = _convert_temperature_c(temp_val, normalize_unit_token(temp_m.get("raw_unit")))
        lo, hi = cfg.temperature_c_bounds
        if temp_c is not None and (temp_c < lo or temp_c > hi):
            _add_issue(
                issues,
                temp_m,
                code="temperature_out_of_range",
                message=f"Temperature {temp_c:.2f} C outside plausible range [{lo}, {hi}].",
            )

    # pH
    ph_m = meas_map.get("ph")
    ph_val = _to_float(ph_m)
    if ph_val is not None:
        lo, hi = cfg.ph_bounds
        if ph_val < lo or ph_val > hi:
            _add_issue(
                issues,
                ph_m,
                code="ph_out_of_range",
                message=f"pH {ph_val} outside valid range [{lo}, {hi}].",
            )

    # OCV
    ocv_m = meas_map.get("ocv")
    ocv_raw = _to_float(ocv_m)
    if ocv_raw is not None and ocv_m is not None:
        ocv_v = _convert_ocv_v(ocv_raw, normalize_unit_token(ocv_m.get("raw_unit")))
        lo, hi = cfg.ocv_plausible_bounds_v
        if ocv_v is not None and (ocv_v < lo or ocv_v > hi):
            _add_issue(
                issues,
                ocv_m,
                code="ocv_out_of_range",
                message=f"OCV {ocv_v:.3f} V outside plausible MFC range [{lo}, {hi}].",
            )

    # Coulombic efficiency
    ce_m = meas_map.get("coulombic_efficiency")
    ce_raw = _to_float(ce_m)
    if ce_raw is not None and ce_m is not None:
        ce_pct = _convert_percentage_value(ce_raw, normalize_unit_token(ce_m.get("raw_unit")))
        lo, hi = cfg.coulombic_efficiency_bounds
        if ce_pct < lo or ce_pct > hi:
            _add_issue(
                issues,
                ce_m,
                code="invalid_ce_range",
                message=f"Coulombic efficiency {ce_pct:.2f}% outside [{lo}, {hi}]%.",
            )

    # COD removal
    cod_rem_m = meas_map.get("cod_removal")
    cod_rem_raw = _to_float(cod_rem_m)
    if cod_rem_raw is not None and cod_rem_m is not None:
        rem_pct = _convert_percentage_value(
            cod_rem_raw, normalize_unit_token(cod_rem_m.get("raw_unit"))
        )
        lo, hi = cfg.cod_removal_bounds
        if rem_pct < lo or rem_pct > hi:
            _add_issue(
                issues,
                cod_rem_m,
                code="invalid_cod_removal_range",
                message=f"COD removal {rem_pct:.2f}% outside [{lo}, {hi}]%.",
            )

    # COD concentration
    cod_m = meas_map.get("cod")
    cod_raw = _to_float(cod_m)
    if cod_raw is not None and cod_m is not None:
        cod_mg_l = _convert_cod_mg_l(cod_raw, normalize_unit_token(cod_m.get("raw_unit")))
        lo, hi = cfg.cod_mg_l_bounds
        if cod_mg_l is not None and (cod_mg_l < lo or cod_mg_l > hi):
            _add_issue(
                issues,
                cod_m,
                code="invalid_cod_range",
                message=f"COD {cod_mg_l:.1f} mg/L outside plausible range [{lo}, {hi}].",
            )

    # Power density magnitude
    pmax_m = meas_map.get("maximum_power_density")
    pmax_raw = _to_float(pmax_m)
    if pmax_raw is not None and pmax_m is not None:
        unit_tok = normalize_unit_token(pmax_m.get("raw_unit"))
        if pmax_raw <= 0.0:
            _add_issue(
                issues,
                pmax_m,
                code="non_positive_pmax",
                message=f"maximum_power_density must be > 0 (observed {pmax_raw}).",
            )
        elif unit_tok in _AREA_POWER_UNITS_TO_MW_M2:
            p_mw_m2 = pmax_raw * _AREA_POWER_UNITS_TO_MW_M2[unit_tok]
            lo, hi = cfg.pmax_mw_m2_bounds
            if p_mw_m2 < lo or p_mw_m2 > hi:
                _add_issue(
                    issues,
                    pmax_m,
                    code="pmax_out_of_range",
                    message=f"Areal Pmax {p_mw_m2:.2f} mW/m2 outside [{lo}, {hi}].",
                )
        elif unit_tok in _VOL_POWER_UNITS_TO_W_M3:
            p_w_m3 = pmax_raw * _VOL_POWER_UNITS_TO_W_M3[unit_tok]
            lo, hi = cfg.pmax_w_m3_bounds
            if p_w_m3 < lo or p_w_m3 > hi:
                _add_issue(
                    issues,
                    pmax_m,
                    code="pmax_out_of_range",
                    message=f"Volumetric Pmax {p_w_m3:.2f} W/m3 outside [{lo}, {hi}].",
                )


def _check_vip_consistency(
    exp: dict[str, Any],
    meas_map: dict[str, dict[str, Any]],
    cfg: ValidationConfig,
    issues: list[dict[str, str]],
) -> None:
    """Check OCV^2 / (4 * R_int) consistency against reported Pmax where units permit."""
    ocv_m = meas_map.get("ocv")
    rint_m = meas_map.get("internal_resistance")
    pmax_m = meas_map.get("maximum_power_density")
    ocv_raw = _to_float(ocv_m)
    rint_raw = _to_float(rint_m)
    pmax_raw = _to_float(pmax_m)
    if ocv_raw is None or rint_raw is None or pmax_raw is None:
        return
    if ocv_m is None or rint_m is None or pmax_m is None:
        return
    if rint_raw <= 0.0:
        return

    ocv_v = _convert_ocv_v(ocv_raw, normalize_unit_token(ocv_m.get("raw_unit")))
    rint_tok = normalize_unit_token(rint_m.get("raw_unit"))
    pmax_tok = normalize_unit_token(pmax_m.get("raw_unit"))
    basis = exp.get("pmax_basis")
    if ocv_v is None or basis not in {"anode_area", "cathode_area", "reactor_volume"}:
        return

    p_theor_matched: float | None = None
    p_reported_matched: float | None = None

    if rint_tok in _OHM_UNITS_TO_OHM:
        r_ohm = rint_raw * _OHM_UNITS_TO_OHM[rint_tok]
        p_total_w = (ocv_v**2) / (4.0 * r_ohm)
        if basis in {"anode_area", "cathode_area"} and pmax_tok in _AREA_POWER_UNITS_TO_MW_M2:
            area_param = "anode_area" if basis == "anode_area" else "cathode_area"
            area_m = meas_map.get(area_param)
            area_raw = _to_float(area_m)
            area_tok = normalize_unit_token(area_m.get("raw_unit")) if area_m else ""
            if area_raw and area_raw > 0 and area_tok in _AREA_UNITS_TO_M2:
                area_m2 = area_raw * _AREA_UNITS_TO_M2[area_tok]
                p_theor_matched = (p_total_w * 1000.0) / area_m2  # mW/m2
                p_reported_matched = pmax_raw * _AREA_POWER_UNITS_TO_MW_M2[pmax_tok]
        elif basis == "reactor_volume" and pmax_tok in _VOL_POWER_UNITS_TO_W_M3:
            vol_m = meas_map.get("reactor_volume")
            vol_raw = _to_float(vol_m)
            vol_tok = normalize_unit_token(vol_m.get("raw_unit")) if vol_m else ""
            if vol_raw and vol_raw > 0 and vol_tok in _VOLUME_UNITS_TO_M3:
                vol_m3 = vol_raw * _VOLUME_UNITS_TO_M3[vol_tok]
                p_theor_matched = p_total_w / vol_m3  # W/m3
                p_reported_matched = pmax_raw * _VOL_POWER_UNITS_TO_W_M3[pmax_tok]
    elif (
        rint_tok in _AREA_RESISTANCE_UNITS_TO_OHM_M2
        and basis in {"anode_area", "cathode_area"}
        and pmax_tok in _AREA_POWER_UNITS_TO_MW_M2
    ):
        r_ohm_m2 = rint_raw * _AREA_RESISTANCE_UNITS_TO_OHM_M2[rint_tok]
        p_theor_matched = ((ocv_v**2) / (4.0 * r_ohm_m2)) * 1000.0  # mW/m2
        p_reported_matched = pmax_raw * _AREA_POWER_UNITS_TO_MW_M2[pmax_tok]

    if p_theor_matched is None or p_reported_matched is None or p_theor_matched <= 0:
        return

    ratio = p_reported_matched / p_theor_matched
    if ratio > (1.0 + cfg.vip_upper_tolerance):
        _add_issue(
            issues,
            pmax_m,
            code="vip_exceeds_circuit_bound",
            message=(
                f"Reported Pmax ({p_reported_matched:.2f}) exceeds OCV^2/(4*R_int) "
                f"({p_theor_matched:.2f}) by ratio {ratio:.2f}."
            ),
        )
    elif ratio < cfg.vip_lower_factor:
        _add_issue(
            issues,
            pmax_m,
            code="vip_below_expected_ratio",
            message=(
                f"Reported Pmax ({p_reported_matched:.2f}) is much lower than "
                f"OCV^2/(4*R_int) ({p_theor_matched:.2f}); ratio={ratio:.3f}."
            ),
        )


def _check_duplicates(
    validated: list[dict[str, Any]],
) -> None:
    seen_within_paper: dict[tuple[Any, ...], int] = {}
    seen_cross_paper: dict[tuple[Any, ...], tuple[int, str]] = {}

    for idx, exp in enumerate(validated):
        meas_map = _measurements_as_dict(exp)
        paper_id = str(exp.get("paper_id") or "")
        pmax_val = _to_float(meas_map.get("maximum_power_density"))
        pmax_unit = normalize_unit_token(
            (meas_map.get("maximum_power_density") or {}).get("raw_unit")
        )
        ocv_val = _to_float(meas_map.get("ocv"))
        config_sig = str(exp.get("reactor_configuration") or "").strip().lower()
        sub_sig = str(exp.get("substrate") or "").strip().lower()
        anode_sig = str(exp.get("anode_material") or "").strip().lower()
        cathode_sig = str(exp.get("cathode_material") or "").strip().lower()

        within_key = (
            paper_id,
            config_sig,
            sub_sig,
            anode_sig,
            cathode_sig,
            pmax_val,
            pmax_unit,
            ocv_val,
        )
        if pmax_val is not None and within_key in seen_within_paper:
            prev_idx = seen_within_paper[within_key]
            _add_issue(
                exp["validation_issues"],
                meas_map.get("maximum_power_density"),
                code="duplicate_experiment_in_paper",
                message=f"Potential duplicate of experiment #{prev_idx + 1} in {paper_id}.",
            )
            exp["is_flagged"] = True
        else:
            seen_within_paper[within_key] = idx

        cross_key = (sub_sig, anode_sig, cathode_sig, pmax_val, pmax_unit, ocv_val)
        if pmax_val is not None and ocv_val is not None and sub_sig:
            if cross_key in seen_cross_paper:
                prev_idx, prev_paper = seen_cross_paper[cross_key]
                if prev_paper != paper_id:
                    _add_issue(
                        exp["validation_issues"],
                        meas_map.get("maximum_power_density"),
                        code="potential_cross_paper_duplicate",
                        message=(
                            f"Matches condition/values in {prev_paper} "
                            f"(experiment #{prev_idx + 1}); verify before training."
                        ),
                    )
                    exp["is_flagged"] = True
            else:
                seen_cross_paper[cross_key] = (idx, paper_id)


def _check_digitized_curve_consistency(
    exp: dict[str, Any],
    meas_map: dict[str, dict[str, Any]],
    digitized_by_paper: dict[str, list[dict[str, Any]]],
    cfg: ValidationConfig,
    issues: list[dict[str, str]],
) -> None:
    paper_id = str(exp.get("paper_id") or "")
    figs = digitized_by_paper.get(paper_id) or []
    if not figs:
        return
    ocv_m = meas_map.get("ocv")
    ocv_raw = _to_float(ocv_m)
    if ocv_raw is None or ocv_m is None:
        return
    ocv_v = _convert_ocv_v(ocv_raw, normalize_unit_token(ocv_m.get("raw_unit")))
    if ocv_v is None:
        return

    for fig in figs:
        y_unit = normalize_unit_token(fig.get("y_axis_unit"))
        points = fig.get("digitized_points") or []
        if y_unit not in {"v", "mv"} or not points:
            continue
        sorted_pts = sorted(points, key=lambda pt: float(pt["x"]))
        y0 = float(sorted_pts[0]["y"])
        fig_ocv_v = y0 / 1000.0 if y_unit == "mv" else y0
        if fig_ocv_v > 0:
            rel_diff = abs(ocv_v - fig_ocv_v) / max(ocv_v, fig_ocv_v)
            if rel_diff > cfg.vip_upper_tolerance:
                _add_issue(
                    issues,
                    ocv_m,
                    code="vip_figure_ocv_mismatch",
                    message=(
                        f"Reported OCV ({ocv_v:.3f} V) differs from digitized "
                        f"{fig.get('figure_id')} zero-current intercept ({fig_ocv_v:.3f} V)."
                    ),
                )


def validate_extracted_records(
    records: Sequence[dict[str, Any]],
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    digitized_figures: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Flag suspicious or inconsistent values without overwriting raw extracted data."""
    cfg = load_validation_config(config_path)
    digitized_by_paper: dict[str, list[dict[str, Any]]] = {}
    for fig in digitized_figures:
        pid = str(fig.get("paper_id") or "")
        digitized_by_paper.setdefault(pid, []).append(fig)

    validated: list[dict[str, Any]] = []
    for raw_record in records:
        exp = copy.deepcopy(raw_record)
        meas_map = _measurements_as_dict(exp)
        issues: list[dict[str, str]] = list(exp.get("validation_issues") or [])

        _check_unit_and_basis(exp, meas_map, issues)
        _check_single_number(meas_map, issues)
        _check_missing_and_provenance(exp, meas_map, issues)
        _check_ranges_and_physics(exp, meas_map, cfg, issues)
        _check_vip_consistency(exp, meas_map, cfg, issues)
        _check_digitized_curve_consistency(exp, meas_map, digitized_by_paper, cfg, issues)

        exp["validation_issues"] = issues
        exp["is_flagged"] = bool(
            issues or any(bool(m.get("is_flagged")) for m in meas_map.values())
        )
        if exp["is_flagged"] and exp.get("verification_status") in (None, "pending"):
            exp["verification_status"] = "needs_review"
        validated.append(exp)

    _check_duplicates(validated)
    return validated


def validate_database_experiments(
    db_path: Path,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Validate all stored SQLite experiments non-destructively and persist flags."""
    experiments = list_experiments(db_path)
    digitized = list_digitized_figures(db_path)
    validated = validate_extracted_records(
        experiments, config_path=config_path, digitized_figures=digitized
    )
    persisted = apply_validation_flags(db_path, validated)
    return {
        "total_experiments": len(validated),
        "flagged_experiments": persisted["flagged_experiments"],
        "flagged_measurements": persisted["flagged_measurements"],
        "records": validated,
    }
