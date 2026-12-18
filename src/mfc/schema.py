"""Pandera data schemas, controlled-vocabulary checks, and physics coverage metrics."""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
DEFAULT_VOCAB_DIR = Path("data/vocab")

_VOCAB_FILES: dict[str, str] = {
    "reactor_configurations": "reactor_configurations.csv",
    "substrates": "substrates.csv",
    "electrode_materials": "electrode_materials.csv",
    "pmax_bases": "pmax_bases.csv",
    "pmax_measurement_methods": "pmax_measurement_methods.csv",
    "verification_statuses": "verification_statuses.csv",
}

EXPERIMENT_WIDE_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "paper_id",
    "doi",
    "lab_group",
    "extractor",
    "verification_status",
    "source_location",
    "figure_digitized_flag",
    "reactor_configuration",
    "substrate",
    "substrate_concentration",
    "substrate_concentration_unit",
    "cod_raw",
    "cod_unit",
    "anode_material",
    "cathode_material",
    "anode_area_raw",
    "anode_area_unit",
    "cathode_area_raw",
    "cathode_area_unit",
    "reactor_volume_raw",
    "reactor_volume_unit",
    "temperature_c",
    "ph",
    "conductivity_ms_cm",
    "external_resistance_ohm",
    "ocv_v",
    "ocv_reported",
    "internal_resistance_raw",
    "internal_resistance_unit",
    "internal_resistance_reported",
    "pmax_raw",
    "pmax_unit",
    "pmax_basis",
    "pmax_measurement_method",
    "coulombic_efficiency_pct",
    "cod_removal_pct",
)


@dataclass(frozen=True)
class SchemaValidationResult:
    """Result of Pandera validation, plausible-range warnings, and physics coverage."""

    validated_df: pd.DataFrame
    n_rows: int
    n_papers: int
    warnings: list[str] = field(default_factory=list)
    coverage: dict[str, float] = field(default_factory=dict)


def load_vocabularies(vocab_dir: Path = DEFAULT_VOCAB_DIR) -> dict[str, set[str]]:
    """Load canonical controlled vocabularies from `data/vocab/*.csv`."""
    vocab: dict[str, set[str]] = {}
    for key, filename in _VOCAB_FILES.items():
        path = vocab_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing controlled vocabulary file: {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            vocab[key] = {
                row["canonical_name"].strip()
                for row in reader
                if (row.get("canonical_name") or "").strip()
            }
    return vocab


def load_alias_maps(vocab_dir: Path = DEFAULT_VOCAB_DIR) -> dict[str, dict[str, str]]:
    """Load alias -> canonical_name mappings for controlled vocabularies that define aliases."""
    aliases: dict[str, dict[str, str]] = {}
    for key in (
        "reactor_configurations",
        "substrates",
        "electrode_materials",
        "pmax_measurement_methods",
    ):
        path = vocab_dir / _VOCAB_FILES[key]
        mapping: dict[str, str] = {}
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    canon = (row.get("canonical_name") or "").strip()
                    if not canon:
                        continue
                    mapping[canon.lower()] = canon
                    for alias in (row.get("aliases") or "").split(";"):
                        cleaned = alias.strip().lower()
                        if cleaned:
                            mapping[cleaned] = canon
        aliases[key] = mapping
    return aliases


def _load_validation_bounds(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return dict(cfg["validation"])


def _isin_or_null(allowed: set[str]) -> pa.Check:
    return pa.Check.isin(sorted(allowed))


def build_experiment_schema(
    vocab: dict[str, set[str]],
    bounds: dict[str, Any],
    *,
    require_approved: bool = False,
) -> pa.DataFrameSchema:
    """Build the Pandera DataFrameSchema for experiment-level MFC records."""
    ce_lo, ce_hi = bounds["coulombic_efficiency_bounds"]
    rem_lo, rem_hi = bounds["cod_removal_bounds"]
    ph_lo, ph_hi = bounds["ph_bounds"]
    temp_lo, temp_hi = bounds["temperature_c_bounds"]

    allowed_statuses = {"approved"} if require_approved else vocab["verification_statuses"]

    return pa.DataFrameSchema(
        columns={
            "experiment_id": pa.Column(
                str, nullable=False, unique=True, coerce=True
            ),
            "paper_id": pa.Column(str, nullable=False, coerce=True),
            "doi": pa.Column(str, nullable=True, required=False, coerce=True),
            "lab_group": pa.Column(str, nullable=True, required=False, coerce=True),
            "extractor": pa.Column(str, nullable=False, coerce=True),
            "verification_status": pa.Column(
                str,
                checks=pa.Check.isin(sorted(allowed_statuses)),
                nullable=False,
                coerce=True,
            ),
            "source_location": pa.Column(str, nullable=True, required=False, coerce=True),
            "figure_digitized_flag": pa.Column(
                bool, nullable=True, required=False, coerce=True
            ),
            "reactor_configuration": pa.Column(
                str,
                checks=_isin_or_null(vocab["reactor_configurations"]),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "substrate": pa.Column(
                str,
                checks=_isin_or_null(vocab["substrates"]),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "substrate_concentration": pa.Column(
                float, checks=pa.Check.ge(0.0), nullable=True, required=False, coerce=True
            ),
            "substrate_concentration_unit": pa.Column(
                str, nullable=True, required=False, coerce=True
            ),
            "cod_raw": pa.Column(
                float, checks=pa.Check.ge(0.0), nullable=True, required=False, coerce=True
            ),
            "cod_unit": pa.Column(str, nullable=True, required=False, coerce=True),
            "anode_material": pa.Column(
                str,
                checks=_isin_or_null(vocab["electrode_materials"]),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "cathode_material": pa.Column(
                str,
                checks=_isin_or_null(vocab["electrode_materials"]),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "anode_area_raw": pa.Column(
                float, checks=pa.Check.gt(0.0), nullable=True, required=False, coerce=True
            ),
            "anode_area_unit": pa.Column(str, nullable=True, required=False, coerce=True),
            "cathode_area_raw": pa.Column(
                float, checks=pa.Check.gt(0.0), nullable=True, required=False, coerce=True
            ),
            "cathode_area_unit": pa.Column(str, nullable=True, required=False, coerce=True),
            "reactor_volume_raw": pa.Column(
                float, checks=pa.Check.gt(0.0), nullable=True, required=False, coerce=True
            ),
            "reactor_volume_unit": pa.Column(str, nullable=True, required=False, coerce=True),
            "temperature_c": pa.Column(
                float,
                checks=pa.Check.in_range(float(temp_lo), float(temp_hi)),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "ph": pa.Column(
                float,
                checks=pa.Check.in_range(float(ph_lo), float(ph_hi)),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "conductivity_ms_cm": pa.Column(
                float, checks=pa.Check.ge(0.0), nullable=True, required=False, coerce=True
            ),
            "external_resistance_ohm": pa.Column(
                float, checks=pa.Check.ge(0.0), nullable=True, required=False, coerce=True
            ),
            "ocv_v": pa.Column(
                float, checks=pa.Check.gt(0.0), nullable=True, required=False, coerce=True
            ),
            "ocv_reported": pa.Column(bool, nullable=True, required=False, coerce=True),
            "internal_resistance_raw": pa.Column(
                float, checks=pa.Check.gt(0.0), nullable=True, required=False, coerce=True
            ),
            "internal_resistance_unit": pa.Column(
                str, nullable=True, required=False, coerce=True
            ),
            "internal_resistance_reported": pa.Column(
                bool, nullable=True, required=False, coerce=True
            ),
            "pmax_raw": pa.Column(
                float, checks=pa.Check.gt(0.0), nullable=True, required=False, coerce=True
            ),
            "pmax_unit": pa.Column(str, nullable=True, required=False, coerce=True),
            "pmax_basis": pa.Column(
                str,
                checks=_isin_or_null(vocab["pmax_bases"]),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "pmax_measurement_method": pa.Column(
                str,
                checks=_isin_or_null(vocab["pmax_measurement_methods"]),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "coulombic_efficiency_pct": pa.Column(
                float,
                checks=pa.Check.in_range(float(ce_lo), float(ce_hi)),
                nullable=True,
                required=False,
                coerce=True,
            ),
            "cod_removal_pct": pa.Column(
                float,
                checks=pa.Check.in_range(float(rem_lo), float(rem_hi)),
                nullable=True,
                required=False,
                coerce=True,
            ),
        },
        strict=False,
    )


def collect_plausible_warnings(
    df: pd.DataFrame,
    bounds: dict[str, Any],
) -> list[str]:
    """Check plausible Pmax and OCV ranges as non-fatal warnings rather than hard errors."""
    found_warnings: list[str] = []
    if df.empty:
        return found_warnings

    pmax_area_lo, pmax_area_hi = bounds["pmax_mw_m2_bounds"]
    pmax_vol_lo, pmax_vol_hi = bounds["pmax_w_m3_bounds"]
    ocv_lo, ocv_hi = bounds["ocv_plausible_bounds_v"]

    if "pmax_raw" in df.columns:
        for idx, row in df.iterrows():
            val = row.get("pmax_raw")
            if pd.isna(val):
                continue
            raw_unit = str(row.get("pmax_unit") or "").strip().lower()
            unit = raw_unit.replace("²", "2").replace("³", "3")
            basis = row.get("pmax_basis")
            if unit in {"mw/m2", "mw/m^2"} or (
                basis in {"anode_area", "cathode_area"} and not unit
            ):
                if float(val) < pmax_area_lo or float(val) > pmax_area_hi:
                    found_warnings.append(
                        f"Row {idx} ({row.get('experiment_id')}): pmax_raw={val} mW/m2 "
                        f"outside plausible [{pmax_area_lo}, {pmax_area_hi}]."
                    )
            elif unit in {"w/m3", "w/m^3"} or (basis == "reactor_volume" and not unit):
                if float(val) < pmax_vol_lo or float(val) > pmax_vol_hi:
                    found_warnings.append(
                        f"Row {idx} ({row.get('experiment_id')}): pmax_raw={val} W/m3 "
                        f"outside plausible [{pmax_vol_lo}, {pmax_vol_hi}]."
                    )

    if "ocv_v" in df.columns:
        for idx, row in df.iterrows():
            val = row.get("ocv_v")
            if pd.isna(val):
                continue
            if float(val) < ocv_lo or float(val) > ocv_hi:
                found_warnings.append(
                    f"Row {idx} ({row.get('experiment_id')}): ocv_v={val} V "
                    f"outside plausible [{ocv_lo}, {ocv_hi}]."
                )

    for msg in found_warnings:
        warnings.warn(msg, UserWarning, stacklevel=2)
    return found_warnings


def compute_physics_coverage(df: pd.DataFrame) -> dict[str, float]:
    """Compute fraction of rows reporting OCV, internal resistance, both, and Pmax."""
    n = len(df)
    if n == 0:
        return {
            "ocv_fraction": 0.0,
            "r_int_fraction": 0.0,
            "both_physics_fraction": 0.0,
            "pmax_fraction": 0.0,
        }
    has_ocv = df["ocv_v"].notna() if "ocv_v" in df.columns else pd.Series(False, index=df.index)
    has_rint = (
        df["internal_resistance_raw"].notna()
        if "internal_resistance_raw" in df.columns
        else pd.Series(False, index=df.index)
    )
    has_pmax = (
        df["pmax_raw"].notna() if "pmax_raw" in df.columns else pd.Series(False, index=df.index)
    )
    return {
        "ocv_fraction": float(has_ocv.mean()),
        "r_int_fraction": float(has_rint.mean()),
        "both_physics_fraction": float((has_ocv & has_rint).mean()),
        "pmax_fraction": float(has_pmax.mean()),
    }


def assert_training_rows_approved(df: pd.DataFrame) -> None:
    """Raise unless every row carries `verification_status == 'approved'`.

    Only human-verified records may enter model training, so training/validation entry
    points call this guard before building folds. A missing column is treated as unverified.
    """
    if "verification_status" not in df.columns:
        raise ValueError(
            "Training data lacks 'verification_status'; only human-approved records "
            "may enter model training."
        )
    status = df["verification_status"].astype("string").str.strip()
    bad = ~status.eq("approved").fillna(False)
    if bool(bad.any()):
        counts = df.loc[bad.to_numpy(), "verification_status"].astype(str).value_counts()
        raise ValueError(
            f"{int(bad.sum())} training row(s) are not human-approved "
            f"(statuses: {counts.to_dict()}); only approved records may enter training."
        )


# Canonical-unit acceptance and deterministic unit factors for wide columns with fixed units.
# Raw values in any other (or blank, where ambiguous) unit are left null and warned about,
# never silently placed into a column whose unit they do not match.
_FIXED_UNIT_FACTORS: dict[str, dict[str, float]] = {
    "temperature": {"": 1.0, "c": 1.0, "degc": 1.0},
    "conductivity": {"ms/cm": 1.0, "us/cm": 1e-3, "s/m": 10.0, "ms/m": 1e-2},
    "external_resistance": {"ohm": 1.0, "ohms": 1.0, "kohm": 1e3, "megaohm": 1e6},
    "ocv": {"": 1.0, "v": 1.0, "mv": 1e-3},
}
_FIXED_UNIT_OFFSETS: dict[str, dict[str, float]] = {"temperature": {"k": -273.15}}


def _normalize_unit_token(unit: Any) -> str:
    """Normalize a unit string for lookup (mega-prefix ohm is disambiguated before lowering)."""
    if unit is None or (not isinstance(unit, str) and pd.isna(unit)):
        return ""
    u = str(unit).strip()
    for mega in ("MΩ", "Mohm", "MOhm", "MOHM"):
        u = u.replace(mega, "megaohm")
    u = u.lower()
    u = u.replace("²", "^2").replace("³", "^3").replace("µ", "u").replace("μ", "u")
    u = u.replace("ω", "ohm").replace("°", "")
    return "".join(u.split())


def _convert_fixed_unit(param: str, value: float, unit: Any) -> float | None:
    tok = _normalize_unit_token(unit)
    factors = _FIXED_UNIT_FACTORS.get(param, {})
    if tok in factors:
        return value * factors[tok]
    offsets = _FIXED_UNIT_OFFSETS.get(param, {})
    if tok in offsets:
        return value + offsets[tok]
    return None


def _extract_param_num(
    by_param: dict[str, pd.Series],
    param: str,
    *,
    use_harmonized: bool,
    exp_id: str | None = None,
) -> float | None:
    r = by_param.get(param)
    if r is None or not bool(r.get("reported", True)):
        return None
    fixed_unit = param in _FIXED_UNIT_FACTORS
    if use_harmonized:
        h_val = r.get("harmonized_value")
        if h_val is not None and not pd.isna(h_val):
            if not fixed_unit:
                return float(h_val)
            h_conv = _convert_fixed_unit(param, float(h_val), r.get("harmonized_unit"))
            if h_conv is not None and _normalize_unit_token(r.get("harmonized_unit")):
                return h_conv
    val = r.get("raw_numeric")
    if val is None or pd.isna(val):
        return None
    if not fixed_unit:
        return float(val)
    converted = _convert_fixed_unit(param, float(val), r.get("raw_unit"))
    if converted is None:
        warnings.warn(
            f"Experiment {exp_id}: {param} raw_unit {r.get('raw_unit')!r} is not a recognised "
            "unit for its fixed-unit column; value left null for human review.",
            UserWarning,
            stacklevel=3,
        )
    return converted


def _extract_param_unit(by_param: dict[str, pd.Series], param: str) -> str | None:
    r = by_param.get(param)
    if r is None or not bool(r.get("reported", True)):
        return None
    u = r.get("raw_unit")
    return None if pd.isna(u) else str(u)


def _is_param_reported(by_param: dict[str, pd.Series], param: str) -> bool:
    r = by_param.get(param)
    return bool(r is not None and bool(r.get("reported", False)))


def _clean_lab_group(value: Any) -> str | None:
    """Return the human-assigned lab_group as a stripped string, or None when unassigned."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def pivot_verified_long_to_wide(
    df_long: pd.DataFrame,
    *,
    vocab_dir: Path = DEFAULT_VOCAB_DIR,
) -> pd.DataFrame:
    """Convert verified long-format `verified_observations` rows into wide experiment rows."""
    if df_long.empty:
        return pd.DataFrame(columns=list(EXPERIMENT_WIDE_COLUMNS))

    aliases = load_alias_maps(vocab_dir)

    def _canon(value: Any, vocab_key: str) -> str | None:
        if value is None or pd.isna(value):
            return None
        raw = str(value).strip()
        if not raw:
            return None
        return aliases.get(vocab_key, {}).get(raw.lower(), raw)

    rows_out: list[dict[str, Any]] = []
    for exp_id, grp in df_long.groupby("experiment_id", sort=False):
        first = grp.iloc[0]
        by_param = {
            str(r["parameter_name"]): r
            for _, r in grp.iterrows()
            if pd.notna(r.get("parameter_name"))
        }

        ocv_v = _extract_param_num(
            by_param, "ocv", use_harmonized=False, exp_id=str(exp_id)
        )

        extractors = [
            str(v) for v in grp["extractor"].dropna().unique().tolist() if str(v).strip()
        ]
        locs = [
            str(v)
            for v in grp["source_location"].dropna().unique().tolist()
            if str(v).strip()
        ]

        rows_out.append(
            {
                "experiment_id": str(exp_id),
                "paper_id": str(first["paper_id"]),
                "doi": None if pd.isna(first.get("doi")) else str(first["doi"]),
                "lab_group": _clean_lab_group(first.get("lab_group")),
                "extractor": extractors[0] if extractors else "verified_export",
                "verification_status": str(
                    first.get("experiment_verification_status") or "pending"
                ),
                "source_location": "; ".join(locs) if locs else None,
                "figure_digitized_flag": bool(grp["figure_digitized_flag"].fillna(False).any()),
                "reactor_configuration": _canon(
                    first.get("reactor_configuration"), "reactor_configurations"
                ),
                "substrate": _canon(first.get("substrate"), "substrates"),
                "substrate_concentration": _extract_param_num(
                    by_param, "substrate_concentration", use_harmonized=False
                ),
                "substrate_concentration_unit": _extract_param_unit(
                    by_param, "substrate_concentration"
                ),
                "cod_raw": _extract_param_num(by_param, "cod", use_harmonized=False),
                "cod_unit": _extract_param_unit(by_param, "cod"),
                "anode_material": _canon(first.get("anode_material"), "electrode_materials"),
                "cathode_material": _canon(first.get("cathode_material"), "electrode_materials"),
                "anode_area_raw": _extract_param_num(
                    by_param, "anode_area", use_harmonized=False
                ),
                "anode_area_unit": _extract_param_unit(by_param, "anode_area"),
                "cathode_area_raw": _extract_param_num(
                    by_param, "cathode_area", use_harmonized=False
                ),
                "cathode_area_unit": _extract_param_unit(by_param, "cathode_area"),
                "reactor_volume_raw": _extract_param_num(
                    by_param, "reactor_volume", use_harmonized=False
                ),
                "reactor_volume_unit": _extract_param_unit(by_param, "reactor_volume"),
                "temperature_c": _extract_param_num(
                    by_param, "temperature", use_harmonized=True, exp_id=str(exp_id)
                ),
                "ph": _extract_param_num(by_param, "ph", use_harmonized=False),
                "conductivity_ms_cm": _extract_param_num(
                    by_param, "conductivity", use_harmonized=True, exp_id=str(exp_id)
                ),
                "external_resistance_ohm": _extract_param_num(
                    by_param, "external_resistance", use_harmonized=True, exp_id=str(exp_id)
                ),
                "ocv_v": ocv_v,
                "ocv_reported": _is_param_reported(by_param, "ocv"),
                "internal_resistance_raw": _extract_param_num(
                    by_param, "internal_resistance", use_harmonized=False
                ),
                "internal_resistance_unit": _extract_param_unit(by_param, "internal_resistance"),
                "internal_resistance_reported": _is_param_reported(
                    by_param, "internal_resistance"
                ),
                "pmax_raw": _extract_param_num(
                    by_param, "maximum_power_density", use_harmonized=False
                ),
                "pmax_unit": _extract_param_unit(by_param, "maximum_power_density"),
                "pmax_basis": (
                    None if pd.isna(first.get("pmax_basis")) else str(first["pmax_basis"])
                ),
                "pmax_measurement_method": _canon(
                    first.get("pmax_measurement_method"), "pmax_measurement_methods"
                ),
                "coulombic_efficiency_pct": _extract_param_num(
                    by_param, "coulombic_efficiency", use_harmonized=False
                ),
                "cod_removal_pct": _extract_param_num(
                    by_param, "cod_removal", use_harmonized=False
                ),
            }
        )

    return pd.DataFrame(rows_out, columns=list(EXPERIMENT_WIDE_COLUMNS))


def validate_dataframe(
    df: pd.DataFrame,
    *,
    vocab_dir: Path = DEFAULT_VOCAB_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    require_approved: bool = False,
) -> SchemaValidationResult:
    """Validate an MFC dataframe against Pandera schema and controlled vocabularies."""
    vocab = load_vocabularies(vocab_dir)
    bounds = _load_validation_bounds(config_path)

    working_df = (
        pivot_verified_long_to_wide(df, vocab_dir=vocab_dir)
        if "parameter_name" in df.columns
        else df.copy()
    )

    schema = build_experiment_schema(vocab, bounds, require_approved=require_approved)
    validated_df = schema.validate(working_df, lazy=True)
    warn_list = collect_plausible_warnings(validated_df, bounds)
    coverage = compute_physics_coverage(validated_df)
    n_papers = (
        int(validated_df["paper_id"].nunique()) if "paper_id" in validated_df.columns else 0
    )

    return SchemaValidationResult(
        validated_df=validated_df,
        n_rows=len(validated_df),
        n_papers=n_papers,
        warnings=warn_list,
        coverage=coverage,
    )


def validate_dataset(
    path: Path,
    *,
    vocab_dir: Path = DEFAULT_VOCAB_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    require_approved: bool = False,
) -> SchemaValidationResult:
    """Load a CSV or Parquet MFC dataset and validate it against the project schema."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported dataset format {suffix!r}; expected .parquet or .csv")

    return validate_dataframe(
        df,
        vocab_dir=vocab_dir,
        config_path=config_path,
        require_approved=require_approved,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: `python -m mfc.schema <dataset_path>`."""
    parser = argparse.ArgumentParser(description="Validate an MFC dataset against Pandera schema.")
    parser.add_argument("dataset", type=Path, help="Path to .parquet or .csv dataset file.")
    parser.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--require-approved", action="store_true")
    args = parser.parse_args(argv)

    try:
        res = validate_dataset(
            args.dataset,
            vocab_dir=args.vocab_dir,
            config_path=args.config,
            require_approved=args.require_approved,
        )
    except pa.errors.SchemaErrors as exc:
        print(f"Schema validation failed:\n{exc}", file=sys.stderr)
        return 1

    print(
        f"Schema valid: {res.n_rows} rows across {res.n_papers} papers. "
        f"Coverage: {res.coverage}"
    )
    if res.warnings:
        print(f"Plausible-range warnings ({len(res.warnings)}):")
        for w in res.warnings:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
