"""Unit harmonization into separate columns preserving raw measurements (Phase 3)."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mfc.schema import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_VOCAB_DIR,
    validate_dataframe,
    validate_dataset,
)

DEFAULT_DATASET_OUT = Path("data/interim/dataset_v1.parquet")
DEFAULT_DICTIONARY_OUT = Path("data/interim/data_dictionary.csv")
DEFAULT_REPORT_OUT = Path("data/interim/data_quality_report.json")

_AREA_TO_M2: dict[str, float] = {
    "m2": 1.0,
    "m^2": 1.0,
    "cm2": 1e-4,
    "cm^2": 1e-4,
    "mm2": 1e-6,
    "mm^2": 1e-6,
}

_VOLUME_TO_M3: dict[str, float] = {
    "m3": 1.0,
    "m^3": 1.0,
    "l": 1e-3,
    "ml": 1e-6,
    "cm3": 1e-6,
    "cm^3": 1e-6,
}

_RESISTANCE_TO_OHM: dict[str, float] = {
    "ohm": 1.0,
    "ohms": 1.0,
    "kohm": 1e3,
    "mohm": 1e-3,  # milli-ohm; mega-ohm is disambiguated to "megaohm" in normalize_unit
    "megaohm": 1e6,
}

_AREA_RESISTANCE_TO_OHM_M2: dict[str, float] = {
    "ohm·m2": 1.0,
    "ohm*m2": 1.0,
    "ohmm2": 1.0,
    "ohm·m^2": 1.0,
    "ohm*m^2": 1.0,
    "ohm·cm2": 1e-4,
    "ohm*cm2": 1e-4,
    "ohmcm2": 1e-4,
    "ohm·cm^2": 1e-4,
    "ohm*cm^2": 1e-4,
}

_AREA_POWER_TO_MW_M2: dict[str, float] = {
    "mw/m2": 1.0,
    "mw/m^2": 1.0,
    "w/m2": 1e3,
    "w/m^2": 1e3,
    "mw/cm2": 1e4,
    "mw/cm^2": 1e4,
    "uw/cm2": 10.0,
    "uw/cm^2": 10.0,
}

_VOL_POWER_TO_W_M3: dict[str, float] = {
    "w/m3": 1.0,
    "w/m^3": 1.0,
    "mw/m3": 1e-3,
    "mw/m^3": 1e-3,
    "w/l": 1e3,
    "mw/l": 1.0,
}

_MASS_CONC_TO_MG_L: dict[str, float] = {
    "mg/l": 1.0,
    "mgcod/l": 1.0,
    "g/l": 1000.0,
    "gcod/l": 1000.0,
}

# Units that already express oxygen demand (COD); never stoichiometrically re-converted.
_COD_CONC_TO_MG_L: dict[str, float] = {"mgcod/l": 1.0, "gcod/l": 1000.0}
# Plain substrate mass concentrations eligible for stoichiometric COD conversion.
_SUBSTRATE_MASS_CONC_TO_MG_L: dict[str, float] = {"mg/l": 1.0, "g/l": 1000.0}

COLUMN_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "experiment_id": ("id", "Unique experiment identifier"),
    "paper_id": ("id", "Unique paper identifier for paper-grouped CV"),
    "doi": ("id", "Normalized paper DOI"),
    "lab_group": ("id", "Corresponding author + institution lab grouping key"),
    "extractor": ("provenance", "Human or LLM extractor identifier"),
    "verification_status": ("provenance", "Human verification gate status"),
    "anode_area_m2": ("m2", "Harmonized geometric/projected anode area"),
    "cathode_area_m2": ("m2", "Harmonized cathode surface area"),
    "reactor_volume_m3": ("m3", "Harmonized reactor volume"),
    "Pmax_mW_m2_anode": ("mW/m2 anode", "Maximum power density normalized to anode area"),
    "Pmax_W_m2_anode": ("W/m2 anode", "Maximum power density in SI W/m2 anode area"),
    "log10_Pmax_mW_m2_anode": ("log10(mW/m2)", "Primary modeling target log10(Pmax_mW_m2_anode)"),
    "Pmax_mW_m2_cathode": ("mW/m2 cathode", "Maximum power density normalized to cathode area"),
    "Pmax_W_m3_volume": ("W/m3", "Maximum volumetric power density"),
    "pmax_anode_conversion_source": (
        "category",
        "Whether anode Pmax was direct or geometry-converted",
    ),
    "R_int_ohm": ("ohm", "Harmonized total internal resistance"),
    "R_area_ohm_m2": ("ohm*m2", "Area-specific internal resistance (R_int_ohm * anode_area_m2)"),
    "log_R_area_ohm_m2": ("ln(ohm*m2)", "Natural log of R_area_ohm_m2 for gray-box physics layer"),
    "COD_mg_L": ("mg/L", "Harmonized COD from direct COD or defensible stoichiometric substrate"),
    "cod_converted_flag": (
        "bool",
        "True if COD_mg_L was stoichiometrically converted from substrate",
    ),
    "cod_conversion_method": ("category", "Provenance of COD_mg_L harmonization"),
}


def normalize_unit(unit: Any) -> str:
    """Normalize unit string for lookup without altering raw columns."""
    if unit is None or pd.isna(unit):
        return ""
    u = str(unit).strip()
    # Disambiguate mega-ohm (MΩ) from milli-ohm (mΩ) before case-folding collapses them.
    for mega in ("MΩ", "Mohm", "MOhm", "MOHM"):
        u = u.replace(mega, "megaohm")
    u = u.lower()
    u = u.replace("²", "^2").replace("³", "^3").replace("µ", "u").replace("μ", "u")
    u = u.replace("ω", "ohm").replace("°", "")
    u = re.sub(r"\s+", "", u)
    return u


def load_substrate_cod_factors(vocab_dir: Path = DEFAULT_VOCAB_DIR) -> dict[str, float]:
    """Load defensible stoichiometric COD factors (mg COD per mg substrate) from vocab CSV."""
    path = vocab_dir / "substrates.csv"
    factors: dict[str, float] = {}
    if not path.exists():
        return factors
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            canon = (row.get("canonical_name") or "").strip()
            raw_factor = (row.get("cod_conversion_factor_mg_cod_per_mg") or "").strip()
            if canon and raw_factor:
                factors[canon] = float(raw_factor)
    return factors


def _convert_series(
    values: pd.Series,
    units: pd.Series,
    factor_map: dict[str, float],
) -> pd.Series:
    out = np.full(len(values), np.nan, dtype=float)
    for idx, (val, unit) in enumerate(zip(values, units, strict=False)):
        if pd.isna(val):
            continue
        tok = normalize_unit(unit)
        if tok in factor_map:
            out[idx] = float(val) * factor_map[tok]
    return pd.Series(out, index=values.index, dtype=float)


def _get_col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([np.nan] * len(df), index=df.index)


def harmonize_dataset(
    df: pd.DataFrame,
    *,
    vocab_dir: Path = DEFAULT_VOCAB_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    require_approved: bool = True,
) -> pd.DataFrame:
    """Harmonize verified MFC observations into separate columns preserving raw data."""
    schema_res = validate_dataframe(
        df,
        vocab_dir=vocab_dir,
        config_path=config_path,
        require_approved=require_approved,
    )
    out = schema_res.validated_df.copy()
    cod_factors = load_substrate_cod_factors(vocab_dir)

    # 1. Geometry conversions
    out["anode_area_m2"] = _convert_series(
        _get_col(out, "anode_area_raw"), _get_col(out, "anode_area_unit"), _AREA_TO_M2
    )
    out["cathode_area_m2"] = _convert_series(
        _get_col(out, "cathode_area_raw"), _get_col(out, "cathode_area_unit"), _AREA_TO_M2
    )
    out["reactor_volume_m3"] = _convert_series(
        _get_col(out, "reactor_volume_raw"), _get_col(out, "reactor_volume_unit"), _VOLUME_TO_M3
    )

    # 2. Power density conversions keeping bases strictly separated
    n = len(out)
    p_anode = np.full(n, np.nan, dtype=float)
    p_cathode = np.full(n, np.nan, dtype=float)
    p_volume = np.full(n, np.nan, dtype=float)
    p_anode_src: list[str | None] = [None] * n

    for pos, idx in enumerate(out.index):
        p_raw = out.at[idx, "pmax_raw"] if "pmax_raw" in out.columns else np.nan
        if pd.isna(p_raw):
            continue
        p_val = float(p_raw)
        p_unit = normalize_unit(out.at[idx, "pmax_unit"] if "pmax_unit" in out.columns else "")
        basis = out.at[idx, "pmax_basis"] if "pmax_basis" in out.columns else None
        a_anode = out.at[idx, "anode_area_m2"]
        a_cathode = out.at[idx, "cathode_area_m2"]
        vol_m3 = out.at[idx, "reactor_volume_m3"]

        total_power_w = np.nan

        if basis == "anode_area" and p_unit in _AREA_POWER_TO_MW_M2:
            p_anode[pos] = p_val * _AREA_POWER_TO_MW_M2[p_unit]
            p_anode_src[pos] = "direct"
            if pd.notna(a_anode) and a_anode > 0:
                total_power_w = (p_anode[pos] * 1e-3) * float(a_anode)
        elif basis == "cathode_area" and p_unit in _AREA_POWER_TO_MW_M2:
            p_cathode[pos] = p_val * _AREA_POWER_TO_MW_M2[p_unit]
            if pd.notna(a_cathode) and a_cathode > 0:
                total_power_w = (p_cathode[pos] * 1e-3) * float(a_cathode)
        elif basis == "reactor_volume" and p_unit in _VOL_POWER_TO_W_M3:
            p_volume[pos] = p_val * _VOL_POWER_TO_W_M3[p_unit]
            if pd.notna(vol_m3) and vol_m3 > 0:
                total_power_w = p_volume[pos] * float(vol_m3)

        if pd.notna(total_power_w):
            if np.isnan(p_anode[pos]) and pd.notna(a_anode) and a_anode > 0:
                p_anode[pos] = (total_power_w * 1e3) / float(a_anode)
                p_anode_src[pos] = f"converted_from_{basis}"
            if np.isnan(p_cathode[pos]) and pd.notna(a_cathode) and a_cathode > 0:
                p_cathode[pos] = (total_power_w * 1e3) / float(a_cathode)
            if np.isnan(p_volume[pos]) and pd.notna(vol_m3) and vol_m3 > 0:
                p_volume[pos] = total_power_w / float(vol_m3)

    out["Pmax_mW_m2_anode"] = p_anode
    out["Pmax_W_m2_anode"] = p_anode * 1e-3
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log10_Pmax_mW_m2_anode"] = np.where(p_anode > 0, np.log10(p_anode), np.nan)
    out["Pmax_mW_m2_cathode"] = p_cathode
    out["Pmax_W_m3_volume"] = p_volume
    out["pmax_anode_conversion_source"] = pd.Series(p_anode_src, index=out.index, dtype="object")

    # 3. Internal resistance harmonization (ohm and ohm*m2)
    r_ohm = np.full(n, np.nan, dtype=float)
    r_area = np.full(n, np.nan, dtype=float)
    for pos, idx in enumerate(out.index):
        r_raw = (
            out.at[idx, "internal_resistance_raw"]
            if "internal_resistance_raw" in out.columns
            else np.nan
        )
        if pd.isna(r_raw):
            continue
        r_val = float(r_raw)
        r_unit = normalize_unit(
            out.at[idx, "internal_resistance_unit"]
            if "internal_resistance_unit" in out.columns
            else ""
        )
        a_anode = out.at[idx, "anode_area_m2"]
        if r_unit in _RESISTANCE_TO_OHM:
            r_ohm[pos] = r_val * _RESISTANCE_TO_OHM[r_unit]
            if pd.notna(a_anode) and a_anode > 0:
                r_area[pos] = r_ohm[pos] * float(a_anode)
        elif r_unit in _AREA_RESISTANCE_TO_OHM_M2:
            r_area[pos] = r_val * _AREA_RESISTANCE_TO_OHM_M2[r_unit]
            if pd.notna(a_anode) and a_anode > 0:
                r_ohm[pos] = r_area[pos] / float(a_anode)

    out["R_int_ohm"] = r_ohm
    out["R_area_ohm_m2"] = r_area
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log_R_area_ohm_m2"] = np.where(r_area > 0, np.log(r_area), np.nan)

    # 4. Defensible COD harmonization
    cod_mg_l = np.full(n, np.nan, dtype=float)
    cod_converted = np.zeros(n, dtype=bool)
    cod_method: list[str | None] = [None] * n

    for pos, idx in enumerate(out.index):
        cod_raw = out.at[idx, "cod_raw"] if "cod_raw" in out.columns else np.nan
        cod_unit = normalize_unit(out.at[idx, "cod_unit"] if "cod_unit" in out.columns else "")
        if pd.notna(cod_raw) and cod_unit in _MASS_CONC_TO_MG_L:
            cod_mg_l[pos] = float(cod_raw) * _MASS_CONC_TO_MG_L[cod_unit]
            cod_method[pos] = "direct_cod"
            continue

        sub = out.at[idx, "substrate"] if "substrate" in out.columns else None
        sub_conc = (
            out.at[idx, "substrate_concentration"]
            if "substrate_concentration" in out.columns
            else np.nan
        )
        sub_unit = normalize_unit(
            out.at[idx, "substrate_concentration_unit"]
            if "substrate_concentration_unit" in out.columns
            else ""
        )
        if pd.notna(sub_conc) and sub_unit in _COD_CONC_TO_MG_L:
            # Substrate concentration already expressed as COD: identity unit conversion only,
            # never multiply by a stoichiometric factor a second time.
            cod_mg_l[pos] = float(sub_conc) * _COD_CONC_TO_MG_L[sub_unit]
            cod_method[pos] = "substrate_concentration_reported_as_cod"
            continue
        if (
            pd.notna(sub)
            and str(sub) in cod_factors
            and pd.notna(sub_conc)
            and sub_unit in _SUBSTRATE_MASS_CONC_TO_MG_L
        ):
            conc_mg_l = float(sub_conc) * _SUBSTRATE_MASS_CONC_TO_MG_L[sub_unit]
            cod_mg_l[pos] = conc_mg_l * cod_factors[str(sub)]
            cod_converted[pos] = True
            cod_method[pos] = f"stoichiometric_{sub}"

    out["COD_mg_L"] = cod_mg_l
    out["cod_converted_flag"] = cod_converted
    out["cod_conversion_method"] = pd.Series(cod_method, index=out.index, dtype="object")
    return out


def build_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize dataset size, lab/paper dominance, missingness, and physics coverage."""
    n_rows = len(df)
    n_papers = int(df["paper_id"].nunique()) if "paper_id" in df.columns and n_rows else 0
    lab_series = (
        df["lab_group"].dropna()
        if "lab_group" in df.columns
        else pd.Series([], dtype="object")
    )
    n_labs = int(lab_series.nunique()) if not lab_series.empty else 0

    per_field_missingness = {
        str(col): float(df[col].isna().mean()) if n_rows > 0 else 1.0
        for col in df.columns
    }

    rows_per_paper: dict[str, int] = {}
    if "paper_id" in df.columns and n_rows > 0:
        rows_per_paper = {
            str(k): int(v) for k, v in df["paper_id"].value_counts().items()
        }

    rows_per_lab: dict[str, int] = {}
    if "lab_group" in df.columns and not lab_series.empty:
        rows_per_lab = {str(k): int(v) for k, v in lab_series.value_counts().items()}

    pmax_basis_counts: dict[str, int] = {}
    if "pmax_basis" in df.columns and n_rows > 0:
        pmax_basis_counts = {
            str(k): int(v) for k, v in df["pmax_basis"].fillna("missing").value_counts().items()
        }

    has_ocv = df["ocv_v"].notna() if "ocv_v" in df.columns else pd.Series(False, index=df.index)
    has_r = (
        df["R_area_ohm_m2"].notna()
        if "R_area_ohm_m2" in df.columns
        else pd.Series(False, index=df.index)
    )
    has_target = (
        df["log10_Pmax_mW_m2_anode"].notna()
        if "log10_Pmax_mW_m2_anode" in df.columns
        else pd.Series(False, index=df.index)
    )

    return {
        "n_rows": n_rows,
        "n_papers": n_papers,
        "n_labs": n_labs,
        "rows_per_paper": rows_per_paper,
        "rows_per_lab": rows_per_lab,
        "pmax_basis_counts": pmax_basis_counts,
        "target_coverage": float(has_target.mean()) if n_rows > 0 else 0.0,
        "physics_coverage": {
            "ocv_v": float(has_ocv.mean()) if n_rows > 0 else 0.0,
            "R_area_ohm_m2": float(has_r.mean()) if n_rows > 0 else 0.0,
            "both_ocv_and_R_area": float((has_ocv & has_r).mean()) if n_rows > 0 else 0.0,
        },
        "per_field_missingness": per_field_missingness,
    }


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a column-level data dictionary for the harmonized dataset."""
    records = []
    for col in df.columns:
        unit, desc = COLUMN_DESCRIPTIONS.get(
            str(col), ("raw/mixed", "Preserved raw or schema field")
        )
        records.append(
            {
                "column_name": str(col),
                "dtype": str(df[col].dtype),
                "unit_or_type": unit,
                "missing_fraction": float(df[col].isna().mean()) if len(df) > 0 else 1.0,
                "description": desc,
            }
        )
    return pd.DataFrame(records)


def write_harmonized_outputs(
    df_harmonized: pd.DataFrame,
    report: dict[str, Any],
    *,
    parquet_path: Path = DEFAULT_DATASET_OUT,
    dictionary_path: Path = DEFAULT_DICTIONARY_OUT,
    report_path: Path = DEFAULT_REPORT_OUT,
) -> None:
    """Write harmonized Parquet dataset, data dictionary CSV, and data-quality JSON report."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_harmonized.to_parquet(parquet_path, index=False)

    dictionary_df = build_data_dictionary(df_harmonized)
    dictionary_path.parent.mkdir(parents=True, exist_ok=True)
    dictionary_df.to_csv(dictionary_path, index=False)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for dataset harmonization."""
    parser = argparse.ArgumentParser(description="Harmonize verified MFC dataset.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_OUT)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--allow-unapproved", action="store_true")
    args = parser.parse_args(argv)

    schema_res = validate_dataset(
        args.input_path, require_approved=not args.allow_unapproved
    )
    df_harm = harmonize_dataset(
        schema_res.validated_df, require_approved=not args.allow_unapproved
    )
    report = build_data_quality_report(df_harm)
    write_harmonized_outputs(
        df_harm,
        report,
        parquet_path=args.output,
        dictionary_path=args.dictionary,
        report_path=args.report,
    )
    print(
        f"Harmonized {report['n_rows']} rows across {report['n_papers']} papers "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
