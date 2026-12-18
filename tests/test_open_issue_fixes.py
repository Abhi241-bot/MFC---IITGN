"""Tests for the fixes to the audit's human-decision items H1-H6 (2026-12-18)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

import mfc.extraction.database as db_module
from mfc.extraction.database import (
    PaperRecord,
    edit_measurement_value,
    export_verified_observations,
    initialize_database,
    list_experiments,
    review_experiment,
    review_measurement,
    save_extracted_experiments,
    set_paper_lab_group,
    update_paper_screening,
    upsert_papers,
)
from mfc.schema import pivot_verified_long_to_wide
from mfc.train import grouped_early_stopping_split, load_training_config, tune_physics_hyperparams

PID = "doi:10.1/h"
DOI = "10.1/h"
EXP = f"{PID}::exp_1"
PMAX = f"{EXP}::maximum_power_density"


def _pmax_field(value: str, **extra: Any) -> dict[str, Any]:
    field = {
        "raw_value": value,
        "raw_numeric": float(value),
        "raw_unit": "mW/m2",
        "reported": True,
        "page_number": 3,
        "source_text": f"Pmax was {value} mW/m2.",
    }
    field.update(extra)
    return field


def _seed(db_path: Path, value: str = "500", **extra: Any) -> None:
    upsert_papers(db_path, [PaperRecord(title="Lab test paper", doi=DOI, year=2020)])
    save_extracted_experiments(
        db_path,
        paper_id=PID,
        doi=DOI,
        extractor="llm:test",
        experiments=[
            {
                "experiment_id": EXP,
                "pmax_basis": "anode_area",
                "measurements": {"maximum_power_density": _pmax_field(value, **extra)},
            }
        ],
    )


def _approve_all(db_path: Path) -> None:
    review_experiment(db_path, EXP, "approved", reviewer="tester")
    review_measurement(db_path, PMAX, "approved", reviewer="tester")
    update_paper_screening(db_path, PID, "included", reviewer="tester")


def _measurement(db_path: Path) -> dict[str, Any]:
    return next(
        m
        for e in list_experiments(db_path, paper_id=PID)
        for m in e["measurements"]
        if m["measurement_id"] == PMAX
    )


# H1: harmonization justification is stored and exported; old DBs are migrated.


def test_harmonization_justification_is_saved_and_exported(tmp_path: Path) -> None:
    db_path = tmp_path / "mfc.sqlite"
    _seed(
        db_path,
        harmonized_value=500.0,
        harmonized_unit="mW/m2",
        harmonization_justification="already mW/m2 anode",
    )
    _approve_all(db_path)
    df = export_verified_observations(db_path)
    assert df.loc[0, "harmonization_justification"] == "already mW/m2 anode"


def test_initialize_migrates_old_database_without_losing_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "old.sqlite"
    old_schema = db_module._SCHEMA_SQL.replace("    lab_group TEXT,\n", "").replace(
        "    harmonization_justification TEXT,\n", ""
    )
    assert "lab_group" not in old_schema and "harmonization_justification" not in old_schema
    with sqlite3.connect(db_path) as conn:
        conn.executescript(old_schema)
        conn.execute(
            "INSERT INTO papers (paper_id, doi, normalized_title, title, discovered_at, "
            "updated_at) VALUES ('p1', '10.1/x', 't', 'T', '2026', '2026')"
        )
    initialize_database(db_path)
    initialize_database(db_path)  # idempotent
    with sqlite3.connect(db_path) as conn:
        paper_cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)")}
        meas_cols = {r[1] for r in conn.execute("PRAGMA table_info(measurements)")}
        assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    assert "lab_group" in paper_cols
    assert "harmonization_justification" in meas_cols


# H2: only papers screened in as 'included' reach the verified export.


def test_export_requires_included_screening_status(tmp_path: Path) -> None:
    db_path = tmp_path / "mfc.sqlite"
    _seed(db_path)
    review_experiment(db_path, EXP, "approved", reviewer="tester")
    review_measurement(db_path, PMAX, "approved", reviewer="tester")
    for status in ("identified", "screened"):
        update_paper_screening(db_path, PID, status, reviewer="tester")
        assert export_verified_observations(db_path).empty
    update_paper_screening(db_path, PID, "included", reviewer="tester")
    assert len(export_verified_observations(db_path)) == 1


# H3: human-assigned lab_group flows into the export and the wide training table.


def test_lab_group_is_logged_exported_and_pivoted(tmp_path: Path) -> None:
    db_path = tmp_path / "mfc.sqlite"
    _seed(db_path)
    _approve_all(db_path)
    set_paper_lab_group(db_path, PID, "  Logan-PennState ", reviewer="tester")

    df_long = export_verified_observations(db_path)
    assert set(df_long["lab_group"]) == {"Logan-PennState"}
    wide = pivot_verified_long_to_wide(df_long)
    assert wide.loc[0, "lab_group"] == "Logan-PennState"

    with sqlite3.connect(db_path) as conn:
        logged = conn.execute(
            "SELECT COUNT(*) FROM verification_records "
            "WHERE target_id = ? AND new_value LIKE '%Logan-PennState%'",
            (PID,),
        ).fetchone()[0]
    assert logged == 1

    set_paper_lab_group(db_path, PID, "   ", reviewer="tester")
    assert export_verified_observations(db_path)["lab_group"].isna().all()


# H4: re-extraction never overwrites records a human has acted on.


def test_reextraction_skips_human_reviewed_records(tmp_path: Path) -> None:
    db_path = tmp_path / "mfc.sqlite"
    _seed(db_path, "500")
    edit_measurement_value(
        db_path, PMAX, reviewer="tester", raw_value="485", raw_numeric=485.0
    )
    review_experiment(db_path, EXP, "approved", reviewer="tester")

    counts = save_extracted_experiments(
        db_path,
        paper_id=PID,
        doi=DOI,
        extractor="llm:test",
        experiments=[
            {
                "experiment_id": EXP,
                "pmax_basis": "cathode_area",
                "measurements": {
                    "maximum_power_density": _pmax_field("999"),
                    "ocv": {"raw_value": "0.7", "raw_unit": "V", "reported": True},
                },
            }
        ],
    )
    assert counts["skipped_human_reviewed"] == 2
    assert counts["measurements"] == 1  # the untouched OCV is still saved

    exp = list_experiments(db_path, paper_id=PID)[0]
    assert exp["pmax_basis"] == "anode_area"
    assert exp["verification_status"] == "approved"
    assert _measurement(db_path)["raw_value"] == "485"


# H5: a raw edit clears the stale harmonized value unless a new one is supplied.


def test_raw_edit_clears_stale_harmonized_value(tmp_path: Path) -> None:
    db_path = tmp_path / "mfc.sqlite"
    _seed(
        db_path,
        harmonized_value=500.0,
        harmonized_unit="mW/m2",
        harmonization_justification="same unit",
    )
    edit_measurement_value(db_path, PMAX, reviewer="tester", raw_value="5", raw_unit="W/m2")
    m = _measurement(db_path)
    assert m["harmonized_value"] is None
    assert m["harmonized_unit"] is None

    edit_measurement_value(
        db_path,
        PMAX,
        reviewer="tester",
        raw_value="6",
        harmonized_value=6000.0,
        harmonized_unit="mW/m2",
    )
    m = _measurement(db_path)
    assert m["harmonized_value"] == 6000.0
    assert m["harmonized_unit"] == "mW/m2"


def test_non_raw_edit_keeps_harmonized_value(tmp_path: Path) -> None:
    db_path = tmp_path / "mfc.sqlite"
    _seed(db_path, harmonized_value=500.0, harmonized_unit="mW/m2")
    edit_measurement_value(db_path, PMAX, reviewer="tester", reported=True)
    assert _measurement(db_path)["harmonized_value"] == 500.0


# H6: tuning uses separate data for early stopping and candidate scoring.


def _tuning_df() -> pd.DataFrame:
    rows = []
    for p_idx in range(8):
        for r_idx in range(3):
            rows.append(
                {
                    "experiment_id": f"e{p_idx}_{r_idx}",
                    "paper_id": f"paper_{p_idx}",
                    "substrate": "acetate",
                    "anode_area_m2": 1e-3 * (p_idx + 1),
                    "log10_Pmax_mW_m2_anode": 2.0 + 0.1 * p_idx + 0.01 * r_idx,
                    "verification_status": "approved",
                }
            )
    return pd.DataFrame(rows)


def test_grouped_early_stopping_split_has_no_paper_overlap() -> None:
    cfg = load_training_config()
    df = _tuning_df()
    fit_df, es_df = grouped_early_stopping_split(df, cfg, seed=0)
    assert es_df is not None and not es_df.empty
    assert not set(fit_df["paper_id"]) & set(es_df["paper_id"])
    assert len(fit_df) + len(es_df) == len(df)

    single, none = grouped_early_stopping_split(df[df["paper_id"] == "paper_0"], cfg, seed=0)
    assert none is None and len(single) == 3


def test_tuning_never_early_stops_on_the_scoring_fold(monkeypatch: Any) -> None:
    import mfc.train as train_mod

    df = _tuning_df()
    seen: list[tuple[set[str], set[str] | None]] = []
    real_fit = train_mod.fit_single_physics_model

    def spy_fit(train_df: pd.DataFrame, val_df: pd.DataFrame | None = None, **kw: Any):
        seen.append(
            (set(train_df["paper_id"]), None if val_df is None else set(val_df["paper_id"]))
        )
        kw["overrides"] = {**(kw.get("overrides") or {}), "max_epochs": 2}
        return real_fit(train_df, val_df, **kw)

    scored: list[set[str]] = []
    real_predict = train_mod.predict_physics_bundle

    def spy_predict(bundle: Any, frame: pd.DataFrame) -> Any:
        scored.append(set(frame["paper_id"]))
        return real_predict(bundle, frame)

    monkeypatch.setattr(train_mod, "fit_single_physics_model", spy_fit)
    monkeypatch.setattr(train_mod, "predict_physics_bundle", spy_predict)
    tune_physics_hyperparams(df, seed=0)

    assert seen and len(seen) == len(scored)
    for (fit_papers, es_papers), score_papers in zip(seen, scored, strict=True):
        assert es_papers is not None
        assert not es_papers & score_papers
        assert not fit_papers & score_papers
        assert not fit_papers & es_papers
