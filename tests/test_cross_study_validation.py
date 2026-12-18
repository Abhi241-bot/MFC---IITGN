"""Phase 6 tests for cross-study validation runner, outputs, CIs, plots, and anti-leakage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mfc.baselines import REQUIRED_BASELINES
from mfc.run_all import ALL_MODELS, PHYSICS_MODELS, main, run_cross_study_validation


def _make_cross_study_fixture_df(n_papers: int = 9, rows_per_paper: int = 3) -> pd.DataFrame:
    """Create an in-memory multi-lab, multi-paper MFC dataframe for validation tests."""
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    substrates = ["acetate", "glucose", "lactate"]
    configs = ["single_chamber", "dual_chamber"]

    for p_idx in range(n_papers):
        lab = f"lab_{p_idx // 3}"
        paper = f"paper_{p_idx}"
        for r_idx in range(rows_per_paper):
            area_m2 = 0.002 + 0.0005 * r_idx
            ocv = 0.58 + 0.05 * (p_idx % 3) + 0.01 * r_idx
            r_area = 0.35 + 0.08 * r_idx
            has_ocv = (p_idx % 2 == 0) or (r_idx == 0)
            has_r = (p_idx % 3 != 1) or (r_idx == 0)
            p_mw_m2 = ((ocv**2) / (4.0 * r_area)) * 1000.0 + 35.0 * (p_idx % 3)
            p_mw_m2 += float(rng.normal(0.0, 3.0))
            rows.append(
                {
                    "experiment_id": f"{paper}_r{r_idx}",
                    "paper_id": paper,
                    "verification_status": "approved",
                    "lab_group": lab,
                    "reactor_configuration": configs[p_idx % len(configs)],
                    "substrate": substrates[p_idx % len(substrates)],
                    "anode_material": "carbon_brush",
                    "cathode_material": "pt_carbon_cloth",
                    "pmax_measurement_method": "polarization_curve",
                    "anode_area_m2": area_m2,
                    "cathode_area_m2": area_m2,
                    "reactor_volume_m3": 0.00025,
                    "temperature_c": 25.0 + 5.0 * (p_idx % 3),
                    "ph": 7.0,
                    "conductivity_ms_cm": 5.0,
                    "external_resistance_ohm": 1000.0,
                    "COD_mg_L": 1000.0 if r_idx != 1 else np.nan,
                    "ocv_v": ocv if has_ocv else np.nan,
                    "R_area_ohm_m2": r_area if has_r else np.nan,
                    "log_R_area_ohm_m2": float(np.log(r_area)) if has_r else np.nan,
                    "log10_Pmax_mW_m2_anode": float(np.log10(max(p_mw_m2, 1.0))),
                }
            )
    return pd.DataFrame(rows)


def _assert_saved_splits_have_zero_leakage(
    splits_dir: Path,
    split_modes: list[str],
    seeds: list[int],
) -> None:
    """Load persisted split CSVs and assert zero paper_id/lab_group overlap per fold."""
    for mode in split_modes:
        for seed in seeds:
            split_file = splits_dir / f"{mode}_seed_{seed}.csv"
            assert split_file.exists(), f"Missing split file: {split_file}"
            sdf = pd.read_csv(split_file)
            assert not sdf.empty
            if mode == "random":
                continue

            for fold_idx, fdf in sdf.groupby("fold"):
                tr = fdf[fdf["role"] == "train"]
                te = fdf[fdf["role"] == "test"]
                assert len(tr) > 0 and len(te) > 0
                assert set(tr["row_index"]).isdisjoint(set(te["row_index"]))
                paper_overlap = set(tr["paper_id"]) & set(te["paper_id"])
                assert not paper_overlap, f"Paper leak in {mode} seed={seed} fold={fold_idx}"
                if mode == "lab_grouped":
                    lab_overlap = set(tr["lab_group"]) & set(te["lab_group"])
                    assert not lab_overlap, f"Lab leak in {mode} seed={seed} fold={fold_idx}"


def test_run_cross_study_validation_full_outputs(tmp_path: Path) -> None:
    """Verify full cross-study runner outputs, splits, gaps, CIs, plots, and zero leakage."""
    df = _make_cross_study_fixture_df(n_papers=9, rows_per_paper=3)
    out_dir = tmp_path / "results"

    summary = run_cross_study_validation(
        df,
        output_dir=out_dir,
        n_seeds=2,
        n_splits=3,
        n_ensemble=2,
        max_epochs=10,
    )

    assert summary["split_modes_run"] == ["paper_grouped", "lab_grouped", "random"]
    assert summary["lab_grouped_skipped_reason"] is None
    assert len(summary["seeds"]) == 2
    assert isinstance(summary["git_commit"], str) and len(summary["git_commit"]) > 0

    expected_models = set(REQUIRED_BASELINES) | set(PHYSICS_MODELS)
    assert expected_models == set(ALL_MODELS)
    assert set(summary["models"].keys()) == expected_models
    assert set(summary["generalization_gaps"].keys()) == expected_models

    # Verify config snapshot
    cfg_path = out_dir / "config_used.yaml"
    assert cfg_path.exists()
    cfg_used = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg_used["modeling"]["n_splits"] == 3
    assert cfg_used["modeling"]["n_ensemble_seeds"] == 2
    assert cfg_used["modeling"]["training"]["max_epochs"] == 10

    # Verify summary_metrics.json
    summary_json_path = out_dir / "summary_metrics.json"
    assert summary_json_path.exists()
    loaded_summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    assert loaded_summary["n_rows"] == len(df)
    assert loaded_summary["n_papers"] == 9
    assert loaded_summary["n_labs"] == 3

    for model_name in expected_models:
        model_gaps = loaded_summary["generalization_gaps"][model_name]
        assert "paper_grouped_vs_random" in model_gaps
        assert "lab_grouped_vs_random" in model_gaps
        for comp_key in ("paper_grouped_vs_random", "lab_grouped_vs_random"):
            for stat_key in ("rmse_log10", "mae_log10"):
                g = model_gaps[comp_key][stat_key]
                assert np.isfinite(g["delta_e"])
                assert np.isfinite(g["ci_low"])
                assert np.isfinite(g["ci_high"])
                assert g["ci_low"] <= g["delta_e"] <= g["ci_high"]

    # Verify results_table.csv
    results_csv = out_dir / "results_table.csv"
    assert results_csv.exists()
    res_df = pd.read_csv(results_csv)
    expected_cols = [
        "model",
        "split_mode",
        "rmse_log10_mean",
        "rmse_log10_std",
        "mae_log10_mean",
        "r2_log10_mean",
        "rmse_orig_mean",
        "delta_e_rmse",
        "delta_e_ci_low",
        "delta_e_ci_high",
    ]
    assert list(res_df.columns) == expected_cols
    assert len(res_df) == len(expected_models) * 3
    assert np.isfinite(res_df["rmse_log10_mean"]).all()

    grouped_rows = res_df[res_df["split_mode"] != "random"]
    assert np.isfinite(grouped_rows["delta_e_rmse"]).all()
    assert np.isfinite(grouped_rows["delta_e_ci_low"]).all()
    assert np.isfinite(grouped_rows["delta_e_ci_high"]).all()
    random_rows = res_df[res_df["split_mode"] == "random"]
    assert random_rows["delta_e_rmse"].isna().all()

    # Verify per_paper_errors.csv
    pp_csv = out_dir / "per_paper_errors.csv"
    assert pp_csv.exists()
    pp_df = pd.read_csv(pp_csv)
    assert list(pp_df.columns) == [
        "model",
        "split_mode",
        "paper_id",
        "n_rows",
        "rmse_log10",
        "mae_log10",
        "bias_log10",
    ]
    gray_pp = pp_df[(pp_df["model"] == "gray_box") & (pp_df["split_mode"] == "paper_grouped")]
    assert len(gray_pp) == 9

    # Verify PNG plots
    for plot_name in ("rmse_comparison.png", "generalization_gap.png"):
        plot_path = out_dir / plot_name
        assert plot_path.exists()
        raw_bytes = plot_path.read_bytes()
        assert len(raw_bytes) > 100
        assert raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # Verify saved split files and zero leakage
    _assert_saved_splits_have_zero_leakage(
        out_dir / "splits",
        summary["split_modes_run"],
        summary["seeds"],
    )


def test_lab_grouped_skipped_cleanly_when_missing_or_insufficient_labs(tmp_path: Path) -> None:
    """Lab-grouped CV is cleanly skipped with a clear reason if labs are missing or too few."""
    df_missing_lab = _make_cross_study_fixture_df(n_papers=6, rows_per_paper=3)
    df_missing_lab.loc[0, "lab_group"] = np.nan

    res_missing = run_cross_study_validation(
        df_missing_lab,
        output_dir=tmp_path / "missing_lab",
        n_seeds=2,
        n_splits=3,
        n_ensemble=2,
        models=("ridge", "gray_box"),
        max_epochs=10,
    )
    assert res_missing["split_modes_run"] == ["paper_grouped", "random"]
    assert res_missing["lab_grouped_skipped_reason"] is not None
    assert "missing" in res_missing["lab_grouped_skipped_reason"].lower()
    assert (tmp_path / "missing_lab" / "results_table.csv").exists()
    assert (tmp_path / "missing_lab" / "generalization_gap.png").exists()

    df_few_labs = _make_cross_study_fixture_df(n_papers=6, rows_per_paper=3)
    df_few_labs["lab_group"] = [f"lab_{i % 2}" for i in range(len(df_few_labs))]
    res_few = run_cross_study_validation(
        df_few_labs,
        output_dir=tmp_path / "few_labs",
        n_seeds=2,
        n_splits=3,
        n_ensemble=2,
        models=("global_median",),
        max_epochs=10,
    )
    assert res_few["split_modes_run"] == ["paper_grouped", "random"]
    assert res_few["lab_grouped_skipped_reason"] is not None
    assert "distinct" in res_few["lab_grouped_skipped_reason"].lower()


def test_missing_dataset_raises_and_cli_entrypoint_works(tmp_path: Path) -> None:
    """Missing dataset path raises FileNotFoundError and CLI `main()` runs cleanly."""
    missing_path = tmp_path / "does_not_exist.parquet"
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        run_cross_study_validation(dataset_path=missing_path, output_dir=tmp_path / "unused")

    df = _make_cross_study_fixture_df(n_papers=6, rows_per_paper=3)
    parquet_path = tmp_path / "toy_dataset.parquet"
    df.to_parquet(parquet_path, index=False)
    cli_out = tmp_path / "cli_results"

    main(
        [
            str(parquet_path),
            "--output-dir",
            str(cli_out),
            "--n-seeds",
            "2",
            "--n-splits",
            "3",
            "--n-ensemble",
            "2",
            "--max-epochs",
            "10",
            "--models",
            "ridge",
            "gray_box",
        ]
    )

    assert (cli_out / "results_table.csv").exists()
    assert (cli_out / "summary_metrics.json").exists()
    cli_res = pd.read_csv(cli_out / "results_table.csv")
    assert set(cli_res["model"]) == {"ridge", "gray_box"}
