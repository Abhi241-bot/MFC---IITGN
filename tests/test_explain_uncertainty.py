"""Phase 7 tests for held-out SHAP, permutation importance, uncertainty, and ablations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mfc.explain import (
    compute_explanations,
    compute_heldout_permutation_importance,
    compute_heldout_shap,
    compute_importance_stability,
    compute_interval_coverage,
    evaluate_uncertainty_cv,
    run_physics_ablations,
)


def _make_phase7_fixture_df(n_papers: int = 9, rows_per_paper: int = 3) -> pd.DataFrame:
    """Create an in-memory MFC fixture dataset with signal, missingness, and paper groups."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    substrates = ("acetate", "glucose", "wastewater")
    reactors = ("single_chamber", "dual_chamber")
    anodes = ("carbon_brush", "carbon_cloth")
    cathodes = ("pt_carbon_cloth", "activated_carbon")

    for p_idx in range(n_papers):
        sub = substrates[p_idx % len(substrates)]
        reactor = reactors[p_idx % len(reactors)]
        for r_idx in range(rows_per_paper):
            temp = 22.0 + 4.0 * ((p_idx + r_idx) % 4)
            cod = 500.0 + 400.0 * r_idx
            ph = 6.5 + 0.3 * (p_idx % 3)
            area = 0.002 + 0.001 * r_idx
            ocv = 0.55 + 0.05 * (p_idx % 3) + (0.04 if sub == "acetate" else 0.0)
            r_area = 0.35 + 0.12 * r_idx + (0.15 if reactor == "dual_chamber" else 0.0)
            p_w_m2 = (ocv**2) / (4.0 * r_area)
            p_mw_m2 = p_w_m2 * 1000.0 * (1.0 + 0.015 * (temp - 25.0))
            p_mw_m2 = max(1.0, p_mw_m2 + float(rng.normal(0.0, 4.0)))

            has_ocv = p_idx % 2 == 0
            has_r = p_idx % 3 != 1
            rows.append(
                {
                    "experiment_id": f"p{p_idx}_r{r_idx}",
                    "paper_id": f"paper_{p_idx}",
                    "verification_status": "approved",
                    "lab_group": f"lab_{p_idx // 3}",
                    "reactor_configuration": reactor,
                    "substrate": sub,
                    "anode_material": anodes[p_idx % len(anodes)],
                    "cathode_material": cathodes[p_idx % len(cathodes)],
                    "pmax_measurement_method": "polarization_curve",
                    "anode_area_m2": area,
                    "cathode_area_m2": area,
                    "reactor_volume_m3": 0.00025 + 0.00005 * r_idx,
                    "temperature_c": temp,
                    "ph": np.nan if (p_idx == 0 and r_idx == 0) else ph,
                    "conductivity_ms_cm": 5.0 + 1.5 * r_idx,
                    "external_resistance_ohm": 1000.0,
                    "COD_mg_L": cod,
                    "ocv_v": ocv if has_ocv else np.nan,
                    "R_area_ohm_m2": r_area if has_r else np.nan,
                    "log_R_area_ohm_m2": float(np.log(r_area)) if has_r else np.nan,
                    "log10_Pmax_mW_m2_anode": float(np.log10(p_mw_m2)),
                }
            )
    return pd.DataFrame(rows)


def _write_fast_config(tmp_path: Path) -> Path:
    """Create a fast YAML config for PyTorch tests in tmp_path."""
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    cfg["modeling"]["training"]["hidden_dim"] = 16
    cfg["modeling"]["training"]["max_epochs"] = 12
    cfg["modeling"]["training"]["patience"] = 4
    cfg["modeling"]["training"]["inner_n_splits"] = 2
    out_path = tmp_path / "fast_config.yaml"
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def test_importance_stability_hand_calculated() -> None:
    """Stability computes exact mean, std, CV, and Spearman rank correlation across folds."""
    identical_df = pd.DataFrame(
        [
            {"fold": 0, "feature": "f1", "importance": 0.8},
            {"fold": 0, "feature": "f2", "importance": 0.4},
            {"fold": 0, "feature": "f3", "importance": 0.1},
            {"fold": 1, "feature": "f1", "importance": 0.6},
            {"fold": 1, "feature": "f2", "importance": 0.3},
            {"fold": 1, "feature": "f3", "importance": 0.05},
        ]
    )
    stab = compute_importance_stability(identical_df)
    summary = stab["feature_summary"].set_index("feature")
    assert summary.loc["f1", "mean_importance"] == pytest.approx(0.7)
    assert summary.loc["f1", "std_importance"] == pytest.approx(np.std([0.8, 0.6], ddof=1))
    assert summary.loc["f1", "cv_importance"] == pytest.approx(
        np.std([0.8, 0.6], ddof=1) / 0.7
    )
    assert stab["mean_spearman_r"] == pytest.approx(1.0)

    reversed_df = pd.DataFrame(
        [
            {"fold": 0, "feature": "f1", "importance": 3.0},
            {"fold": 0, "feature": "f2", "importance": 2.0},
            {"fold": 0, "feature": "f3", "importance": 1.0},
            {"fold": 1, "feature": "f1", "importance": 1.0},
            {"fold": 1, "feature": "f2", "importance": 2.0},
            {"fold": 1, "feature": "f3", "importance": 3.0},
        ]
    )
    stab_rev = compute_importance_stability(reversed_df)
    assert stab_rev["mean_spearman_r"] == pytest.approx(-1.0)

    empty_stab = compute_importance_stability(
        pd.DataFrame(columns=["fold", "feature", "importance"])
    )
    assert empty_stab["feature_summary"].empty
    assert np.isnan(empty_stab["mean_spearman_r"])


def test_heldout_shap_xgboost_and_random_forest_no_leakage() -> None:
    """Held-out TreeExplainer SHAP runs cleanly across paper-grouped test folds."""
    df = _make_phase7_fixture_df(n_papers=9, rows_per_paper=3)

    for model_name in ("xgboost", "random_forest"):
        res = compute_heldout_shap(df, model_name=model_name, n_splits=3, seed=7)
        assert res["n_test_rows"] == len(df)
        fold_imp = res["fold_importance_df"]
        assert set(fold_imp["fold"].unique()) == {0, 1, 2}
        assert (fold_imp["importance"] >= 0.0).all()
        assert fold_imp["feature"].str.contains("__").all()

        # Verify each paper appears in exactly one held-out SHAP frame (zero leakage)
        seen_papers: list[set[str]] = []
        total_rows = 0
        for frame in res["fold_shap_frames"]:
            total_rows += len(frame)
            seen_papers.append(set(frame["paper_id"].astype(str)))
        assert total_rows == len(df)
        assert not (seen_papers[0] & seen_papers[1])
        assert not (seen_papers[0] & seen_papers[2])
        assert not (seen_papers[1] & seen_papers[2])
        assert not res["stability"]["feature_summary"].empty

    with pytest.raises(ValueError, match="Tree SHAP supports only"):
        compute_heldout_shap(df, model_name="ridge", n_splits=3)  # type: ignore[arg-type]


def test_heldout_permutation_importance_raw_and_transformed(tmp_path: Path) -> None:
    """Held-out permutation importance works for baselines and physics NNs in both spaces."""
    df = _make_phase7_fixture_df(n_papers=9, rows_per_paper=3)
    cfg_path = _write_fast_config(tmp_path)

    res_ridge_raw = compute_heldout_permutation_importance(
        df,
        model_name="ridge",
        n_splits=3,
        n_repeats=3,
        seed=1,
        feature_space="raw",
        config_path=cfg_path,
    )
    assert res_ridge_raw["n_test_rows"] == len(df)
    assert "substrate" in set(res_ridge_raw["fold_importance_df"]["feature"])
    assert np.isfinite(res_ridge_raw["fold_importance_df"]["importance"]).all()

    res_xgb_trans = compute_heldout_permutation_importance(
        df,
        model_name="xgboost",
        n_splits=3,
        n_repeats=3,
        seed=1,
        feature_space="transformed",
        config_path=cfg_path,
    )
    assert res_xgb_trans["fold_importance_df"]["feature"].str.contains("__").all()

    res_gb_raw = compute_heldout_permutation_importance(
        df,
        model_name="gray_box",
        n_splits=3,
        n_repeats=2,
        seed=1,
        feature_space="raw",
        n_ensemble=1,
        config_path=cfg_path,
    )
    assert not res_gb_raw["stability"]["feature_summary"].empty

    res_gb_trans = compute_heldout_permutation_importance(
        df,
        model_name="gray_box",
        n_splits=3,
        n_repeats=2,
        seed=1,
        feature_space="transformed",
        n_ensemble=1,
        config_path=cfg_path,
    )
    assert res_gb_trans["fold_importance_df"]["feature"].str.contains("__").all()

    with pytest.raises(ValueError, match="requires feature_space='raw'"):
        compute_heldout_permutation_importance(
            df, model_name="physics_only", n_splits=3, feature_space="transformed"
        )


def test_interval_coverage_and_uncertainty_cv(tmp_path: Path) -> None:
    """Interval coverage metric and paper-grouped uncertainty CV behave deterministically."""
    cov = compute_interval_coverage(
        y_true=np.array([1.0, 2.0, 3.0, 4.0]),
        lower=np.array([0.5, 1.5, 3.5, 3.5]),
        upper=np.array([1.5, 2.5, 4.5, 4.5]),
    )
    assert cov["n_eval"] == 4
    assert cov["coverage"] == pytest.approx(0.75)
    assert cov["mean_width"] == pytest.approx(1.0)
    assert cov["median_width"] == pytest.approx(1.0)

    df = _make_phase7_fixture_df(n_papers=9, rows_per_paper=3)
    cfg_path = _write_fast_config(tmp_path)

    ens_res_1 = evaluate_uncertainty_cv(
        df,
        method="gray_box_ensemble",
        n_splits=3,
        n_ensemble=3,
        seed=5,
        z_score=1.96,
        config_path=cfg_path,
    )
    ens_res_2 = evaluate_uncertainty_cv(
        df,
        method="gray_box_ensemble",
        n_splits=3,
        n_ensemble=3,
        seed=5,
        z_score=1.96,
        config_path=cfg_path,
    )
    assert np.allclose(ens_res_1["oof_mean"], ens_res_2["oof_mean"], atol=1e-6)
    assert np.isfinite(ens_res_1["oof_mean"]).all()
    assert (ens_res_1["oof_std"] >= 0.0).all()
    assert (ens_res_1["oof_lower"] <= ens_res_1["oof_mean"]).all()
    assert (ens_res_1["oof_upper"] >= ens_res_1["oof_mean"]).all()
    assert 0.0 <= ens_res_1["coverage"]["coverage"] <= 1.0
    assert len(ens_res_1["per_paper_summary"]) == 9

    gp_res = evaluate_uncertainty_cv(
        df,
        method="gaussian_process",
        n_splits=3,
        seed=5,
        z_score=1.96,
        config_path=cfg_path,
    )
    assert np.isfinite(gp_res["oof_mean"]).all()
    assert (gp_res["oof_std"] >= 0.0).all()
    assert 0.0 <= gp_res["coverage"]["coverage"] <= 1.0
    assert gp_res["coverage"]["mean_width"] >= 0.0


def test_physics_ablations_and_compute_explanations(tmp_path: Path) -> None:
    """Ablation suite evaluates all 4 variants and compute_explanations writes outputs."""
    df = _make_phase7_fixture_df(n_papers=9, rows_per_paper=3)
    cfg_path = _write_fast_config(tmp_path)
    out_dir = tmp_path / "phase7_out"

    ab_res = run_physics_ablations(
        df,
        n_splits=3,
        n_ensemble=2,
        seed=3,
        config_path=cfg_path,
        output_dir=out_dir / "ablations",
    )
    summary_df = ab_res["summary_df"]
    assert list(summary_df["variant"]) == [
        "plain_mlp",
        "soft_constraint",
        "gray_box",
        "gray_box_residual",
    ]
    assert (summary_df["power_non_positive_frac"] == 0.0).all()
    for physics_variant in ("soft_constraint", "gray_box", "gray_box_residual"):
        cons = ab_res["variants"][physics_variant]["physical_consistency"]
        assert "ocv_out_of_bounds_frac" in cons
        assert "ocv_mae_v" in cons
        assert "r_area_out_of_bounds_frac" in cons
        assert "log_r_area_mae" in cons
        assert np.isfinite(cons["ocv_mae_v"])
        assert np.isfinite(cons["log_r_area_mae"])
    assert (out_dir / "ablations" / "ablation_summary.csv").exists()
    assert (out_dir / "ablations" / "ablation_results.json").exists()

    full_res = compute_explanations(
        df,
        shap_models=("xgboost",),
        perm_models=("ridge", "gray_box"),
        uncertainty_methods=("gray_box_ensemble", "gaussian_process"),
        ablation_variants=("plain_mlp", "gray_box"),
        n_splits=3,
        n_ensemble=2,
        n_repeats=2,
        seed=4,
        config_path=cfg_path,
        output_dir=out_dir / "full",
    )
    assert "xgboost" in full_res["shap"]
    assert set(full_res["permutation_importance"]) == {"ridge", "gray_box"}
    assert set(full_res["uncertainty"]) == {"gray_box_ensemble", "gaussian_process"}
    assert len(full_res["ablations"]["summary_df"]) == 2
    assert len(full_res["output_files"]) >= 6
    for file_str in full_res["output_files"]:
        assert Path(file_str).exists()
