"""Phase 4 tests for grouped CV anti-leakage, baselines, and evaluation metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfc.baselines import (
    REQUIRED_BASELINES,
    PerSubstrateMedianRegressor,
    PhysicsOnlyMFCBaseline,
    evaluate_baselines_cv,
)
from mfc.metrics import (
    bootstrap_gap_ci,
    bootstrap_paper_ci,
    compute_regression_metrics,
    generalization_gap,
    per_paper_error_summary,
    physical_consistency_metrics,
)
from mfc.splits import (
    assert_no_leak,
    grouped_splits,
    lab_grouped_splits,
    paper_grouped_splits,
    random_comparison_splits,
    save_split_assignments,
)


def _make_toy_cv_dataframe() -> pd.DataFrame:
    """In-memory fixture dataframe for testing CV splits and baseline pipelines."""
    rng = np.random.default_rng(42)
    rows = []
    substrates = ["acetate", "glucose", "lactate", "domestic_wastewater"]
    configs = ["single_chamber", "dual_chamber"]
    for p_idx in range(10):
        lab = f"lab_{p_idx // 2}"
        paper = f"paper_{p_idx}"
        for r_idx in range(3):
            area_m2 = 0.002 + 0.001 * (r_idx + 1)
            temp = 25.0 + (p_idx % 3) * 5.0
            ocv = 0.65 + 0.02 * (r_idx - 1) if p_idx % 2 == 0 else np.nan
            r_area = 0.5 + 0.1 * r_idx if p_idx % 2 == 0 else np.nan
            p_mw_m2 = 300.0 + 40.0 * p_idx + 25.0 * r_idx + float(rng.normal(0.0, 5.0))
            rows.append(
                {
                    "experiment_id": f"{paper}_r{r_idx}",
                    "paper_id": paper,
                    "verification_status": "approved",
                    "lab_group": lab,
                    "reactor_configuration": configs[p_idx % 2],
                    "substrate": substrates[p_idx % len(substrates)],
                    "anode_material": "carbon_brush",
                    "cathode_material": "pt_carbon_cloth",
                    "pmax_measurement_method": "polarization_curve",
                    "anode_area_m2": area_m2,
                    "cathode_area_m2": area_m2,
                    "reactor_volume_m3": 0.00025,
                    "temperature_c": temp,
                    "ph": 7.0,
                    "conductivity_ms_cm": 5.0,
                    "external_resistance_ohm": 1000.0,
                    "COD_mg_L": 1000.0 if r_idx != 1 else np.nan,
                    "ocv_v": ocv,
                    "R_area_ohm_m2": r_area,
                    "log_R_area_ohm_m2": float(np.log(r_area)) if pd.notna(r_area) else np.nan,
                    "log10_Pmax_mW_m2_anode": float(np.log10(p_mw_m2)),
                }
            )
    return pd.DataFrame(rows)


def test_grouped_splits_prevent_paper_and_lab_leakage(tmp_path: Path) -> None:
    """No paper_id or lab_group appears in both train and test in any grouped fold."""
    df = _make_toy_cv_dataframe()

    p_splits_a = list(paper_grouped_splits(df, n_splits=5, seed=7))
    p_splits_b = list(paper_grouped_splits(df, n_splits=5, seed=7))
    assert len(p_splits_a) == 5
    for (tr_a, te_a), (tr_b, te_b) in zip(p_splits_a, p_splits_b, strict=True):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(te_a, te_b)
        assert_no_leak(tr_a, te_a, df["paper_id"].to_numpy())

    # Stratified group split by substrate
    s_splits = list(
        grouped_splits(
            df,
            df["log10_Pmax_mW_m2_anode"],
            df["paper_id"],
            n_splits=4,
            strata=df["substrate"],
            seed=3,
        )
    )
    for tr, te in s_splits:
        assert_no_leak(tr, te, df["paper_id"].to_numpy())

    # Lab-grouped split keeps both lab_group and paper_id disjoint
    l_splits = list(lab_grouped_splits(df, n_splits=5, seed=1))
    for tr, te in l_splits:
        assert_no_leak(tr, te, df["lab_group"].to_numpy())
        assert_no_leak(tr, te, df["paper_id"].to_numpy())

    # Save split assignments
    saved = save_split_assignments(
        p_splits_a, df, tmp_path / "splits.csv", split_kind="paper_grouped", seed=7
    )
    assert pd.read_csv(saved).shape[0] > 0

    # Leakage assertion catches intentional violation
    with pytest.raises(AssertionError):
        assert_no_leak(np.array([0, 3]), np.array([1, 4]), df["paper_id"].to_numpy())


def test_physics_only_and_per_substrate_median_baselines() -> None:
    """Physics-only baseline matches OCV^2/(4*R_area) and substrate median falls back safely."""
    phys = PhysicsOnlyMFCBaseline().fit(pd.DataFrame(), np.array([]))
    df_phys = pd.DataFrame(
        [
            {"ocv_v": 0.6, "R_area_ohm_m2": 1.0},  # 0.09 W/m2 = 90 mW/m2
            {"ocv_v": 0.6, "R_area_ohm_m2": np.nan},
        ]
    )
    preds = phys.predict(df_phys)
    assert preds[0] == pytest.approx(math.log10(90.0))
    assert np.isnan(preds[1])

    sub_model = PerSubstrateMedianRegressor().fit(
        pd.DataFrame({"substrate": ["acetate", "acetate", "glucose"]}),
        np.array([2.0, 2.4, 1.8]),
    )
    sub_preds = sub_model.predict(
        pd.DataFrame({"substrate": ["acetate", "unseen_substrate"]})
    )
    assert sub_preds[0] == pytest.approx(2.2)
    assert sub_preds[1] == pytest.approx(2.0)  # global training median


def test_all_required_baselines_run_under_grouped_and_random_cv() -> None:
    """All 8 required baselines evaluate cleanly under paper-grouped and random CV."""
    df = _make_toy_cv_dataframe()

    grouped_res = evaluate_baselines_cv(
        df, baseline_names=REQUIRED_BASELINES, split_mode="paper_grouped", n_splits=5, seed=0
    )
    random_res = evaluate_baselines_cv(
        df, baseline_names=("ridge",), split_mode="random", n_splits=5, seed=0
    )
    assert set(grouped_res.keys()) == set(REQUIRED_BASELINES)
    for name in REQUIRED_BASELINES:
        overall = grouped_res[name]["overall"]
        assert overall["n_eval"] > 0
        assert np.isfinite(overall["rmse_log10"])
        assert np.isfinite(overall["rmse_orig"])

    # Verify random comparison splits cover full length
    assert len(list(random_comparison_splits(len(df), n_splits=5, seed=0))) == 5
    gap = generalization_gap(
        grouped_res["ridge"]["overall"]["rmse_log10"],
        random_res["ridge"]["overall"]["rmse_log10"],
    )
    assert np.isfinite(gap)


def test_metrics_bootstrap_per_paper_and_physical_consistency() -> None:
    """Verify paper-cluster bootstrap CIs, per-paper summary, and physical checks."""
    y_true = np.array([2.0, 2.2, 2.5, 2.7, 3.0, 3.1])
    y_pred = np.array([2.1, 2.1, 2.4, 2.9, 2.8, 3.2])
    pids = np.array(["p1", "p1", "p2", "p2", "p3", "p3"])

    reg = compute_regression_metrics(y_true, y_pred)
    assert reg["rmse_log10"] > 0
    assert reg["rmse_orig"] > 0

    pt, lo, hi = bootstrap_paper_ci(
        np.abs(y_pred - y_true), pids, n_bootstrap=200, seed=42, stat="mean"
    )
    assert lo <= pt <= hi

    g_pt, g_lo, g_hi = bootstrap_gap_ci(
        y_pred - y_true, pids, (y_pred - y_true) * 0.5, pids, n_bootstrap=200, seed=42
    )
    assert g_lo <= g_pt <= g_hi

    pp_df = per_paper_error_summary(y_true, y_pred, pids)
    assert len(pp_df) == 3

    phys = physical_consistency_metrics(
        np.array([0.5, -0.1]),
        pred_ocv_v=np.array([0.7, 2.0]),
        pred_r_area_ohm_m2=np.array([0.2, 0.5]),
        reported_ocv_v=np.array([0.65, np.nan]),
        reported_r_area_ohm_m2=np.array([0.25, np.nan]),
    )
    assert phys["power_non_positive_frac"] == pytest.approx(0.5)
    assert phys["ocv_out_of_bounds_frac"] == pytest.approx(0.5)
    assert phys["ocv_mae_v"] == pytest.approx(0.05)
