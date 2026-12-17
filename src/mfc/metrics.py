"""Evaluation metrics, generalization gap, bootstrap CIs, and consistency checks (Phase 4+)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true_log10: np.ndarray,
    y_pred_log10: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE, MAE, and R^2 in both log10 space and original mW/m^2 space."""
    y_t = np.asarray(y_true_log10, dtype=float)
    y_p = np.asarray(y_pred_log10, dtype=float)
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    if not mask.any():
        return {
            "n_eval": 0,
            "rmse_log10": float("nan"),
            "mae_log10": float("nan"),
            "r2_log10": float("nan"),
            "rmse_orig": float("nan"),
            "mae_orig": float("nan"),
            "r2_orig": float("nan"),
        }
    y_t = y_t[mask]
    y_p = y_p[mask]

    rmse_log = float(root_mean_squared_error(y_t, y_p))
    mae_log = float(mean_absolute_error(y_t, y_p))
    r2_log = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.std(y_t) > 0 else float("nan")

    # Clip exponent safely to prevent float64 overflow on untrained/extreme predictions
    y_t_orig = np.power(10.0, np.clip(y_t, -12.0, 12.0))
    y_p_orig = np.power(10.0, np.clip(y_p, -12.0, 12.0))
    rmse_orig = float(root_mean_squared_error(y_t_orig, y_p_orig))
    mae_orig = float(mean_absolute_error(y_t_orig, y_p_orig))
    r2_orig = (
        float(r2_score(y_t_orig, y_p_orig))
        if len(y_t_orig) >= 2 and np.std(y_t_orig) > 0
        else float("nan")
    )

    return {
        "n_eval": int(mask.sum()),
        "rmse_log10": rmse_log,
        "mae_log10": mae_log,
        "r2_log10": r2_log,
        "rmse_orig": rmse_orig,
        "mae_orig": mae_orig,
        "r2_orig": r2_orig,
    }


def generalization_gap(grouped_error: float, random_error: float) -> float:
    """Compute generalization gap Delta E = E_grouped - E_random."""
    return float(grouped_error - random_error)


def bootstrap_paper_ci(
    errors: np.ndarray,
    paper_ids: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
    stat: str = "mean",
) -> tuple[float, float, float]:
    """Compute cluster-bootstrap CI resampling over unique papers."""
    err = np.asarray(errors, dtype=float)
    pids = np.asarray(paper_ids)
    valid = np.isfinite(err)
    err = err[valid]
    pids = pids[valid]
    if len(err) == 0:
        return float("nan"), float("nan"), float("nan")

    unique_papers = np.unique(pids)
    paper_slices = [err[pids == p] for p in unique_papers]

    def _agg(vals: np.ndarray) -> float:
        if stat == "rmse":
            return float(np.sqrt(np.mean(np.square(vals))))
        if stat == "mae":
            return float(np.mean(np.abs(vals)))
        return float(np.mean(vals))

    point_est = _agg(err)
    rng = np.random.default_rng(seed)
    n_papers = len(paper_slices)
    boot_vals = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_papers, size=n_papers)
        sampled_err = np.concatenate([paper_slices[i] for i in sampled_idx])
        boot_vals[b] = _agg(sampled_err)

    alpha = 1.0 - ci
    lo = float(np.quantile(boot_vals, alpha / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return point_est, lo, hi


def bootstrap_gap_ci(
    grouped_errors: np.ndarray,
    grouped_paper_ids: np.ndarray,
    random_errors: np.ndarray,
    random_paper_ids: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
    stat: str = "rmse",
) -> tuple[float, float, float]:
    """Compute paper-cluster bootstrap CI for Delta E = E_grouped - E_random."""
    g_est, _, _ = bootstrap_paper_ci(
        grouped_errors, grouped_paper_ids, n_bootstrap=1, seed=seed, stat=stat
    )
    r_est, _, _ = bootstrap_paper_ci(
        random_errors, random_paper_ids, n_bootstrap=1, seed=seed, stat=stat
    )
    point_gap = generalization_gap(g_est, r_est)

    g_err = np.asarray(grouped_errors, dtype=float)
    r_err = np.asarray(random_errors, dtype=float)
    g_pids = np.asarray(grouped_paper_ids)
    r_pids = np.asarray(random_paper_ids)

    g_valid = np.isfinite(g_err)
    r_valid = np.isfinite(r_err)
    g_err, g_pids = g_err[g_valid], g_pids[g_valid]
    r_err, r_pids = r_err[r_valid], r_pids[r_valid]

    g_unique = np.unique(g_pids)
    r_unique = np.unique(r_pids)
    if len(g_unique) == 0 or len(r_unique) == 0:
        return float("nan"), float("nan"), float("nan")

    g_slices = [g_err[g_pids == p] for p in g_unique]
    r_slices = [r_err[r_pids == p] for p in r_unique]

    def _agg(vals: np.ndarray) -> float:
        if stat == "rmse":
            return float(np.sqrt(np.mean(np.square(vals))))
        if stat == "mae":
            return float(np.mean(np.abs(vals)))
        return float(np.mean(vals))

    rng = np.random.default_rng(seed)
    boot_gaps = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        gi = rng.integers(0, len(g_slices), size=len(g_slices))
        ri = rng.integers(0, len(r_slices), size=len(r_slices))
        ge = _agg(np.concatenate([g_slices[i] for i in gi]))
        re = _agg(np.concatenate([r_slices[i] for i in ri]))
        boot_gaps[b] = ge - re

    alpha = 1.0 - ci
    lo = float(np.quantile(boot_gaps, alpha / 2.0))
    hi = float(np.quantile(boot_gaps, 1.0 - alpha / 2.0))
    return point_gap, lo, hi


def per_paper_error_summary(
    y_true_log10: np.ndarray,
    y_pred_log10: np.ndarray,
    paper_ids: np.ndarray,
) -> pd.DataFrame:
    """Compute per-paper RMSE, MAE, and bias in log10 space."""
    df_err = pd.DataFrame(
        {
            "paper_id": np.asarray(paper_ids),
            "y_true": np.asarray(y_true_log10, dtype=float),
            "y_pred": np.asarray(y_pred_log10, dtype=float),
        }
    ).dropna()
    if df_err.empty:
        return pd.DataFrame(columns=["paper_id", "n_rows", "rmse_log10", "mae_log10", "bias_log10"])

    rows = []
    for pid, grp in df_err.groupby("paper_id", sort=True):
        diff = grp["y_pred"].to_numpy() - grp["y_true"].to_numpy()
        rows.append(
            {
                "paper_id": str(pid),
                "n_rows": int(len(grp)),
                "rmse_log10": float(np.sqrt(np.mean(np.square(diff)))),
                "mae_log10": float(np.mean(np.abs(diff))),
                "bias_log10": float(np.mean(diff)),
            }
        )
    return pd.DataFrame(rows).sort_values("rmse_log10", ascending=False).reset_index(drop=True)


def physical_consistency_metrics(
    pred_pmax_w_m2: np.ndarray,
    *,
    pred_ocv_v: np.ndarray | None = None,
    pred_r_area_ohm_m2: np.ndarray | None = None,
    reported_ocv_v: np.ndarray | None = None,
    reported_r_area_ohm_m2: np.ndarray | None = None,
    ocv_bounds: tuple[float, float] = (0.05, 1.5),
    r_area_bounds: tuple[float, float] = (1e-5, 100.0),
) -> dict[str, float]:
    """Measure bound violations and agreement with reported OCV / R_area."""
    p = np.asarray(pred_pmax_w_m2, dtype=float)
    valid_p = np.isfinite(p)
    out: dict[str, float] = {
        "power_non_positive_frac": float(np.mean(p[valid_p] <= 0.0)) if valid_p.any() else 0.0
    }
    if pred_ocv_v is not None:
        ocv = np.asarray(pred_ocv_v, dtype=float)
        vo = np.isfinite(ocv)
        out["ocv_out_of_bounds_frac"] = (
            float(np.mean((ocv[vo] < ocv_bounds[0]) | (ocv[vo] > ocv_bounds[1])))
            if vo.any()
            else 0.0
        )
        if reported_ocv_v is not None:
            rep = np.asarray(reported_ocv_v, dtype=float)
            m = vo & np.isfinite(rep)
            out["ocv_mae_v"] = float(np.mean(np.abs(ocv[m] - rep[m]))) if m.any() else float("nan")

    if pred_r_area_ohm_m2 is not None:
        r = np.asarray(pred_r_area_ohm_m2, dtype=float)
        vr = np.isfinite(r)
        out["r_area_out_of_bounds_frac"] = (
            float(np.mean((r[vr] < r_area_bounds[0]) | (r[vr] > r_area_bounds[1])))
            if vr.any()
            else 0.0
        )
        if reported_r_area_ohm_m2 is not None:
            rep_r = np.asarray(reported_r_area_ohm_m2, dtype=float)
            m = vr & np.isfinite(rep_r) & (r > 0) & (rep_r > 0)
            out["log_r_area_mae"] = (
                float(np.mean(np.abs(np.log(r[m]) - np.log(rep_r[m]))))
                if m.any()
                else float("nan")
            )
    return out
