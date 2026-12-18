"""Held-out fold SHAP, permutation importance, uncertainty intervals, and ablations (Phase 7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import shap
import torch
import yaml
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error

from mfc.baselines import (
    DEFAULT_CONFIG_PATH,
    build_baseline,
    build_preprocessor,
    load_modeling_features_config,
)
from mfc.metrics import (
    compute_regression_metrics,
    per_paper_error_summary,
    physical_consistency_metrics,
)
from mfc.physics_model import ModelVariant
from mfc.schema import assert_training_rows_approved
from mfc.splits import assert_no_leak, grouped_splits
from mfc.train import get_git_commit_hash, predict_physics_bundle, train_ensemble_on_fold

_PHYSICS_VARIANTS: tuple[ModelVariant, ...] = (
    "plain_mlp",
    "soft_constraint",
    "gray_box",
    "gray_box_residual",
)
_TREE_SHAP_MODELS: tuple[str, ...] = ("random_forest", "xgboost")


class _DataFramePredictAdapter(BaseEstimator, RegressorMixin):
    """Wrap a fitted sklearn pipeline/estimator to ensure DataFrame inputs during permutation."""

    def __init__(self, estimator: Any, columns: list[str]) -> None:
        self.estimator = estimator
        self.columns = columns

    def fit(self, X: Any, y: Any = None) -> _DataFramePredictAdapter:
        _ = (X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns)
        return np.asarray(self.estimator.predict(frame), dtype=float)


class _PhysicsEnsembleRawAdapter(BaseEstimator, RegressorMixin):
    """Wrap a fold-trained PyTorch ensemble for raw-DataFrame permutation importance."""

    def __init__(self, bundles: list[dict[str, Any]], columns: list[str]) -> None:
        self.bundles = bundles
        self.columns = columns

    def fit(self, X: Any, y: Any = None) -> _PhysicsEnsembleRawAdapter:
        _ = (X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns)
        preds = [predict_physics_bundle(b, frame)["log10_pmax_mw_m2"] for b in self.bundles]
        return np.mean(np.vstack(preds), axis=0)


class _PhysicsEnsembleTransformedAdapter(BaseEstimator, RegressorMixin):
    """Wrap a fold-trained PyTorch ensemble for transformed-matrix permutation importance."""

    def __init__(self, bundles: list[dict[str, Any]]) -> None:
        self.bundles = bundles

    def fit(self, X: Any, y: Any = None) -> _PhysicsEnsembleTransformedAdapter:
        _ = (X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        x_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        preds: list[np.ndarray] = []
        for bundle in self.bundles:
            model = bundle["model"]
            model.eval()
            with torch.no_grad():
                out = model(x_t)["log10_pmax_mw_m2"].detach().cpu().numpy()
            preds.append(out)
        return np.mean(np.vstack(preds), axis=0)


def _neg_rmse_scorer(estimator: Any, X: Any, y_true: np.ndarray) -> float:
    """Finite-safe negative RMSE scorer for held-out permutation importance."""
    y_arr = np.asarray(y_true, dtype=float)
    preds = np.asarray(estimator.predict(X), dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(preds)
    if not valid.any():
        return -1e9
    return -float(root_mean_squared_error(y_arr[valid], preds[valid]))


def _prepare_cv_data(
    df: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
    config_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], str]:
    """Filter non-null target rows and build strictly paper-grouped folds."""
    cfg_path = Path(config_path)
    cfg = load_modeling_features_config(cfg_path)
    target_col = cfg.target_column
    assert_training_rows_approved(df)
    work_df = df[df[target_col].notna()].reset_index(drop=True)
    if "paper_id" not in work_df.columns:
        raise KeyError("DataFrame must contain 'paper_id' for paper-grouped CV.")
    y = work_df[target_col].to_numpy(dtype=float)
    paper_ids = work_df["paper_id"].to_numpy()
    splits = list(grouped_splits(work_df, y, paper_ids, n_splits=n_splits, seed=seed))
    for tr_idx, te_idx in splits:
        assert_no_leak(tr_idx, te_idx, paper_ids)
    return work_df, y, paper_ids, splits, target_col


def _load_physics_bounds(
    config_path: Path,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Load plausible OCV and area-specific resistance bounds from YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val = cfg.get("validation", {})
    mod = cfg.get("modeling", {})
    ocv_raw = val.get("ocv_plausible_bounds_v", [0.05, 1.5])
    r_raw = mod.get("r_area_plausible_bounds_ohm_m2", [1e-5, 100.0])
    return (float(ocv_raw[0]), float(ocv_raw[1])), (float(r_raw[0]), float(r_raw[1]))


def _resolve_raw_feature_columns(
    df: pd.DataFrame,
    *,
    include_diagnostic: bool,
    include_physics_cols: bool,
    config_path: Path,
) -> list[str]:
    """Collect raw input feature columns present in df."""
    cfg_path = Path(config_path)
    cfg = load_modeling_features_config(cfg_path)
    cols: list[str] = [c for c in cfg.design_numeric_features if c in df.columns]
    cols.extend(c for c in cfg.design_categorical_features if c in df.columns)
    if include_diagnostic or include_physics_cols:
        for c in (*cfg.diagnostic_numeric_features, "R_area_ohm_m2"):
            if c in df.columns and c not in cols:
                cols.append(c)
    return cols


def _extract_reported_r_area(df: pd.DataFrame) -> np.ndarray | None:
    """Extract reported R_area [ohm*m2] from raw or log column if present."""
    if "R_area_ohm_m2" in df.columns:
        return df["R_area_ohm_m2"].to_numpy(dtype=float)
    if "log_R_area_ohm_m2" in df.columns:
        log_r = df["log_R_area_ohm_m2"].to_numpy(dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.where(np.isfinite(log_r), np.exp(np.clip(log_r, -20.0, 20.0)), np.nan)
    return None


def compute_importance_stability(fold_importance_df: pd.DataFrame) -> dict[str, Any]:
    """Quantify feature importance mean, std, CV, and pairwise fold Spearman rank correlation."""
    required = {"fold", "feature", "importance"}
    missing = required - set(fold_importance_df.columns)
    if missing:
        raise ValueError(f"fold_importance_df missing required columns: {sorted(missing)}")

    if fold_importance_df.empty:
        empty_summary = pd.DataFrame(
            columns=["feature", "mean_importance", "std_importance", "cv_importance", "n_folds"]
        )
        return {
            "feature_summary": empty_summary,
            "pairwise_spearman": [],
            "spearman_matrix": pd.DataFrame(),
            "mean_spearman_r": float("nan"),
            "min_spearman_r": float("nan"),
            "max_spearman_r": float("nan"),
        }

    pivot = fold_importance_df.pivot_table(
        index="feature", columns="fold", values="importance", aggfunc="mean"
    ).fillna(0.0)
    n_folds = pivot.shape[1]
    mean_imp = pivot.mean(axis=1)
    std_imp = pivot.std(axis=1, ddof=1) if n_folds > 1 else pd.Series(0.0, index=pivot.index)
    abs_mean = mean_imp.abs()
    cv_imp = pd.Series(
        np.where(abs_mean > 1e-12, std_imp / abs_mean, 0.0),
        index=pivot.index,
    )

    summary_df = (
        pd.DataFrame(
            {
                "feature": pivot.index.astype(str),
                "mean_importance": mean_imp.to_numpy(dtype=float),
                "std_importance": std_imp.to_numpy(dtype=float),
                "cv_importance": cv_imp.to_numpy(dtype=float),
                "n_folds": int(n_folds),
            }
        )
        .sort_values("mean_importance", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )

    fold_cols = list(pivot.columns)
    spearman_mat = pd.DataFrame(np.eye(n_folds, dtype=float), index=fold_cols, columns=fold_cols)
    pairwise: list[dict[str, Any]] = []
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            vec_a = pivot.iloc[:, i].to_numpy(dtype=float)
            vec_b = pivot.iloc[:, j].to_numpy(dtype=float)
            if np.std(vec_a) == 0.0 and np.std(vec_b) == 0.0:
                rho = 1.0
            elif np.std(vec_a) == 0.0 or np.std(vec_b) == 0.0:
                rho = float("nan")
            else:
                rho = float(pd.Series(vec_a).corr(pd.Series(vec_b), method="spearman"))
            spearman_mat.iloc[i, j] = rho
            spearman_mat.iloc[j, i] = rho
            pairwise.append(
                {
                    "fold_a": fold_cols[i],
                    "fold_b": fold_cols[j],
                    "spearman_r": rho,
                }
            )

    pair_rhos = np.array([p["spearman_r"] for p in pairwise], dtype=float)
    valid_rhos = pair_rhos[np.isfinite(pair_rhos)]
    mean_rho = float(np.mean(valid_rhos)) if valid_rhos.size else float("nan")
    min_rho = float(np.min(valid_rhos)) if valid_rhos.size else float("nan")
    max_rho = float(np.max(valid_rhos)) if valid_rhos.size else float("nan")

    return {
        "feature_summary": summary_df,
        "pairwise_spearman": pairwise,
        "spearman_matrix": spearman_mat,
        "mean_spearman_r": mean_rho,
        "min_spearman_r": min_rho,
        "max_spearman_r": max_rho,
    }


def compute_heldout_shap(
    df: pd.DataFrame,
    *,
    model_name: Literal["random_forest", "xgboost"] = "xgboost",
    n_splits: int = 5,
    seed: int = 0,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Compute TreeExplainer SHAP values strictly on held-out paper-grouped test folds."""
    if model_name not in _TREE_SHAP_MODELS:
        raise ValueError(
            f"Tree SHAP supports only {_TREE_SHAP_MODELS}; got {model_name!r}."
        )

    work_df, y, paper_ids, splits, _ = _prepare_cv_data(
        df, n_splits=n_splits, seed=seed, config_path=config_path
    )
    fold_rows: list[dict[str, Any]] = []
    fold_shap_frames: list[pd.DataFrame] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        assert_no_leak(tr_idx, te_idx, paper_ids)
        train_df = work_df.iloc[tr_idx].reset_index(drop=True)
        test_df = work_df.iloc[te_idx].reset_index(drop=True)

        pipe = build_baseline(
            model_name,
            seed=seed + fold_idx,
            df_template=train_df,
            include_diagnostic=include_diagnostic,
            config_path=config_path,
        )
        pipe.fit(train_df, y[tr_idx])

        prep = pipe.named_steps["prep"]
        tree_model = pipe.named_steps["model"]
        x_te_t = np.asarray(prep.transform(test_df), dtype=float)
        feat_names = [str(name) for name in prep.get_feature_names_out()]

        explainer = shap.TreeExplainer(tree_model)
        shap_vals = explainer.shap_values(x_te_t)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_arr = np.asarray(shap_vals, dtype=float)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr[:, :, 0]

        mean_abs = np.mean(np.abs(shap_arr), axis=0)
        mean_signed = np.mean(shap_arr, axis=0)
        for feat, abs_val, signed_val in zip(feat_names, mean_abs, mean_signed, strict=True):
            fold_rows.append(
                {
                    "fold": int(fold_idx),
                    "feature": feat,
                    "importance": float(abs_val),
                    "mean_signed_shap": float(signed_val),
                }
            )

        fold_df = pd.DataFrame(shap_arr, columns=feat_names)
        fold_df.insert(0, "fold", int(fold_idx))
        fold_df.insert(1, "paper_id", test_df["paper_id"].to_numpy())
        fold_shap_frames.append(fold_df)

    fold_importance_df = pd.DataFrame(fold_rows)
    stability = compute_importance_stability(fold_importance_df)
    return {
        "model_name": model_name,
        "n_splits": n_splits,
        "seed": seed,
        "n_test_rows": len(work_df),
        "fold_importance_df": fold_importance_df,
        "fold_shap_frames": fold_shap_frames,
        "stability": stability,
    }


def compute_heldout_permutation_importance(
    df: pd.DataFrame,
    *,
    model_name: str = "xgboost",
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 0,
    feature_space: Literal["raw", "transformed"] = "raw",
    include_diagnostic: bool = False,
    n_ensemble: int = 1,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Compute sklearn permutation importance strictly on held-out paper-grouped test folds."""
    if feature_space not in {"raw", "transformed"}:
        raise ValueError(f"Unsupported feature_space: {feature_space!r}")

    work_df, y, paper_ids, splits, _ = _prepare_cv_data(
        df, n_splits=n_splits, seed=seed, config_path=config_path
    )
    raw_cols = _resolve_raw_feature_columns(
        work_df,
        include_diagnostic=include_diagnostic,
        include_physics_cols=(model_name == "physics_only"),
        config_path=config_path,
    )
    is_physics_nn = model_name in _PHYSICS_VARIANTS
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        assert_no_leak(tr_idx, te_idx, paper_ids)
        train_df = work_df.iloc[tr_idx].reset_index(drop=True)
        test_df = work_df.iloc[te_idx].reset_index(drop=True)
        y_tr = y[tr_idx]
        y_te = y[te_idx]
        fold_seed = seed + fold_idx

        if is_physics_nn:
            ens = train_ensemble_on_fold(
                train_df,
                test_df,
                variant=model_name,  # type: ignore[arg-type]
                base_seed=seed + fold_idx * 1000,
                n_ensemble=n_ensemble,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            bundles = ens["bundles"]
            if feature_space == "raw":
                adapter: BaseEstimator = _PhysicsEnsembleRawAdapter(bundles, raw_cols)
                x_eval: Any = test_df[raw_cols]
                feat_names = list(raw_cols)
            else:
                prep = bundles[0]["preprocessor"]
                adapter = _PhysicsEnsembleTransformedAdapter(bundles)
                x_eval = np.asarray(prep.transform(test_df), dtype=np.float32)
                feat_names = [str(name) for name in prep.get_feature_names_out()]
        elif feature_space == "raw":
            model = build_baseline(
                model_name,
                seed=fold_seed,
                df_template=train_df,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            model.fit(train_df, y_tr)
            adapter = _DataFramePredictAdapter(model, raw_cols)
            x_eval = test_df[raw_cols]
            feat_names = list(raw_cols)
        else:
            if model_name in {"per_substrate_median", "physics_only"}:
                raise ValueError(
                    f"Model {model_name!r} requires feature_space='raw' (uses raw columns)."
                )
            prep = build_preprocessor(
                train_df, include_diagnostic=include_diagnostic, config_path=config_path
            )
            x_tr_t = np.asarray(prep.fit_transform(train_df), dtype=float)
            x_eval = np.asarray(prep.transform(test_df), dtype=float)
            est = build_baseline(
                model_name,
                seed=fold_seed,
                df_template=None,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            est.fit(x_tr_t, y_tr)
            adapter = est
            feat_names = (
                [str(name) for name in prep.get_feature_names_out()]
                if model_name != "global_median"
                else [f"f_{i}" for i in range(x_eval.shape[1])]
            )

        perm = permutation_importance(
            adapter,
            x_eval,
            y_te,
            scoring=_neg_rmse_scorer,
            n_repeats=n_repeats,
            random_state=fold_seed,
        )
        for feat, imp_m, imp_s in zip(
            feat_names, perm.importances_mean, perm.importances_std, strict=True
        ):
            fold_rows.append(
                {
                    "fold": int(fold_idx),
                    "feature": feat,
                    "importance": float(imp_m),
                    "importance_std": float(imp_s),
                }
            )

    fold_importance_df = pd.DataFrame(fold_rows)
    stability = compute_importance_stability(fold_importance_df)
    return {
        "model_name": model_name,
        "feature_space": feature_space,
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "seed": seed,
        "n_test_rows": len(work_df),
        "fold_importance_df": fold_importance_df,
        "stability": stability,
    }


def compute_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    """Compute empirical prediction-interval coverage and interval widths."""
    y_arr = np.asarray(y_true, dtype=float)
    lo_arr = np.asarray(lower, dtype=float)
    hi_arr = np.asarray(upper, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(lo_arr) & np.isfinite(hi_arr)
    if not valid.any():
        return {
            "n_eval": 0,
            "coverage": float("nan"),
            "mean_width": float("nan"),
            "median_width": float("nan"),
        }

    y_v = y_arr[valid]
    lo_v = np.minimum(lo_arr[valid], hi_arr[valid])
    hi_v = np.maximum(lo_arr[valid], hi_arr[valid])
    covered = (y_v >= lo_v) & (y_v <= hi_v)
    widths = hi_v - lo_v
    return {
        "n_eval": int(valid.sum()),
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }


def evaluate_uncertainty_cv(
    df: pd.DataFrame,
    *,
    method: Literal["gray_box_ensemble", "gaussian_process"] = "gray_box_ensemble",
    n_splits: int = 5,
    n_ensemble: int = 5,
    seed: int = 0,
    z_score: float = 1.96,
    tune_inner_cv: bool = False,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Evaluate held-out prediction intervals under paper-grouped CV."""
    if method not in {"gray_box_ensemble", "gaussian_process"}:
        raise ValueError(f"Unsupported uncertainty method: {method!r}")

    work_df, y, paper_ids, splits, _ = _prepare_cv_data(
        df, n_splits=n_splits, seed=seed, config_path=config_path
    )
    n_rows = len(work_df)
    oof_mean = np.full(n_rows, np.nan, dtype=float)
    oof_std = np.full(n_rows, np.nan, dtype=float)
    oof_lower = np.full(n_rows, np.nan, dtype=float)
    oof_upper = np.full(n_rows, np.nan, dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        assert_no_leak(tr_idx, te_idx, paper_ids)
        train_df = work_df.iloc[tr_idx].reset_index(drop=True)
        test_df = work_df.iloc[te_idx].reset_index(drop=True)

        if method == "gray_box_ensemble":
            ens = train_ensemble_on_fold(
                train_df,
                test_df,
                variant="gray_box",
                base_seed=seed + fold_idx * 1000,
                n_ensemble=n_ensemble,
                tune_inner_cv=tune_inner_cv,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            pred_mean = np.asarray(ens["pred_mean"], dtype=float)
            pred_std = np.asarray(ens["pred_std"], dtype=float)
        else:
            prep = build_preprocessor(
                train_df, include_diagnostic=include_diagnostic, config_path=config_path
            )
            x_tr_t = np.asarray(prep.fit_transform(train_df), dtype=float)
            x_te_t = np.asarray(prep.transform(test_df), dtype=float)
            kernel = (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=1.0, length_scale_bounds=(1e-3, 1e3), nu=2.5)
                + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 10.0))
            )
            gpr = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=2,
                random_state=seed + fold_idx,
            )
            gpr.fit(x_tr_t, y[tr_idx])
            pred_mean, pred_std = gpr.predict(x_te_t, return_std=True)
            pred_mean = np.asarray(pred_mean, dtype=float)
            pred_std = np.maximum(np.asarray(pred_std, dtype=float), 0.0)

        lower = pred_mean - z_score * pred_std
        upper = pred_mean + z_score * pred_std
        oof_mean[te_idx] = pred_mean
        oof_std[te_idx] = pred_std
        oof_lower[te_idx] = lower
        oof_upper[te_idx] = upper

        fm = compute_regression_metrics(y[te_idx], pred_mean)
        fm.update(compute_interval_coverage(y[te_idx], lower, upper))
        fm["fold"] = float(fold_idx)
        fold_metrics.append(fm)

    overall_metrics = compute_regression_metrics(y, oof_mean)
    coverage = compute_interval_coverage(y, oof_lower, oof_upper)
    paper_summary = per_paper_error_summary(y, oof_mean, paper_ids)
    return {
        "method": method,
        "n_splits": n_splits,
        "n_ensemble": n_ensemble if method == "gray_box_ensemble" else 1,
        "z_score": float(z_score),
        "seed": seed,
        "overall_metrics": overall_metrics,
        "coverage": coverage,
        "fold_metrics": fold_metrics,
        "per_paper_summary": paper_summary,
        "oof_mean": oof_mean,
        "oof_std": oof_std,
        "oof_lower": oof_lower,
        "oof_upper": oof_upper,
        "y_true": y,
        "paper_ids": paper_ids,
    }


def run_physics_ablations(
    df: pd.DataFrame,
    *,
    variants: tuple[ModelVariant, ...] = _PHYSICS_VARIANTS,
    n_splits: int = 5,
    n_ensemble: int = 3,
    seed: int = 0,
    z_score: float = 1.96,
    tune_inner_cv: bool = False,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run paper-grouped ablations across plain MLP, soft-constraint, gray-box, and residual."""
    work_df, y, paper_ids, splits, _ = _prepare_cv_data(
        df, n_splits=n_splits, seed=seed, config_path=config_path
    )
    ocv_bounds, r_area_bounds = _load_physics_bounds(config_path)
    reported_ocv = (
        work_df["ocv_v"].to_numpy(dtype=float) if "ocv_v" in work_df.columns else None
    )
    reported_r_area = _extract_reported_r_area(work_df)

    n_rows = len(work_df)
    variant_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for variant in variants:
        if variant not in _PHYSICS_VARIANTS:
            raise ValueError(f"Unsupported physics ablation variant: {variant!r}")

        oof_mean = np.full(n_rows, np.nan, dtype=float)
        oof_std = np.full(n_rows, np.nan, dtype=float)
        oof_lower = np.full(n_rows, np.nan, dtype=float)
        oof_upper = np.full(n_rows, np.nan, dtype=float)
        oof_ocv = np.full(n_rows, np.nan, dtype=float)
        oof_log_r = np.full(n_rows, np.nan, dtype=float)
        has_ocv = False
        has_log_r = False
        fold_metrics: list[dict[str, float]] = []

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            assert_no_leak(tr_idx, te_idx, paper_ids)
            ens = train_ensemble_on_fold(
                work_df.iloc[tr_idx],
                work_df.iloc[te_idx],
                variant=variant,
                base_seed=seed + fold_idx * 1000,
                n_ensemble=n_ensemble,
                tune_inner_cv=tune_inner_cv,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            pred_mean = np.asarray(ens["pred_mean"], dtype=float)
            pred_std = np.asarray(ens["pred_std"], dtype=float)
            lower = pred_mean - z_score * pred_std
            upper = pred_mean + z_score * pred_std

            oof_mean[te_idx] = pred_mean
            oof_std[te_idx] = pred_std
            oof_lower[te_idx] = lower
            oof_upper[te_idx] = upper

            if "ocv_mean" in ens:
                oof_ocv[te_idx] = np.asarray(ens["ocv_mean"], dtype=float)
                has_ocv = True
            if "log_r_mean" in ens:
                oof_log_r[te_idx] = np.asarray(ens["log_r_mean"], dtype=float)
                has_log_r = True

            fm = compute_regression_metrics(y[te_idx], pred_mean)
            fm.update(compute_interval_coverage(y[te_idx], lower, upper))
            fm["fold"] = float(fold_idx)
            fold_metrics.append(fm)

        overall_metrics = compute_regression_metrics(y, oof_mean)
        coverage = compute_interval_coverage(y, oof_lower, oof_upper)
        pred_pmax_w_m2 = np.power(10.0, np.clip(oof_mean, -12.0, 12.0)) / 1000.0
        pred_r_area = (
            np.exp(np.clip(oof_log_r, -20.0, 20.0)) if has_log_r else None
        )
        consistency = physical_consistency_metrics(
            pred_pmax_w_m2,
            pred_ocv_v=oof_ocv if has_ocv else None,
            pred_r_area_ohm_m2=pred_r_area,
            reported_ocv_v=reported_ocv,
            reported_r_area_ohm_m2=reported_r_area,
            ocv_bounds=ocv_bounds,
            r_area_bounds=r_area_bounds,
        )

        variant_results[variant] = {
            "variant": variant,
            "overall_metrics": overall_metrics,
            "coverage": coverage,
            "physical_consistency": consistency,
            "fold_metrics": fold_metrics,
            "fold_rmse_mean": float(np.nanmean([f["rmse_log10"] for f in fold_metrics])),
            "fold_rmse_std": float(np.nanstd([f["rmse_log10"] for f in fold_metrics])),
            "oof_mean": oof_mean,
            "oof_std": oof_std,
            "oof_lower": oof_lower,
            "oof_upper": oof_upper,
            "oof_ocv": oof_ocv if has_ocv else None,
            "oof_log_r": oof_log_r if has_log_r else None,
        }
        summary_rows.append(
            {
                "variant": variant,
                **overall_metrics,
                **coverage,
                **consistency,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_dir / "ablation_summary.csv", index=False)
        serializable = {
            v: {
                "overall_metrics": res["overall_metrics"],
                "coverage": res["coverage"],
                "physical_consistency": res["physical_consistency"],
                "fold_rmse_mean": res["fold_rmse_mean"],
                "fold_rmse_std": res["fold_rmse_std"],
            }
            for v, res in variant_results.items()
        }
        (output_dir / "ablation_results.json").write_text(
            json.dumps(serializable, indent=2), encoding="utf-8"
        )

    return {
        "n_splits": n_splits,
        "n_ensemble": n_ensemble,
        "seed": seed,
        "variants": variant_results,
        "summary_df": summary_df,
    }


def compute_explanations(
    df: pd.DataFrame,
    *,
    shap_models: tuple[str, ...] = _TREE_SHAP_MODELS,
    perm_models: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "gray_box"),
    uncertainty_methods: tuple[Literal["gray_box_ensemble", "gaussian_process"], ...] = (
        "gray_box_ensemble",
        "gaussian_process",
    ),
    ablation_variants: tuple[ModelVariant, ...] = _PHYSICS_VARIANTS,
    n_splits: int = 5,
    n_ensemble: int = 3,
    n_repeats: int = 5,
    seed: int = 0,
    z_score: float = 1.96,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Phase 7 held-out SHAP, permutation importance, uncertainty, and ablations."""
    shap_results: dict[str, Any] = {}
    for model_name in shap_models:
        shap_results[model_name] = compute_heldout_shap(
            df,
            model_name=model_name,  # type: ignore[arg-type]
            n_splits=n_splits,
            seed=seed,
            include_diagnostic=include_diagnostic,
            config_path=config_path,
        )

    perm_results: dict[str, Any] = {}
    for model_name in perm_models:
        perm_results[model_name] = compute_heldout_permutation_importance(
            df,
            model_name=model_name,
            n_splits=n_splits,
            n_repeats=n_repeats,
            seed=seed,
            feature_space="raw",
            include_diagnostic=include_diagnostic,
            n_ensemble=n_ensemble,
            config_path=config_path,
        )

    uncertainty_results: dict[str, Any] = {}
    uncertainty_rows: list[dict[str, Any]] = []
    for method in uncertainty_methods:
        res = evaluate_uncertainty_cv(
            df,
            method=method,
            n_splits=n_splits,
            n_ensemble=n_ensemble,
            seed=seed,
            z_score=z_score,
            include_diagnostic=include_diagnostic,
            config_path=config_path,
        )
        uncertainty_results[method] = res
        uncertainty_rows.append(
            {
                "method": method,
                **res["overall_metrics"],
                **res["coverage"],
            }
        )
    uncertainty_summary_df = pd.DataFrame(uncertainty_rows)

    ablation_results = run_physics_ablations(
        df,
        variants=ablation_variants,
        n_splits=n_splits,
        n_ensemble=n_ensemble,
        seed=seed,
        z_score=z_score,
        include_diagnostic=include_diagnostic,
        config_path=config_path,
        output_dir=output_dir,
    )

    output_files: list[str] = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for model_name, res in shap_results.items():
            p_path = output_dir / f"shap_stability_{model_name}.csv"
            res["stability"]["feature_summary"].to_csv(p_path, index=False)
            output_files.append(str(p_path))

        for model_name, res in perm_results.items():
            p_path = output_dir / f"perm_stability_{model_name}.csv"
            res["stability"]["feature_summary"].to_csv(p_path, index=False)
            output_files.append(str(p_path))

        u_path = output_dir / "uncertainty_summary.csv"
        uncertainty_summary_df.to_csv(u_path, index=False)
        output_files.append(str(u_path))

        a_path = output_dir / "ablation_summary.csv"
        output_files.append(str(a_path))
        ar_path = output_dir / "ablation_results.json"
        output_files.append(str(ar_path))

        cfg_snapshot = output_dir / "config_used.yaml"
        cfg_snapshot.write_text(Path(config_path).read_text(encoding="utf-8"), encoding="utf-8")
        output_files.append(str(cfg_snapshot))
        summary_payload = {
            "git_commit": get_git_commit_hash(),
            "config_used": str(cfg_snapshot),
            "seed": seed,
            "n_splits": n_splits,
            "n_ensemble": n_ensemble,
            "shap_spearman_mean": {
                k: v["stability"]["mean_spearman_r"] for k, v in shap_results.items()
            },
            "perm_spearman_mean": {
                k: v["stability"]["mean_spearman_r"] for k, v in perm_results.items()
            },
            "uncertainty": {
                k: {"overall_metrics": v["overall_metrics"], "coverage": v["coverage"]}
                for k, v in uncertainty_results.items()
            },
        }
        j_path = output_dir / "phase7_summary.json"
        j_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        output_files.append(str(j_path))

    return {
        "shap": shap_results,
        "permutation_importance": perm_results,
        "uncertainty": uncertainty_results,
        "uncertainty_summary_df": uncertainty_summary_df,
        "ablations": ablation_results,
        "output_files": output_files,
    }
