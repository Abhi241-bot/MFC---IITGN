"""Baseline models including median, linear, tree, SVR, MLP, and physics-only (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from mfc.metrics import compute_regression_metrics
from mfc.schema import assert_training_rows_approved
from mfc.splits import assert_no_leak, grouped_splits, random_comparison_splits

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

REQUIRED_BASELINES: tuple[str, ...] = (
    "global_median",
    "per_substrate_median",
    "ridge",
    "random_forest",
    "xgboost",
    "svr",
    "mlp",
    "physics_only",
)


@dataclass(frozen=True)
class ModelingFeaturesConfig:
    """Feature and target columns loaded from YAML."""

    target_column: str
    design_numeric_features: tuple[str, ...]
    design_categorical_features: tuple[str, ...]
    diagnostic_numeric_features: tuple[str, ...]
    n_splits: int


def load_baseline_hyperparams(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, dict[str, Any]]:
    """Load fixed baseline hyperparameters from `modeling.baselines` in YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        raw = cfg["modeling"]["baselines"]
    except KeyError as exc:
        raise KeyError(
            f"Config {config_path} lacks 'modeling.baselines' hyperparameters."
        ) from exc
    return {str(k): dict(v or {}) for k, v in raw.items()}


def load_modeling_features_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> ModelingFeaturesConfig:
    """Load modeling feature lists and split counts from YAML."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m = cfg["modeling"]
    return ModelingFeaturesConfig(
        target_column=str(m["target_column"]),
        design_numeric_features=tuple(m["design_numeric_features"]),
        design_categorical_features=tuple(m["design_categorical_features"]),
        diagnostic_numeric_features=tuple(m["diagnostic_numeric_features"]),
        n_splits=int(m["n_splits"]),
    )


class PerSubstrateMedianRegressor(BaseEstimator, RegressorMixin):
    """Baseline predicting training median per substrate, falling back to global median."""

    def __init__(self, substrate_col: str = "substrate") -> None:
        self.substrate_col = substrate_col

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> PerSubstrateMedianRegressor:
        """Fit per-substrate medians strictly on training fold rows."""
        y_arr = np.asarray(y, dtype=float)
        self.global_median_ = float(np.nanmedian(y_arr))
        self.medians_: dict[str, float] = {}
        if isinstance(X, pd.DataFrame) and self.substrate_col in X.columns:
            subs = X[self.substrate_col].fillna("missing").astype(str)
            for sub_val in subs.unique():
                mask = (subs == sub_val).to_numpy()
                vals = y_arr[mask]
                if np.isfinite(vals).any():
                    self.medians_[sub_val] = float(np.nanmedian(vals))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using fitted substrate medians or global training median."""
        if not isinstance(X, pd.DataFrame) or self.substrate_col not in X.columns:
            return np.full(len(X), self.global_median_, dtype=float)
        subs = X[self.substrate_col].fillna("missing").astype(str)
        return np.array(
            [self.medians_.get(s, self.global_median_) for s in subs],
            dtype=float,
        )


class PhysicsOnlyMFCBaseline(BaseEstimator, RegressorMixin):
    """Circuit-law baseline: P_area = OCV^2 / (4 * R_area) [W/m^2] -> log10(mW/m^2)."""

    def __init__(
        self,
        ocv_col: str = "ocv_v",
        r_area_col: str = "R_area_ohm_m2",
        log_r_col: str = "log_R_area_ohm_m2",
    ) -> None:
        self.ocv_col = ocv_col
        self.r_area_col = r_area_col
        self.log_r_col = log_r_col

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> PhysicsOnlyMFCBaseline:
        """No learned parameters; stores column presence only."""
        _ = (X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Compute log10(Pmax_mW_m2) from OCV and R_area; NaN where either is missing."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PhysicsOnlyMFCBaseline requires a DataFrame with OCV and R_area.")
        n = len(X)
        preds = np.full(n, np.nan, dtype=float)
        if self.ocv_col not in X.columns:
            return preds
        ocv = X[self.ocv_col].to_numpy(dtype=float)

        if self.r_area_col in X.columns:
            r_area = X[self.r_area_col].to_numpy(dtype=float)
        elif self.log_r_col in X.columns:
            r_area = np.exp(X[self.log_r_col].to_numpy(dtype=float))
        else:
            return preds

        valid = np.isfinite(ocv) & np.isfinite(r_area) & (ocv > 0.0) & (r_area > 0.0)
        if valid.any():
            p_w_m2 = np.square(ocv[valid]) / (4.0 * r_area[valid])
            preds[valid] = np.log10(p_w_m2 * 1000.0)
        return preds


def build_preprocessor(
    df: pd.DataFrame,
    *,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> ColumnTransformer:
    """Create fold-isolated preprocessor with median imputation + missing indicators."""
    cfg = load_modeling_features_config(config_path)
    num_cols = list(cfg.design_numeric_features)
    if include_diagnostic:
        num_cols.extend(cfg.diagnostic_numeric_features)
    num_cols = [c for c in num_cols if c in df.columns and df[c].notna().any()]
    cat_cols = [c for c in cfg.design_categorical_features if c in df.columns]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_baseline(
    name: str,
    *,
    seed: int = 0,
    df_template: pd.DataFrame | None = None,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> BaseEstimator:
    """Construct a named MFC baseline model with fold-safe preprocessing."""
    if name == "global_median":
        return DummyRegressor(strategy="median")
    if name == "per_substrate_median":
        return PerSubstrateMedianRegressor()
    if name == "physics_only":
        return PhysicsOnlyMFCBaseline()

    if name not in {"ridge", "random_forest", "xgboost", "svr", "mlp"}:
        raise ValueError(f"Unknown baseline model: {name!r}. Valid: {REQUIRED_BASELINES}")
    hp = dict(load_baseline_hyperparams(config_path).get(name, {}))
    if "hidden_layer_sizes" in hp:
        hp["hidden_layer_sizes"] = tuple(hp["hidden_layer_sizes"])
    estimators: dict[str, Any] = {
        "ridge": lambda: Ridge(**hp),
        "random_forest": lambda: RandomForestRegressor(**hp, random_state=seed),
        "xgboost": lambda: XGBRegressor(**hp, random_state=seed),
        "svr": lambda: SVR(**hp),
        "mlp": lambda: MLPRegressor(**hp, random_state=seed),
    }
    estimator: BaseEstimator = estimators[name]()

    if df_template is None:
        return estimator

    preprocessor = build_preprocessor(
        df_template,
        include_diagnostic=include_diagnostic,
        config_path=config_path,
    )
    return Pipeline(steps=[("prep", preprocessor), ("model", estimator)])


def evaluate_baselines_cv(
    df: pd.DataFrame,
    *,
    baseline_names: tuple[str, ...] = REQUIRED_BASELINES,
    split_mode: str = "paper_grouped",
    n_splits: int = 5,
    seed: int = 0,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Evaluate baseline models across folds with strict fold-isolated fitting."""
    cfg = load_modeling_features_config(config_path)
    target_col = cfg.target_column
    assert_training_rows_approved(df)
    work_df = df[df[target_col].notna()].reset_index(drop=True)
    y = work_df[target_col].to_numpy(dtype=float)
    paper_ids = work_df["paper_id"].to_numpy()

    if split_mode == "paper_grouped":
        split_iter = list(
            grouped_splits(work_df, y, paper_ids, n_splits=n_splits, seed=seed)
        )
    elif split_mode == "lab_grouped":
        lab_ids = work_df["lab_group"].to_numpy()
        split_iter = list(
            grouped_splits(work_df, y, lab_ids, n_splits=n_splits, seed=seed)
        )
        for tr, te in split_iter:
            assert_no_leak(tr, te, paper_ids)
    elif split_mode == "random":
        split_iter = list(
            random_comparison_splits(len(work_df), n_splits=n_splits, seed=seed)
        )
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    results: dict[str, Any] = {}
    for name in baseline_names:
        oof_preds = np.full(len(work_df), np.nan, dtype=float)
        fold_metrics: list[dict[str, float]] = []

        for fold_idx, (tr_idx, te_idx) in enumerate(split_iter):
            if split_mode != "random":
                assert_no_leak(tr_idx, te_idx, paper_ids)

            model = build_baseline(
                name,
                seed=seed,
                df_template=work_df.iloc[tr_idx],
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            X_tr = work_df.iloc[tr_idx]
            y_tr = y[tr_idx]
            X_te = work_df.iloc[te_idx]
            y_te = y[te_idx]

            model.fit(X_tr, y_tr)
            preds = np.asarray(model.predict(X_te), dtype=float)
            oof_preds[te_idx] = preds

            fm = compute_regression_metrics(y_te, preds)
            fm["fold"] = float(fold_idx)
            fold_metrics.append(fm)

        overall = compute_regression_metrics(y, oof_preds)
        results[name] = {
            "split_mode": split_mode,
            "seed": seed,
            "overall": overall,
            "fold_metrics": fold_metrics,
            "fold_rmse_mean": float(np.nanmean([f["rmse_log10"] for f in fold_metrics])),
            "fold_rmse_std": float(np.nanstd([f["rmse_log10"] for f in fold_metrics])),
            "oof_predictions": oof_preds,
            "y_true": y,
            "paper_ids": paper_ids,
        }
    return results
