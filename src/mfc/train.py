"""Fold-isolated training, grouped inner-CV tuning, and ensemble orchestration (Phases 5-6)."""

from __future__ import annotations

import copy
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from mfc.baselines import build_preprocessor
from mfc.metrics import compute_regression_metrics
from mfc.physics_model import ModelVariant, build_physics_model, compute_masked_physics_loss
from mfc.splits import assert_no_leak, grouped_splits

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and loss weights loaded from YAML."""

    target_column: str
    ocv_range: tuple[float, float]
    w_ocv: float
    w_r: float
    w_consistency: float
    w_residual_l2: float
    hidden_dim: int
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    inner_n_splits: int
    early_stopping_n_splits: int
    n_ensemble_seeds: int
    tuning_grid: dict[str, list[Any]]


def load_training_config(config_path: Path = DEFAULT_CONFIG_PATH) -> TrainingConfig:
    """Load training hyperparameters from YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m = cfg["modeling"]
    lw = m["loss_weights"]
    tr = m["training"]
    return TrainingConfig(
        target_column=str(m["target_column"]),
        ocv_range=(float(m["ocv_range_v"][0]), float(m["ocv_range_v"][1])),
        w_ocv=float(lw["ocv"]),
        w_r=float(lw["r_area"]),
        w_consistency=float(lw["consistency"]),
        w_residual_l2=float(lw["residual_l2"]),
        hidden_dim=int(tr["hidden_dim"]),
        dropout=float(tr["dropout"]),
        learning_rate=float(tr["learning_rate"]),
        weight_decay=float(tr["weight_decay"]),
        batch_size=int(tr["batch_size"]),
        max_epochs=int(tr["max_epochs"]),
        patience=int(tr["patience"]),
        inner_n_splits=int(tr["inner_n_splits"]),
        early_stopping_n_splits=int(tr["early_stopping_n_splits"]),
        n_ensemble_seeds=int(m["n_ensemble_seeds"]),
        tuning_grid=dict(tr.get("tuning_grid", {})),
    )


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_git_commit_hash() -> str:
    """Return current HEAD commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _extract_physics_targets(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    ocv = (
        df["ocv_v"].to_numpy(dtype=float)
        if "ocv_v" in df.columns
        else np.full(n, np.nan, dtype=float)
    )
    ocv_mask = np.isfinite(ocv)
    ocv_safe = np.where(ocv_mask, ocv, 0.0)

    if "log_R_area_ohm_m2" in df.columns:
        log_r = df["log_R_area_ohm_m2"].to_numpy(dtype=float)
    elif "R_area_ohm_m2" in df.columns:
        r_raw = df["R_area_ohm_m2"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_r = np.where(r_raw > 0, np.log(r_raw), np.nan)
    else:
        log_r = np.full(n, np.nan, dtype=float)

    r_mask = np.isfinite(log_r)
    log_r_safe = np.where(r_mask, log_r, 0.0)
    return ocv_safe, ocv_mask, log_r_safe, r_mask


def fit_single_physics_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    *,
    variant: ModelVariant = "gray_box",
    seed: int = 0,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit preprocessor and physics-constrained NN strictly on train_df with early stopping."""
    set_seed(seed)
    cfg = load_training_config(config_path)
    ov = overrides or {}
    hidden_dim = int(ov.get("hidden_dim", cfg.hidden_dim))
    dropout = float(ov.get("dropout", cfg.dropout))
    lr = float(ov.get("learning_rate", cfg.learning_rate))
    w_ocv = float(ov.get("w_ocv", cfg.w_ocv))
    w_r = float(ov.get("w_r", cfg.w_r))
    max_epochs = int(ov.get("max_epochs", cfg.max_epochs))
    patience = int(ov.get("patience", cfg.patience))

    preprocessor = build_preprocessor(
        train_df, include_diagnostic=include_diagnostic, config_path=config_path
    )
    X_tr = np.asarray(preprocessor.fit_transform(train_df), dtype=np.float32)
    y_tr = train_df[cfg.target_column].to_numpy(dtype=np.float32)
    ocv_tr, ocv_m_tr, logr_tr, r_m_tr = _extract_physics_targets(train_df)

    model = build_physics_model(
        variant,
        d_in=X_tr.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        ocv_range=cfg.ocv_range,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)

    dataset = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(ocv_tr.astype(np.float32)),
        torch.from_numpy(ocv_m_tr.astype(bool)),
        torch.from_numpy(logr_tr.astype(np.float32)),
        torch.from_numpy(r_m_tr.astype(bool)),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=min(cfg.batch_size, len(dataset)), shuffle=True, generator=generator
    )

    has_val = val_df is not None and len(val_df) > 0
    if has_val and val_df is not None:
        X_val_t = torch.from_numpy(
            np.asarray(preprocessor.transform(val_df), dtype=np.float32)
        )
        y_val_t = torch.from_numpy(val_df[cfg.target_column].to_numpy(dtype=np.float32))
        ocv_val, ocv_m_val, logr_val, r_m_val = _extract_physics_targets(val_df)
        ocv_val_t = torch.from_numpy(ocv_val.astype(np.float32))
        ocv_m_val_t = torch.from_numpy(ocv_m_val.astype(bool))
        logr_val_t = torch.from_numpy(logr_val.astype(np.float32))
        r_m_val_t = torch.from_numpy(r_m_val.astype(bool))

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(max_epochs):
        model.train()
        epoch_losses: list[float] = []
        for bx, by, bocv, bocv_m, blogr, br_m in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss, _ = compute_masked_physics_loss(
                preds,
                by,
                ocv_target=bocv,
                ocv_mask=bocv_m,
                log_r_target=blogr,
                log_r_mask=br_m,
                w_ocv=w_ocv,
                w_r=w_r,
                w_consistency=cfg.w_consistency,
                w_residual_l2=cfg.w_residual_l2,
            )
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().item()))

        train_loss = float(np.mean(epoch_losses))
        val_loss = train_loss
        if has_val:
            model.eval()
            with torch.no_grad():
                v_preds = model(X_val_t)
                v_loss, _ = compute_masked_physics_loss(
                    v_preds,
                    y_val_t,
                    ocv_target=ocv_val_t,
                    ocv_mask=ocv_m_val_t,
                    log_r_target=logr_val_t,
                    log_r_mask=r_m_val_t,
                    w_ocv=w_ocv,
                    w_r=w_r,
                    w_consistency=cfg.w_consistency,
                    w_residual_l2=cfg.w_residual_l2,
                )
                val_loss = float(v_loss.item())

        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if has_val and no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "preprocessor": preprocessor,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "history": history,
    }


def predict_physics_bundle(
    bundle: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Run inference using a fitted preprocessor + model bundle."""
    X = np.asarray(bundle["preprocessor"].transform(df), dtype=np.float32)
    model: torch.nn.Module = bundle["model"]
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(X))
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


def grouped_early_stopping_split(
    df: pd.DataFrame, cfg: TrainingConfig, *, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Split df by `paper_id` into (fit, early-stopping) parts; no paper is in both.

    Returns `(df, None)` when fewer than two papers are available (no early stopping).
    """
    unique_papers = df["paper_id"].nunique()
    if unique_papers < 2:
        return df, None
    y = df[cfg.target_column].to_numpy(dtype=float)
    groups = df["paper_id"].to_numpy()
    fit_idx, es_idx = next(
        grouped_splits(
            df,
            y,
            groups,
            n_splits=min(cfg.early_stopping_n_splits, unique_papers),
            seed=seed,
        )
    )
    assert_no_leak(fit_idx, es_idx, groups)
    return df.iloc[fit_idx], df.iloc[es_idx]


def tune_physics_hyperparams(
    train_df: pd.DataFrame,
    *,
    variant: ModelVariant = "gray_box",
    seed: int = 0,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Tune hyperparameters strictly on grouped inner CV inside train_df.

    In each inner fold, early stopping uses a separate paper-grouped split of the inner
    training part, so the inner validation fold is used only to score candidates.
    """
    cfg = load_training_config(config_path)
    unique_papers = train_df["paper_id"].nunique()
    n_inner = min(cfg.inner_n_splits, unique_papers)
    if n_inner < 2:
        return {}

    grid = cfg.tuning_grid
    hidden_opts = grid.get("hidden_dim", [cfg.hidden_dim])
    lr_opts = grid.get("learning_rate", [cfg.learning_rate])
    w_ocv_opts = grid.get("w_ocv", [cfg.w_ocv])

    candidates = [
        {"hidden_dim": h, "learning_rate": lr, "w_ocv": w}
        for h in hidden_opts
        for lr in lr_opts
        for w in w_ocv_opts
    ]
    if len(candidates) <= 1:
        return candidates[0] if candidates else {}

    y_tr = train_df[cfg.target_column].to_numpy(dtype=float)
    groups = train_df["paper_id"].to_numpy()
    inner_splits = list(grouped_splits(train_df, y_tr, groups, n_splits=n_inner, seed=seed))

    best_params: dict[str, Any] = candidates[0]
    best_rmse = float("inf")
    for cand in candidates:
        fold_rmses = []
        for in_tr, in_va in inner_splits:
            assert_no_leak(in_tr, in_va, groups)
            inner_train = train_df.iloc[in_tr]
            fit_df, es_df = grouped_early_stopping_split(inner_train, cfg, seed=seed)
            if es_df is not None:
                assert not set(es_df["paper_id"]) & set(train_df.iloc[in_va]["paper_id"])
            bundle = fit_single_physics_model(
                fit_df,
                es_df,
                variant=variant,
                seed=seed,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
                overrides=cand,
            )
            preds = predict_physics_bundle(bundle, train_df.iloc[in_va])["log10_pmax_mw_m2"]
            metrics = compute_regression_metrics(y_tr[in_va], preds)
            fold_rmses.append(metrics["rmse_log10"])
        mean_rmse = float(np.nanmean(fold_rmses))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_params = cand
    return best_params


def train_ensemble_on_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    variant: ModelVariant = "gray_box",
    base_seed: int = 0,
    n_ensemble: int | None = None,
    tune_inner_cv: bool = False,
    include_diagnostic: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Train a deep ensemble strictly inside train_df with grouped early stopping."""
    cfg = load_training_config(config_path)
    n_members = n_ensemble if n_ensemble is not None else cfg.n_ensemble_seeds

    best_overrides: dict[str, Any] = {}
    if tune_inner_cv:
        best_overrides = tune_physics_hyperparams(
            train_df,
            variant=variant,
            seed=base_seed,
            include_diagnostic=include_diagnostic,
            config_path=config_path,
        )

    # Grouped inner validation split for early stopping (never touch test_df!)
    fit_df, val_df = grouped_early_stopping_split(train_df, cfg, seed=base_seed)

    member_preds: list[np.ndarray] = []
    member_ocv: list[np.ndarray] = []
    member_log_r: list[np.ndarray] = []
    bundles: list[dict[str, Any]] = []

    for m_idx in range(n_members):
        m_seed = base_seed + m_idx * 101
        bundle = fit_single_physics_model(
            fit_df,
            val_df,
            variant=variant,
            seed=m_seed,
            include_diagnostic=include_diagnostic,
            config_path=config_path,
            overrides=best_overrides,
        )
        out = predict_physics_bundle(bundle, test_df)
        member_preds.append(out["log10_pmax_mw_m2"])
        if "ocv_v" in out:
            member_ocv.append(out["ocv_v"])
        if "log_r_area" in out:
            member_log_r.append(out["log_r_area"])
        bundles.append(bundle)

    pred_matrix = np.vstack(member_preds)
    pred_mean = np.mean(pred_matrix, axis=0)
    pred_std = np.std(pred_matrix, axis=0, ddof=1) if n_members > 1 else np.zeros_like(pred_mean)

    result: dict[str, Any] = {
        "variant": variant,
        "base_seed": base_seed,
        "n_ensemble": n_members,
        "best_overrides": best_overrides,
        "pred_mean": pred_mean,
        "pred_std": pred_std,
        "member_predictions": pred_matrix,
        "bundles": bundles,
    }
    if member_ocv:
        result["ocv_mean"] = np.mean(np.vstack(member_ocv), axis=0)
    if member_log_r:
        result["log_r_mean"] = np.mean(np.vstack(member_log_r), axis=0)
    return result


def save_run_metadata(
    output_dir: Path,
    *,
    config_path: Path,
    seed: int,
    metrics: dict[str, Any],
) -> None:
    """Save config snapshot, git commit hash, seed, and metrics JSON for reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_used.yaml").write_text(
        config_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    payload = {
        "git_commit": get_git_commit_hash(),
        "seed": seed,
        "metrics": metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_training(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """CLI/programmatic wrapper; delegates full multi-seed validation to `mfc.run_all`."""
    from mfc.run_all import run_cross_study_validation

    run_cross_study_validation(config_path=config_path)
