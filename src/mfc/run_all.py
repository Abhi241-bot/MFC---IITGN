"""Cross-study validation runner for baselines and physics models (Phase 6)."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

from mfc.baselines import REQUIRED_BASELINES, build_baseline
from mfc.metrics import (
    bootstrap_gap_ci,
    compute_regression_metrics,
    generalization_gap,
    per_paper_error_summary,
)
from mfc.physics_model import ModelVariant
from mfc.schema import assert_training_rows_approved
from mfc.splits import (
    assert_no_leak,
    lab_grouped_splits,
    paper_grouped_splits,
    random_comparison_splits,
    save_split_assignments,
)
from mfc.train import get_git_commit_hash, train_ensemble_on_fold

DEFAULT_DATASET_PATH = Path("data/interim/dataset_v1.parquet")
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
DEFAULT_OUTPUT_DIR = Path("results")

PHYSICS_MODELS: tuple[ModelVariant, ...] = (
    "plain_mlp",
    "soft_constraint",
    "gray_box",
    "gray_box_residual",
)
ALL_MODELS: tuple[str, ...] = (*REQUIRED_BASELINES, *PHYSICS_MODELS)

RESULTS_TABLE_COLUMNS: list[str] = [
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

PER_PAPER_COLUMNS: list[str] = [
    "model",
    "split_mode",
    "paper_id",
    "n_rows",
    "rmse_log10",
    "mae_log10",
    "bias_log10",
]


def _load_dataset(
    df: pd.DataFrame | None,
    dataset_path: Path | None,
) -> tuple[pd.DataFrame, Path | None]:
    """Load dataset from disk when `df` is not provided directly."""
    if df is not None:
        return df.copy(), dataset_path
    resolved = dataset_path if dataset_path is not None else DEFAULT_DATASET_PATH
    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{resolved}'. Provide a valid parquet/csv dataset path."
        )
    if resolved.suffix.lower() == ".csv":
        return pd.read_csv(resolved), resolved
    return pd.read_parquet(resolved), resolved


def _prepare_effective_config(
    config_path: Path,
    output_dir: Path,
    *,
    n_splits: int,
    n_ensemble: int | None,
    max_epochs: int | None,
) -> tuple[dict[str, Any], Path]:
    """Load YAML config, apply runtime overrides, and snapshot `config_used.yaml`."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at '{config_path}'.")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    modeling_cfg = cfg.setdefault("modeling", {})
    modeling_cfg["n_splits"] = int(n_splits)
    if n_ensemble is not None:
        modeling_cfg["n_ensemble_seeds"] = int(n_ensemble)
    if max_epochs is not None:
        training_cfg = modeling_cfg.setdefault("training", {})
        training_cfg["max_epochs"] = int(max_epochs)

    output_dir.mkdir(parents=True, exist_ok=True)
    effective_path = output_dir / "config_used.yaml"
    effective_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg, effective_path


def _check_lab_grouped_feasibility(work_df: pd.DataFrame, n_splits: int) -> str | None:
    """Return skip reason if lab-grouped CV cannot run cleanly, else None."""
    if "lab_group" not in work_df.columns:
        return "Column 'lab_group' is missing from dataset."
    if work_df["lab_group"].isna().any():
        return "Column 'lab_group' contains missing values."
    empty_labs = work_df["lab_group"].astype(str).str.strip().eq("").any()
    if empty_labs:
        return "Column 'lab_group' contains empty string values."
    n_labs = int(work_df["lab_group"].nunique())
    if n_labs < n_splits:
        return f"Only {n_labs} distinct lab_group values (< n_splits={n_splits})."
    return None


def _build_splits_for_mode(
    work_df: pd.DataFrame,
    *,
    target_col: str,
    split_mode: str,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build fold index pairs for one split mode and seed with leakage checks."""
    paper_ids = work_df["paper_id"].to_numpy()
    if split_mode == "paper_grouped":
        splits = list(
            paper_grouped_splits(work_df, target_col=target_col, n_splits=n_splits, seed=seed)
        )
        for tr_idx, te_idx in splits:
            assert_no_leak(tr_idx, te_idx, paper_ids)
        return splits

    if split_mode == "lab_grouped":
        lab_ids = work_df["lab_group"].to_numpy()
        splits = list(
            lab_grouped_splits(work_df, target_col=target_col, n_splits=n_splits, seed=seed)
        )
        for tr_idx, te_idx in splits:
            assert_no_leak(tr_idx, te_idx, lab_ids)
            assert_no_leak(tr_idx, te_idx, paper_ids)
        return splits

    if split_mode == "random":
        # Strictly for measuring random-vs-grouped generalization gap Delta E
        return list(random_comparison_splits(len(work_df), n_splits=n_splits, seed=seed))

    raise ValueError(f"Unsupported split_mode: {split_mode!r}")


def _evaluate_model_seed(
    work_df: pd.DataFrame,
    y: np.ndarray,
    *,
    model_name: str,
    split_list: list[tuple[np.ndarray, np.ndarray]],
    split_mode: str,
    seed: int,
    include_diagnostic: bool,
    config_path: Path,
    n_ensemble: int | None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate one model across all folds for a given split list and seed."""
    oof_preds = np.full(len(work_df), np.nan, dtype=float)
    paper_ids = work_df["paper_id"].to_numpy()

    for fold_idx, (tr_idx, te_idx) in enumerate(split_list):
        if split_mode != "random":
            assert_no_leak(tr_idx, te_idx, paper_ids)
        if split_mode == "lab_grouped":
            assert_no_leak(tr_idx, te_idx, work_df["lab_group"].to_numpy())

        train_df = work_df.iloc[tr_idx].reset_index(drop=True)
        test_df = work_df.iloc[te_idx].reset_index(drop=True)

        if model_name in REQUIRED_BASELINES:
            estimator = build_baseline(
                model_name,
                seed=seed,
                df_template=train_df,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            estimator.fit(train_df, y[tr_idx])
            preds = np.asarray(estimator.predict(test_df), dtype=float)
        elif model_name in PHYSICS_MODELS:
            variant: ModelVariant = model_name  # type: ignore[assignment]
            ens = train_ensemble_on_fold(
                train_df,
                test_df,
                variant=variant,
                base_seed=seed * 1000 + fold_idx * 10,
                n_ensemble=n_ensemble,
                tune_inner_cv=False,
                include_diagnostic=include_diagnostic,
                config_path=config_path,
            )
            preds = np.asarray(ens["pred_mean"], dtype=float)
        else:
            raise ValueError(f"Unknown model {model_name!r}. Valid models: {ALL_MODELS}")

        oof_preds[te_idx] = preds

    overall = compute_regression_metrics(y, oof_preds)
    return oof_preds, overall


def _safe_mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute finite mean and sample std without empty-slice warnings."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    mean_val = float(np.mean(finite))
    std_val = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    return mean_val, std_val


def _safe_nanmean_rows(oof_stack: np.ndarray) -> np.ndarray:
    """Average OOF predictions across seeds while keeping all-NaN entries as NaN."""
    valid_counts = np.sum(np.isfinite(oof_stack), axis=0)
    out = np.full(oof_stack.shape[1], np.nan, dtype=float)
    mask = valid_counts > 0
    if mask.any():
        out[mask] = np.nanmean(oof_stack[:, mask], axis=0)
    return out


def _compute_gap_metrics(
    grouped_oofs: list[np.ndarray],
    random_oofs: list[np.ndarray],
    *,
    y: np.ndarray,
    paper_ids: np.ndarray,
    grouped_rmse_mean: float,
    random_rmse_mean: float,
    grouped_mae_mean: float,
    random_mae_mean: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Compute Delta E and paper-cluster bootstrap CIs for RMSE and MAE in log10 space."""
    g_err_all = np.concatenate([oof - y for oof in grouped_oofs])
    r_err_all = np.concatenate([oof - y for oof in random_oofs])
    g_pids_all = np.concatenate([paper_ids for _ in grouped_oofs])
    r_pids_all = np.concatenate([paper_ids for _ in random_oofs])

    rmse_pt, rmse_lo, rmse_hi = bootstrap_gap_ci(
        g_err_all,
        g_pids_all,
        r_err_all,
        r_pids_all,
        n_bootstrap=n_bootstrap,
        seed=seed,
        stat="rmse",
    )
    mae_pt, mae_lo, mae_hi = bootstrap_gap_ci(
        g_err_all,
        g_pids_all,
        r_err_all,
        r_pids_all,
        n_bootstrap=n_bootstrap,
        seed=seed,
        stat="mae",
    )

    return {
        "rmse_log10": {
            "delta_e": rmse_pt,
            "seed_mean_delta_e": generalization_gap(grouped_rmse_mean, random_rmse_mean),
            "ci_low": rmse_lo,
            "ci_high": rmse_hi,
        },
        "mae_log10": {
            "delta_e": mae_pt,
            "seed_mean_delta_e": generalization_gap(grouped_mae_mean, random_mae_mean),
            "ci_low": mae_lo,
            "ci_high": mae_hi,
        },
    }


def _get_pyplot() -> Any:
    """Configure non-interactive Agg backend and return `matplotlib.pyplot`."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _plot_rmse_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Save grouped bar chart comparing log10 RMSE across models and split modes."""
    plt = _get_pyplot()
    models = list(dict.fromkeys(results_df["model"].tolist()))
    split_modes = list(dict.fromkeys(results_df["split_mode"].tolist()))
    mode_labels = {
        "paper_grouped": "paper_grouped",
        "lab_grouped": "lab_grouped",
        "random": "random (comparison only)",
    }

    fig, ax = plt.subplots(figsize=(max(8.0, 1.1 * len(models)), 5.0))
    x = np.arange(len(models), dtype=float)
    n_modes = max(1, len(split_modes))
    width = 0.78 / n_modes

    for m_idx, mode in enumerate(split_modes):
        sub = results_df[results_df["split_mode"] == mode].set_index("model")
        means = [
            float(sub.loc[m, "rmse_log10_mean"]) if m in sub.index else float("nan") for m in models
        ]
        stds = [
            float(sub.loc[m, "rmse_log10_std"]) if m in sub.index else float("nan") for m in models
        ]
        offsets = x + (m_idx - (n_modes - 1) / 2.0) * width
        valid_pos = [i for i, val in enumerate(means) if np.isfinite(val)]
        if valid_pos:
            y_vals = [means[i] for i in valid_pos]
            y_errs = [stds[i] if np.isfinite(stds[i]) else 0.0 for i in valid_pos]
            ax.bar(
                offsets[valid_pos],
                y_vals,
                width=width * 0.92,
                yerr=y_errs,
                capsize=3,
                label=mode_labels.get(mode, mode),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("RMSE (log10 mW/m^2 anode)")
    ax.set_title("Cross-Study Validation RMSE Comparison")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_generalization_gap(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Save generalization gap Delta E plot with paper-cluster 95% bootstrap CIs."""
    plt = _get_pyplot()
    grouped_df = results_df[results_df["split_mode"] != "random"].copy()
    models = list(dict.fromkeys(grouped_df["model"].tolist()))
    split_modes = list(dict.fromkeys(grouped_df["split_mode"].tolist()))

    fig, ax = plt.subplots(figsize=(max(8.0, 1.0 * len(models)), 5.0))
    x = np.arange(len(models), dtype=float)
    n_modes = max(1, len(split_modes))
    step = 0.25 if n_modes > 1 else 0.0

    for m_idx, mode in enumerate(split_modes):
        sub = grouped_df[grouped_df["split_mode"] == mode].set_index("model")
        offsets = x + (m_idx - (n_modes - 1) / 2.0) * step
        xs: list[float] = []
        ys: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for idx, model in enumerate(models):
            if model not in sub.index:
                continue
            val = float(sub.loc[model, "delta_e_rmse"])
            lo = float(sub.loc[model, "delta_e_ci_low"])
            hi = float(sub.loc[model, "delta_e_ci_high"])
            if np.isfinite(val) and np.isfinite(lo) and np.isfinite(hi):
                xs.append(float(offsets[idx]))
                ys.append(val)
                lows.append(max(0.0, val - lo))
                highs.append(max(0.0, hi - val))
        if xs:
            ax.errorbar(
                xs,
                ys,
                yerr=[lows, highs],
                fmt="o",
                capsize=4,
                label=f"{mode} vs random",
            )

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Generalization Gap Delta E (RMSE log10)")
    ax.set_title("Generalization Gap (E_grouped - E_random) with 95% Paper Bootstrap CIs")
    if split_modes:
        ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy/Path types and replace non-finite floats with None."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def run_cross_study_validation(
    df: pd.DataFrame | None = None,
    *,
    dataset_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    n_seeds: int = 5,
    n_splits: int = 5,
    n_ensemble: int | None = None,
    models: tuple[str, ...] | None = None,
    include_diagnostic: bool = False,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    """Run multi-seed cross-study validation across random, paper-grouped, and lab-grouped CV."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}.")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    raw_df, resolved_dataset_path = _load_dataset(df, dataset_path)
    cfg, effective_config_path = _prepare_effective_config(
        config_path,
        output_dir,
        n_splits=n_splits,
        n_ensemble=n_ensemble,
        max_epochs=max_epochs,
    )

    modeling_cfg = cfg["modeling"]
    target_col = str(modeling_cfg["target_column"])
    base_seed = int(cfg.get("project", {}).get("seed", 42))
    n_bootstrap = int(modeling_cfg.get("bootstrap_resamples", 500))
    effective_n_ensemble = (
        int(n_ensemble) if n_ensemble is not None else int(modeling_cfg["n_ensemble_seeds"])
    )

    if target_col not in raw_df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataset.")
    if "paper_id" not in raw_df.columns:
        raise KeyError("Dataset must contain 'paper_id'.")
    assert_training_rows_approved(raw_df)

    work_df = raw_df[raw_df[target_col].notna()].reset_index(drop=True)
    if work_df.empty:
        raise ValueError(f"No non-null rows available for target '{target_col}'.")

    selected_models = ALL_MODELS if models is None else tuple(models)
    invalid_models = [m for m in selected_models if m not in ALL_MODELS]
    if invalid_models:
        raise ValueError(f"Unknown model(s): {invalid_models}. Valid: {ALL_MODELS}")

    seeds = [base_seed + i for i in range(n_seeds)]
    lab_skipped_reason = _check_lab_grouped_feasibility(work_df, n_splits=n_splits)

    split_modes: list[str] = ["paper_grouped"]
    if lab_skipped_reason is None:
        split_modes.append("lab_grouped")
    split_modes.append("random")

    splits_dir = output_dir / "splits"
    splits_cache: dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for mode in split_modes:
        for seed in seeds:
            split_list = _build_splits_for_mode(
                work_df,
                target_col=target_col,
                split_mode=mode,
                n_splits=n_splits,
                seed=seed,
            )
            save_split_assignments(
                split_list,
                work_df,
                splits_dir / f"{mode}_seed_{seed}.csv",
                split_kind=mode,
                seed=seed,
            )
            splits_cache[(mode, seed)] = split_list

    y = work_df[target_col].to_numpy(dtype=float)
    paper_ids = work_df["paper_id"].to_numpy()

    model_summaries: dict[str, dict[str, Any]] = {}
    oof_store: dict[tuple[str, str], list[np.ndarray]] = {}
    per_paper_frames: list[pd.DataFrame] = []

    for model_name in selected_models:
        model_summaries[model_name] = {}
        for mode in split_modes:
            seed_oofs: list[np.ndarray] = []
            seed_overall: list[dict[str, float]] = []
            for seed in seeds:
                oof_preds, overall = _evaluate_model_seed(
                    work_df,
                    y,
                    model_name=model_name,
                    split_list=splits_cache[(mode, seed)],
                    split_mode=mode,
                    seed=seed,
                    include_diagnostic=include_diagnostic,
                    config_path=effective_config_path,
                    n_ensemble=effective_n_ensemble,
                )
                seed_oofs.append(oof_preds)
                seed_overall.append({"seed": float(seed), **overall})

            oof_store[(model_name, mode)] = seed_oofs
            rmse_mean, rmse_std = _safe_mean_std([m["rmse_log10"] for m in seed_overall])
            mae_mean, mae_std = _safe_mean_std([m["mae_log10"] for m in seed_overall])
            r2_mean, _ = _safe_mean_std([m["r2_log10"] for m in seed_overall])
            rmse_orig_mean, _ = _safe_mean_std([m["rmse_orig"] for m in seed_overall])
            mae_orig_mean, _ = _safe_mean_std([m["mae_orig"] for m in seed_overall])
            n_eval_mean, _ = _safe_mean_std([float(m["n_eval"]) for m in seed_overall])

            model_summaries[model_name][mode] = {
                "is_comparison_only": mode == "random",
                "rmse_log10_mean": rmse_mean,
                "rmse_log10_std": rmse_std,
                "mae_log10_mean": mae_mean,
                "mae_log10_std": mae_std,
                "r2_log10_mean": r2_mean,
                "rmse_orig_mean": rmse_orig_mean,
                "mae_orig_mean": mae_orig_mean,
                "n_eval_mean": n_eval_mean,
                "per_seed_overall": seed_overall,
            }

            mean_oof = _safe_nanmean_rows(np.vstack(seed_oofs))
            pp_df = per_paper_error_summary(y, mean_oof, paper_ids)
            if not pp_df.empty:
                pp_df.insert(0, "split_mode", mode)
                pp_df.insert(0, "model", model_name)
                per_paper_frames.append(pp_df)

    gaps_summary: dict[str, dict[str, Any]] = {}
    grouped_modes = [m for m in split_modes if m != "random"]
    for model_name in selected_models:
        gaps_summary[model_name] = {}
        random_oofs = oof_store[(model_name, "random")]
        rand_stats = model_summaries[model_name]["random"]
        for g_mode in grouped_modes:
            g_stats = model_summaries[model_name][g_mode]
            gap_key = f"{g_mode}_vs_random"
            gaps_summary[model_name][gap_key] = _compute_gap_metrics(
                oof_store[(model_name, g_mode)],
                random_oofs,
                y=y,
                paper_ids=paper_ids,
                grouped_rmse_mean=g_stats["rmse_log10_mean"],
                random_rmse_mean=rand_stats["rmse_log10_mean"],
                grouped_mae_mean=g_stats["mae_log10_mean"],
                random_mae_mean=rand_stats["mae_log10_mean"],
                n_bootstrap=n_bootstrap,
                seed=base_seed,
            )

    table_rows: list[dict[str, Any]] = []
    for model_name in selected_models:
        for mode in split_modes:
            stats = model_summaries[model_name][mode]
            if mode == "random":
                de_rmse = float("nan")
                de_lo = float("nan")
                de_hi = float("nan")
            else:
                rmse_gap = gaps_summary[model_name][f"{mode}_vs_random"]["rmse_log10"]
                de_rmse = rmse_gap["delta_e"]
                de_lo = rmse_gap["ci_low"]
                de_hi = rmse_gap["ci_high"]

            table_rows.append(
                {
                    "model": model_name,
                    "split_mode": mode,
                    "rmse_log10_mean": stats["rmse_log10_mean"],
                    "rmse_log10_std": stats["rmse_log10_std"],
                    "mae_log10_mean": stats["mae_log10_mean"],
                    "r2_log10_mean": stats["r2_log10_mean"],
                    "rmse_orig_mean": stats["rmse_orig_mean"],
                    "delta_e_rmse": de_rmse,
                    "delta_e_ci_low": de_lo,
                    "delta_e_ci_high": de_hi,
                }
            )

    results_df = pd.DataFrame(table_rows, columns=RESULTS_TABLE_COLUMNS)
    results_table_path = output_dir / "results_table.csv"
    results_df.to_csv(results_table_path, index=False)

    per_paper_df = (
        pd.concat(per_paper_frames, ignore_index=True)
        if per_paper_frames
        else pd.DataFrame(columns=PER_PAPER_COLUMNS)
    )
    per_paper_path = output_dir / "per_paper_errors.csv"
    per_paper_df.to_csv(per_paper_path, index=False)

    rmse_plot_path = _plot_rmse_comparison(results_df, output_dir / "rmse_comparison.png")
    gap_plot_path = _plot_generalization_gap(results_df, output_dir / "generalization_gap.png")

    summary_payload: dict[str, Any] = {
        "git_commit": get_git_commit_hash(),
        "dataset_path": str(resolved_dataset_path) if resolved_dataset_path is not None else None,
        "target_column": target_col,
        "n_rows": int(len(work_df)),
        "n_papers": int(work_df["paper_id"].nunique()),
        "n_labs": (
            int(work_df["lab_group"].dropna().nunique()) if "lab_group" in work_df.columns else 0
        ),
        "seeds": seeds,
        "n_splits": int(n_splits),
        "n_ensemble": effective_n_ensemble,
        "include_diagnostic": bool(include_diagnostic),
        "split_modes_run": split_modes,
        "lab_grouped_skipped_reason": lab_skipped_reason,
        "random_split_purpose": (
            "Comparison split ONLY for measuring generalization gap "
            "Delta E = E_grouped - E_random."
        ),
        "models": model_summaries,
        "generalization_gaps": gaps_summary,
        "artifacts": {
            "config_used": str(effective_config_path),
            "results_table": str(results_table_path),
            "per_paper_errors": str(per_paper_path),
            "rmse_comparison_plot": str(rmse_plot_path),
            "generalization_gap_plot": str(gap_plot_path),
            "splits_dir": str(splits_dir),
        },
    }

    summary_path = output_dir / "summary_metrics.json"
    summary_path.write_text(
        json.dumps(_sanitize_json(summary_payload), indent=2),
        encoding="utf-8",
    )
    return summary_payload


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for cross-study validation."""
    parser = argparse.ArgumentParser(
        description="Run cross-study validation for MFC baselines and physics-constrained models."
    )
    parser.add_argument(
        "dataset_path",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to harmonized dataset (.parquet or .csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where tables, plots, splits, and JSON summaries are saved.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--n-seeds", type=int, default=5, help="Number of repeated CV seeds.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of CV folds.")
    parser.add_argument(
        "--n-ensemble",
        type=int,
        default=None,
        help="Override number of ensemble members for neural models.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model names to evaluate.",
    )
    parser.add_argument(
        "--include-diagnostic",
        action="store_true",
        help="Include Task B diagnostic features (OCV / R_area) as inputs.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override maximum training epochs for neural models.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `python -m mfc.run_all`."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    run_cross_study_validation(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        config_path=args.config,
        n_seeds=args.n_seeds,
        n_splits=args.n_splits,
        n_ensemble=args.n_ensemble,
        models=tuple(args.models) if args.models is not None else None,
        include_diagnostic=args.include_diagnostic,
        max_epochs=args.max_epochs,
    )


if __name__ == "__main__":
    main()
