"""Grouped cross-validation splits with strict anti-leakage assertions (Phase 4)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold


def assert_no_leak(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
) -> None:
    """Assert zero index overlap and zero group overlap between train and test."""
    idx_overlap = set(np.asarray(train_idx).tolist()) & set(np.asarray(test_idx).tolist())
    if idx_overlap:
        raise AssertionError(f"Sample index leakage detected: {sorted(idx_overlap)[:5]}")
    grp_arr = np.asarray(groups)
    overlap = set(grp_arr[train_idx].tolist()) & set(grp_arr[test_idx].tolist())
    if overlap:
        raise AssertionError(f"Group leakage detected: {sorted(overlap)[:5]}")


def grouped_splits(
    features: np.ndarray | pd.DataFrame,
    targets: np.ndarray | pd.Series,
    groups: np.ndarray | pd.Series,
    n_splits: int = 5,
    strata: np.ndarray | pd.Series | None = None,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield paper- or lab-grouped train/test split indices with leakage assertions."""
    grp_arr = np.asarray(groups)
    if pd.isna(grp_arr).any():
        raise ValueError("Group labels contain missing/NaN values; cannot guarantee no leakage.")
    unique_groups = np.unique(grp_arr)
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} grouped folds with only {len(unique_groups)} unique groups."
        )

    if strata is not None:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        it = cv.split(features, np.asarray(strata), grp_arr)
        for tr, te in it:
            assert_no_leak(tr, te, grp_arr)
            yield tr, te
        return

    # Deterministically shuffle group order via seed, then apply GroupKFold
    rng = np.random.default_rng(seed)
    shuffled_unique = rng.permutation(unique_groups)
    rank_map = {grp: i for i, grp in enumerate(shuffled_unique.tolist())}
    order = np.argsort([rank_map[g] for g in grp_arr], kind="stable")

    cv = GroupKFold(n_splits=n_splits)
    x_ord = (
        features.iloc[order]
        if isinstance(features, pd.DataFrame)
        else np.asarray(features)[order]
    )
    y_ord = np.asarray(targets)[order]
    g_ord = grp_arr[order]
    for tr_ord, te_ord in cv.split(x_ord, y_ord, g_ord):
        tr = np.sort(order[tr_ord])
        te = np.sort(order[te_ord])
        assert_no_leak(tr, te, grp_arr)
        yield tr, te


def paper_grouped_splits(
    df: pd.DataFrame,
    *,
    target_col: str = "log10_Pmax_mW_m2_anode",
    n_splits: int = 5,
    strata_col: str | None = None,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield folds grouped strictly by `paper_id`."""
    if "paper_id" not in df.columns:
        raise KeyError("DataFrame must contain 'paper_id'.")
    strata = df[strata_col] if strata_col else None
    yield from grouped_splits(
        df, df[target_col], df["paper_id"], n_splits=n_splits, strata=strata, seed=seed
    )


def lab_grouped_splits(
    df: pd.DataFrame,
    *,
    target_col: str = "log10_Pmax_mW_m2_anode",
    n_splits: int = 5,
    strata_col: str | None = None,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield folds grouped strictly by `lab_group` (and assert no `paper_id` leakage)."""
    if "lab_group" not in df.columns:
        raise KeyError("DataFrame must contain 'lab_group'.")
    if df["lab_group"].isna().any():
        raise ValueError("lab_group contains missing values; filter or resolve before lab CV.")
    strata = df[strata_col] if strata_col else None
    paper_groups = df["paper_id"].to_numpy() if "paper_id" in df.columns else None
    for tr, te in grouped_splits(
        df, df[target_col], df["lab_group"], n_splits=n_splits, strata=strata, seed=seed
    ):
        if paper_groups is not None:
            assert_no_leak(tr, te, paper_groups)
        yield tr, te


def random_comparison_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Random KFold ONLY for measuring the random-vs-grouped generalization gap Delta E."""
    if n_samples < n_splits:
        raise ValueError(f"Cannot run {n_splits}-fold random CV on {n_samples} samples.")
    dummy_x = np.zeros((n_samples, 1), dtype=float)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(dummy_x)


def save_split_assignments(
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    df: pd.DataFrame,
    output_path: Path,
    *,
    split_kind: str,
    seed: int,
) -> Path:
    """Persist exact fold indices and group IDs for reproducibility."""
    rows: list[dict[str, Any]] = []
    for fold_idx, (tr, te) in enumerate(splits):
        for role, indices in (("train", tr), ("test", te)):
            for idx in indices.tolist():
                rows.append(
                    {
                        "split_kind": split_kind,
                        "seed": seed,
                        "fold": fold_idx,
                        "role": role,
                        "row_index": int(idx),
                        "experiment_id": (
                            str(df.iloc[idx]["experiment_id"])
                            if "experiment_id" in df.columns
                            else str(idx)
                        ),
                        "paper_id": (
                            str(df.iloc[idx]["paper_id"]) if "paper_id" in df.columns else None
                        ),
                        "lab_group": (
                            None
                            if "lab_group" not in df.columns or pd.isna(df.iloc[idx]["lab_group"])
                            else str(df.iloc[idx]["lab_group"])
                        ),
                    }
                )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path
