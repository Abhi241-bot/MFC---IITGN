"""Grouped cross-validation splits with strict anti-leakage assertions (Phase 4)."""

from collections.abc import Iterator

import numpy as np


def assert_no_leak(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
) -> None:
    """Assert zero group overlap between training and test indices."""
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    if overlap:
        raise AssertionError(f"Group leakage detected: {sorted(overlap)[:5]}")


def grouped_splits(
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield paper- or lab-grouped train/test split indices (stub)."""
    raise NotImplementedError("Grouped CV splits will be implemented in Phase 4.")
