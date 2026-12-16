"""Evaluation metrics, generalization gap, bootstrap CIs, and consistency checks (Phase 4+)."""

import numpy as np


def generalization_gap(grouped_error: float, random_error: float) -> float:
    """Compute generalization gap Delta E = E_grouped - E_random."""
    return float(grouped_error - random_error)


def bootstrap_paper_ci(errors: np.ndarray, paper_ids: np.ndarray) -> tuple[float, float]:
    """Compute paper-level bootstrap confidence interval (stub)."""
    raise NotImplementedError("Bootstrap CIs will be implemented in Phase 4-6.")
