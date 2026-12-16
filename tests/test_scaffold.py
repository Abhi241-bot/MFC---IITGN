"""Phase 0 scaffold smoke tests verifying repository structure and imports."""

from pathlib import Path

import numpy as np
import pytest
import yaml

import mfc
from mfc import (
    baselines,
    explain,
    harmonize,
    metrics,
    physics_model,
    schema,
    splits,
    train,
)
from mfc.extraction import (
    data_validator,
    database,
    document_parser,
    figure_extractor,
    llm_extractor,
    paper_discovery,
    pdf_downloader,
    pipeline,
    review_dashboard,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_imports() -> None:
    """Core and extraction subpackage modules import cleanly."""
    assert mfc.__version__ == "0.1.0"
    for mod in (
        schema,
        harmonize,
        splits,
        baselines,
        physics_model,
        train,
        explain,
        metrics,
        paper_discovery,
        pdf_downloader,
        document_parser,
        llm_extractor,
        figure_extractor,
        data_validator,
        database,
        review_dashboard,
        pipeline,
    ):
        assert mod is not None


def test_required_directories_and_governance_files_exist() -> None:
    """Expected repository layout, rules, skills, and docs exist."""
    expected_paths = [
        "AGENTS.md",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        "configs/default.yaml",
        "docs/protocol.md",
        "docs/prisma_log.csv",
        "docs/decisions.md",
        "data/raw",
        "data/raw/search",
        "data/interim",
        "data/processed",
        "data/vocab",
        ".agents/rules/data-integrity.md",
        ".agents/rules/ml-validation.md",
        ".agents/rules/code-style.md",
        ".agents/skills/screen-papers/SKILL.md",
        ".agents/skills/extract-paper/SKILL.md",
        ".agents/skills/harmonize-data/SKILL.md",
        ".agents/skills/grouped-validation/SKILL.md",
        ".agents/skills/train-physics-model/SKILL.md",
    ]
    for rel in expected_paths:
        assert (REPO_ROOT / rel).exists(), f"Missing expected path: {rel}"


def test_default_config_loads_and_keeps_pdfs_outside_git() -> None:
    """Default YAML config loads and specifies an external PDF path."""
    with (REPO_ROOT / "configs/default.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pdf_dir = (REPO_ROOT / cfg["paths"]["pdf_dir"]).resolve()
    assert not pdf_dir.is_relative_to(REPO_ROOT.resolve())


def test_assert_no_leak_catches_group_overlap() -> None:
    """Leakage assertion passes on disjoint groups and fails on overlap."""
    groups = np.array(["p1", "p1", "p2", "p3"])
    splits.assert_no_leak(np.array([0, 1]), np.array([2, 3]), groups)
    with pytest.raises(AssertionError):
        splits.assert_no_leak(np.array([0, 2]), np.array([1, 3]), groups)
