---
trigger: glob
globs: "**/*.py"
---
- Use Python type hints on function signatures and docstrings on public modules, classes, and functions.
- Prefer small, single-purpose pure functions with explicit error handling.
- Put configuration, thresholds, paths, and model hyperparameters in YAML (`configs/`)—no magic numbers hardcoded in Python.
- Keep code formatted and lint-clean with `ruff`.
