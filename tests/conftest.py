"""Pytest configuration for caddforge-ml.

This test suite is intended to run against the local sources in `src/` without
requiring an editable installation. Some environments may already have an
installed `cadd_ml` package on the global PYTHONPATH; to avoid mixing versions,
we force `src/` to the front of `sys.path` and purge any pre-imported `cadd_ml`
modules before tests are collected.
"""

from __future__ import annotations

import sys
from pathlib import Path


def pytest_configure() -> None:
    """Configure import paths for tests."""

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    core_src = root.parent / "caddforge-core" / "src"
    for path in (src, core_src):
        if path.exists():
            sys.path.insert(0, str(path))

    # Ensure we import the local `cadd_ml` sources, not an installed copy.
    for name in list(sys.modules):
        if name == "cadd_ml" or name.startswith("cadd_ml."):
            sys.modules.pop(name, None)
