"""Smoke test: the package and its pinned core dependencies import."""

import importlib


def test_package_imports() -> None:
    module = importlib.import_module("well_bench")
    assert module.__name__ == "well_bench"


def test_core_dependencies_import() -> None:
    for name in ("inspect_ai", "pandas", "pyarrow"):
        assert importlib.import_module(name) is not None
