"""On-demand test against the real dataset: `uv run pytest -m real_data`.

Downloads two small pinned files (about 0.2 MB each), verifies their hashes, and reads them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from well_bench.data.catalog import load_catalog
from well_bench.data.download import ensure_instance, sha256_file
from well_bench.data.load import is_one_hz, load_instance
from well_bench.data.schema import ALL_COLUMNS, SENSOR_COLUMNS

pytestmark = pytest.mark.real_data


def test_two_pinned_files_download_verify_and_load(tmp_path: Path) -> None:
    catalog = load_catalog()
    picks = [min(catalog.by_tier(tier), key=lambda i: i.size) for tier in ("real", "simulated")]
    assert len(picks) == 2
    for instance in picks:
        path = ensure_instance(catalog, instance, tmp_path)
        assert sha256_file(path) == instance.sha256
        frame = load_instance(path)
        assert len(SENSOR_COLUMNS) == 27
        assert list(frame.columns) == list(ALL_COLUMNS)
        assert frame.index.name == "timestamp"
        assert is_one_hz(frame)
        assert len(frame) > 0
