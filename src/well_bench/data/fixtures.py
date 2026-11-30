"""Seeded generator of small synthetic 3W-shaped Parquet files for tests.

Fixtures reproduce the structural quirks of the real data (all-NaN sensors, frozen
stretches, an unlabeled head, transient codes) with made-up values.
They contain no real data, so CI never needs the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from well_bench.data.catalog import Catalog, Instance, Tier
from well_bench.data.download import local_path, sha256_file
from well_bench.data.schema import (
    ALL_COLUMNS,
    CLASS_COLUMN,
    INDEX_NAME,
    LABEL_COLUMNS,
    SENSOR_COLUMNS,
    STATE_COLUMN,
)

NO_TRANSIENT_CLASSES = frozenset({3, 4})
FIXTURE_REPO = "fixture/3W"
FIXTURE_COMMIT = "0" * 40


@dataclass(frozen=True, slots=True)
class FixtureSpec:
    """What one synthetic instance looks like."""

    seed: int = 0
    event_class: int = 1
    n_rows: int = 600
    unlabeled_head: int = 30
    normal_rows: int = 200
    transient_rows: int = 60
    nan_sensors: tuple[str, ...] = ("ABER-CKGL", "QBS")
    frozen_sensors: tuple[str, ...] = ("P-TPT",)
    frozen_start: int = 300
    frozen_rows: int = 80
    start: str = "2017-02-01 01:02:07"


def generate_instance(spec: FixtureSpec = FixtureSpec()) -> pd.DataFrame:
    """Build one 3W-shaped frame: 27 float sensors, `class` and `state` Int16, 1 Hz index."""
    if not 0 <= spec.event_class <= 9:
        raise ValueError(f"event_class must be 0-9, got {spec.event_class}")
    has_transient = spec.event_class != 0 and spec.event_class not in NO_TRANSIENT_CLASSES
    transient = spec.transient_rows if has_transient else 0
    if spec.unlabeled_head + spec.normal_rows + transient > spec.n_rows:
        raise ValueError("labeled sections do not fit in n_rows")

    rng = np.random.default_rng(spec.seed)
    walk = np.cumsum(rng.normal(0.0, 0.05, size=(spec.n_rows, len(SENSOR_COLUMNS))), axis=0)
    values = rng.uniform(10.0, 500.0, size=len(SENSOR_COLUMNS)) + walk
    for name in spec.nan_sensors:
        values[:, SENSOR_COLUMNS.index(name)] = np.nan
    frozen = slice(spec.frozen_start, spec.frozen_start + spec.frozen_rows)
    for name in spec.frozen_sensors:
        column = SENSOR_COLUMNS.index(name)
        values[frozen, column] = values[spec.frozen_start, column]
    index = pd.date_range(spec.start, periods=spec.n_rows, freq="1s", name=INDEX_NAME)
    frame = pd.DataFrame(values, index=index, columns=list(SENSOR_COLUMNS))

    event_start = spec.unlabeled_head + spec.normal_rows
    codes = np.full(spec.n_rows, spec.event_class, dtype="float64")
    codes[: spec.unlabeled_head] = np.nan
    codes[spec.unlabeled_head : event_start] = 0
    if transient:
        codes[event_start : event_start + transient] = 100 + spec.event_class
    states = np.zeros(spec.n_rows, dtype="float64")
    states[: spec.unlabeled_head] = np.nan
    frame[CLASS_COLUMN] = pd.array(codes, dtype="Int16")
    frame[STATE_COLUMN] = pd.array(states, dtype="Int16")
    return frame.loc[:, list(ALL_COLUMNS)]


def write_instance(frame: pd.DataFrame, path: Path) -> None:
    """Write a frame as Parquet with the timestamp as the index, like the real files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    out[list(LABEL_COLUMNS)] = out[list(LABEL_COLUMNS)].astype("Int16")
    out.to_parquet(path)


_FIXTURE_LAYOUT: tuple[tuple[Tier, int, str | None], ...] = (
    ("real", 0, "WELL-90001"),
    ("real", 1, "WELL-90001"),
    ("real", 3, "WELL-90002"),
    ("real", 2, "WELL-90003"),
    ("simulated", 5, None),
    ("drawn", 7, None),
)


def write_fixture_set(root: Path, seed: int = 0) -> Catalog:
    """Write a small set of fixture instances under `root` and return a matching catalog.

    Files are stored where `download.local_path` expects them, so
    `ensure_instance` finds them without touching the network.
    """
    instances: list[Instance] = []
    for n, (tier, event_class, well) in enumerate(_FIXTURE_LAYOUT):
        spec = FixtureSpec(seed=seed + n, event_class=event_class)
        catalog_id = f"wfixture{n:04d}"
        placeholder = Instance(
            catalog_id, tier, event_class, well, f"fixture/{n}.parquet", 0, "0" * 64
        )
        path = local_path(placeholder, root)
        write_instance(generate_instance(spec), path)
        instances.append(
            Instance(
                catalog_id=catalog_id,
                tier=tier,
                class_folder=event_class,
                well_id=well,
                raw_path=placeholder.raw_path,
                size=path.stat().st_size,
                sha256=sha256_file(path),
            )
        )
    return Catalog(repo=FIXTURE_REPO, commit_sha=FIXTURE_COMMIT, instances=tuple(instances))
