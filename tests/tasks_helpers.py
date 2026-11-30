"""Shared builders for task tests: tiny fixture catalogs and in-memory frame loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from well_bench.data.catalog import Catalog, Instance, Tier
from well_bench.data.download import local_path
from well_bench.data.fixtures import FixtureSpec, generate_instance, write_fixture_set
from well_bench.data.load import load_instance
from well_bench.tasks.builder import BuildConfig, FrameLoader
from well_bench.tasks.splits import SplitConfig

SMALL = BuildConfig(
    seed=11,
    window_s=120,
    pre_margin_s=20,
    post_margin_s=20,
    pool_windows_per_instance=1,
    splits=SplitConfig(
        dev_tasks=1,
        test_tasks=1,
        simulated_tasks=1,
        drawn_tasks=1,
        min_dev_wells=1,
        min_test_wells=1,
    ),
)


def fixture_catalog(root: Path) -> tuple[Catalog, FrameLoader]:
    catalog = write_fixture_set(root, seed=5)

    def load(instance: Instance) -> pd.DataFrame:
        return load_instance(local_path(instance, root))

    return catalog, load


def many_wells_catalog(n_wells: int = 12, per_well: int = 6) -> Catalog:
    """A metadata-only catalog with many wells, for split tests (no files)."""
    instances: list[Instance] = []
    for w in range(n_wells):
        for k in range(per_well):
            n = w * per_well + k
            instances.append(
                Instance(
                    f"wmany{n:05d}",
                    "real",
                    (w + k) % 10,
                    f"WELL-{w + 1:05d}",
                    f"x/{n}",
                    1,
                    "0" * 64,
                )
            )
    other: tuple[tuple[Tier, int], ...] = (("simulated", 12), ("drawn", 6))
    for tier, count in other:
        for k in range(count):
            n = len(instances)
            instances.append(Instance(f"wmany{n:05d}", tier, k % 10, None, f"x/{n}", 1, "0" * 64))
    return Catalog(commit_sha="1" * 40, instances=tuple(instances))


def synthetic_loader(instance: Instance) -> pd.DataFrame:
    """Generate a fixture-shaped frame for any instance, seeded by its catalog ID."""
    seed = int(instance.catalog_id[-5:])
    return generate_instance(FixtureSpec(seed=seed, event_class=instance.class_folder))
