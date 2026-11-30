"""A seeded synthetic task set with answer keys, for grader and cheater tests."""

from __future__ import annotations

from functools import cache

import pandas as pd

from tests.tasks_helpers import many_wells_catalog
from well_bench.data.catalog import Instance
from well_bench.data.fixtures import FixtureSpec, generate_instance
from well_bench.tasks.builder import BuildConfig, build_tasks
from well_bench.tasks.models import AnswerKey, TaskSpec
from well_bench.tasks.splits import SplitConfig

WINDOW_S = 1800
CONFIG = BuildConfig(
    seed=21,
    window_s=WINDOW_S,
    pool_windows_per_instance=8,
    splits=SplitConfig(
        dev_tasks=6,
        test_tasks=10,
        simulated_tasks=12,
        drawn_tasks=6,
        min_dev_wells=2,
        min_test_wells=3,
    ),
)


def long_loader(instance: Instance) -> pd.DataFrame:
    """A 1-hour fixture-shaped frame whose normal stretch is long enough for 30 min windows."""
    spec = FixtureSpec(
        seed=int(instance.catalog_id[-5:]),
        event_class=instance.class_folder,
        n_rows=3600,
        unlabeled_head=30,
        normal_rows=1500,
        transient_rows=60,
        frozen_start=100,
    )
    return generate_instance(spec)


@cache
def synthetic_task_set() -> tuple[tuple[TaskSpec, ...], dict[str, AnswerKey]]:
    result = build_tasks(many_wells_catalog(), long_loader, CONFIG)
    assert not result.warnings, result.warnings
    return result.tasks, result.keys
