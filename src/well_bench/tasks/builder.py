"""Deterministic task builder: splits -> windows -> task rows and answer keys.

`build_tasks` is a pure function of the catalog, the instance frames and the config, so
the same seed always yields byte-identical rows.
The returned `sources` map (task ID to catalog ID) is builder-side provenance for tests
and debugging; it is never written to a manifest.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import pandas as pd

from well_bench.data.catalog import Catalog, Instance, Tier
from well_bench.grading.keys import WindowKeyRule
from well_bench.tasks import ids
from well_bench.tasks.models import (
    SPLITS,
    AnswerKey,
    QuestionType,
    Split,
    TaskData,
    TaskSpec,
)
from well_bench.tasks.splits import SplitConfig, plan_splits
from well_bench.tasks.windows import (
    KeyRule,
    WindowError,
    crop_window,
    find_window,
)

FrameLoader = Callable[[Instance], pd.DataFrame]
QUESTION: QuestionType = "event_and_onset"


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Everything that, with the catalog, determines the built tasks."""

    seed: int = 0
    window_s: int = 1800
    pre_margin_s: int = 60
    post_margin_s: int = 60
    pool_windows_per_instance: int = 1
    splits: SplitConfig = field(default_factory=SplitConfig)

    @property
    def id_namespace(self) -> str:
        return f"well-bench/ids/v1/{self.seed}"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SplitReport:
    """What a split actually got: task count against target, wells and event classes."""

    target: int | None
    tasks: int
    wells: int
    classes: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BuildResult:
    tasks: tuple[TaskSpec, ...]
    keys: dict[str, AnswerKey]
    sources: dict[str, str]
    skipped_instances: int
    report: dict[str, SplitReport] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def build_tasks(
    catalog: Catalog,
    load: FrameLoader,
    config: BuildConfig = BuildConfig(),
    *,
    key_rule: KeyRule | None = None,
) -> BuildResult:
    """Build all tasks for `config`; `key_rule` defaults to `WindowKeyRule`."""
    rule = key_rule or WindowKeyRule(config.pre_margin_s, config.post_margin_s)
    plan = plan_splits(catalog, config.seed, config.splits)
    sc = config.splits
    # (split, tier, candidates, task target, windows per instance)
    stages: tuple[tuple[Split, Tier, tuple[Instance, ...], int | None, int], ...] = (
        ("dev", "real", plan.dev, sc.dev_tasks, 1),
        ("test", "real", plan.test, sc.test_tasks, 1),
        ("pool", "real", plan.pool, None, config.pool_windows_per_instance),
        ("simulated", "simulated", plan.simulated, sc.simulated_tasks, 1),
        ("drawn", "drawn", plan.drawn, sc.drawn_tasks, 1),
    )
    tasks: list[TaskSpec] = []
    keys: dict[str, AnswerKey] = {}
    sources: dict[str, str] = {}
    report: dict[str, SplitReport] = {}
    warnings: list[str] = []
    skipped = 0
    for split, tier, candidates, target, per_instance in stages:
        if per_instance == 0:
            continue
        capped = split in ("dev", "test")
        per_well: dict[str, int] = {}
        made = 0
        used: list[Instance] = []
        for instance in candidates:
            if target is not None and made >= target:
                break
            if capped and per_well.get(str(instance.well_id), 0) >= sc.max_tasks_per_well:
                continue
            built = _windows_for(instance, split, tier, per_instance, load, config, rule)
            if not built:
                skipped += 1
            for spec, key in built:
                if target is not None and made >= target:
                    break
                tasks.append(spec)
                keys[spec.task_id] = key
                sources[spec.task_id] = instance.catalog_id
                per_well[str(instance.well_id)] = per_well.get(str(instance.well_id), 0) + 1
                used.append(instance)
                made += 1
        wells = len({i.well_id for i in used if i.well_id is not None})
        report[split] = SplitReport(
            target, made, wells, tuple(sorted({i.class_folder for i in used}))
        )
        if target is not None and made < target:
            warnings.append(f"{split}: built {made} of {target} target tasks")
        minimum = {"dev": sc.min_dev_wells, "test": sc.min_test_wells}.get(split, 0)
        if wells < minimum:
            warnings.append(f"{split}: spans {wells} wells, below the minimum of {minimum}")
    order = {name: n for n, name in enumerate(SPLITS)}
    tasks.sort(key=lambda t: (order[t.split], t.task_id))
    return BuildResult(tuple(tasks), keys, sources, skipped, report, tuple(warnings))


def _windows_for(
    instance: Instance,
    split: Split,
    tier: Tier,
    count: int,
    load: FrameLoader,
    config: BuildConfig,
    rule: KeyRule,
) -> list[tuple[TaskSpec, AnswerKey]]:
    frame = load(instance)
    ns = config.id_namespace
    out: list[tuple[TaskSpec, AnswerKey]] = []
    starts: set[int] = set()
    for n in range(count):
        try:
            window, key = find_window(
                frame,
                instance.class_folder,
                length_s=config.window_s,
                seed=config.seed,
                salt=f"{instance.catalog_id}/{n}",
                key_rule=rule,
                exclude_starts=frozenset(starts),
            )
        except WindowError:
            break
        starts.add(window.start_s)
        spec = TaskSpec(
            task_id=ids.task_id(ns, instance.catalog_id, window.start_s, window.end_s, QUESTION),
            instance_ref=ids.instance_ref(ns, instance.catalog_id),
            tier=tier,
            split=split,
            window_start_s=window.start_s,
            window_end_s=window.end_s,
            clock_shift_s=window.start_s,
            question_type=QUESTION,
            corruption_seed=None,
        )
        out.append((spec, key))
    return out


class CatalogTaskSource:
    """`TaskSource` backed by the catalog: re-crops a task's window with model-safe time."""

    def __init__(self, catalog: Catalog, load: FrameLoader, id_namespace: str) -> None:
        self._load = load
        self._by_ref = {ids.instance_ref(id_namespace, i.catalog_id): i for i in catalog}

    def load(self, spec: TaskSpec) -> TaskData:
        instance = self._by_ref[spec.instance_ref]
        window = crop_window(self._load(instance), spec.window_start_s, spec.window_length_s)
        return TaskData(spec=spec, sensors=window.sensors)


__all__ = [
    "BuildConfig",
    "BuildResult",
    "CatalogTaskSource",
    "FrameLoader",
    "SplitReport",
    "build_tasks",
]
