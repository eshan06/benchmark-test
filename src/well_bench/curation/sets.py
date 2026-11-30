"""Build, write, validate and baseline the dev set; build the held-out set.

The dev set is public: tasks, answer keys and lock are committed next to the curation
manifest, and a lock check rebuilds it from the pinned data.
The held-out set is built from a private seed over wells the dev set does not use, and is
written to a git-ignored folder; its keys must never be committed.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from well_bench.curation import manifest as cm
from well_bench.curation.baseline import detect_onset
from well_bench.curation.measure import count_live
from well_bench.curation.oracle import oracle_passes, task_set_grader
from well_bench.curation.params import ONSET_TOLERANCE_S, v0_config
from well_bench.data.catalog import Catalog, Instance
from well_bench.grading.keys import WindowKeyRule
from well_bench.tasks.builder import BuildConfig, BuildResult, CatalogTaskSource, build_tasks
from well_bench.tasks.manifest import (
    KEYS_FILE,
    LOCK_FILE,
    TASKS_FILE,
    check_manifest,
    render_keys,
    render_tasks,
    write_manifest,
)
from well_bench.tasks.models import Split
from well_bench.tasks.splits import SplitConfig
from well_bench.tasks.windows import WindowError, crop_window, find_window

DEV_DIR = Path("tasks/v0/dev")
HELDOUT_DIR = Path("heldout")
MANIFEST_PATH = Path("curation") / cm.MANIFEST_FILE
SEED_FILE = "seed.txt"

FrameLoader = Callable[[Instance], pd.DataFrame]


class ValidationError(RuntimeError):
    """A set failed one of the validation checks."""


def only(result: BuildResult, split: Split) -> BuildResult:
    """Keep one split of a build result."""
    tasks = tuple(t for t in result.tasks if t.split == split)
    ids = {t.task_id for t in tasks}
    return BuildResult(
        tasks=tasks,
        keys={k: v for k, v in result.keys.items() if k in ids},
        sources={k: v for k, v in result.sources.items() if k in ids},
        skipped_instances=result.skipped_instances,
        report={k: v for k, v in result.report.items() if k == split},
        warnings=tuple(w for w in result.warnings if w.startswith(f"{split}:")),
    )


def build_dev(
    catalog: Catalog,
    manifest: cm.RealManifest,
    load: FrameLoader,
    config: BuildConfig | None = None,
) -> tuple[BuildResult, Catalog, BuildConfig]:
    """Build the public dev set from the curated manifest with the committed seed."""
    restricted = cm.restrict_catalog(catalog, manifest.ids())
    config = config or v0_config()
    return only(build_tasks(restricted, load, config), "dev"), restricted, config


def dev_wells(result: BuildResult, catalog: Catalog) -> frozenset[str]:
    return frozenset(
        w for cid in result.sources.values() if (w := catalog.get(cid).well_id) is not None
    )


def build_heldout(
    catalog: Catalog,
    manifest: cm.RealManifest,
    load: FrameLoader,
    *,
    seed: int,
    avoid_wells: frozenset[str],
    base: BuildConfig | None = None,
) -> tuple[BuildResult, Catalog, BuildConfig]:
    """Build the held-out test set from `seed`, never touching a well in `avoid_wells`."""
    restricted = cm.restrict_catalog(catalog, manifest.ids())
    usable = Catalog(
        commit_sha=restricted.commit_sha,
        instances=tuple(i for i in restricted.instances if i.well_id not in avoid_wells),
    )
    # The builder always plans a dev split first; shrink it to one well so the test split
    # keeps almost every well, and allow three tasks per well because wells are scarce.
    config = replace(
        base or v0_config(),
        seed=seed,
        splits=SplitConfig(
            dev_tasks=1, min_dev_wells=1, test_tasks=35, max_tasks_per_well=3, min_test_wells=12
        ),
    )
    return only(build_tasks(usable, load, config), "test"), usable, config


def write_set(
    out_dir: Path,
    result: BuildResult,
    catalog: Catalog,
    config: BuildConfig,
    manifest_path: Path | None,
) -> Path:
    """Write tasks, keys and lock; the lock also pins the curation manifest by sha256."""
    lock_path = write_manifest(out_dir, result, catalog, config)
    lock = json.loads(lock_path.read_text("utf-8"))
    if manifest_path is not None:
        lock["curation_manifest_sha256"] = cm_sha(manifest_path)
    lock["onset_tolerance_s"] = ONSET_TOLERANCE_S
    lock_path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return lock_path


def cm_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_private_seed() -> int:
    return secrets.randbits(63)


@dataclass(frozen=True, slots=True)
class DevReport:
    tasks: int
    wells: int
    classes: tuple[int, ...]
    oracle_passes: int
    baseline_recovered: int
    baseline_events: int
    baseline_median_error_s: float
    center_guess_hits: int

    def lines(self) -> list[str]:
        return [
            f"dev tasks: {self.tasks} over {self.wells} wells, event types {list(self.classes)}",
            f"oracle: {self.oracle_passes}/{self.tasks} pass",
            (
                f"change-point baseline: {self.baseline_recovered}/{self.baseline_events} onsets "
                f"within {ONSET_TOLERANCE_S:.0f} s "
                f"(median error {self.baseline_median_error_s:.0f} s)"
            ),
            f"center-guess reference: {self.center_guess_hits}/{self.baseline_events}",
        ]


def validate_dev(
    catalog: Catalog,
    manifest: cm.RealManifest,
    load: FrameLoader,
    committed: Path = DEV_DIR,
    manifest_path: Path = MANIFEST_PATH,
    min_live: int | None = None,
    config: BuildConfig | None = None,
) -> DevReport:
    """Rebuild the dev set from the pinned data and check it against the committed lock.

    Raises `ValidationError` on any mismatch, oracle failure or unusable window.
    """
    cm.check_against_catalog(manifest, catalog)
    lock = json.loads((committed / LOCK_FILE).read_text("utf-8"))
    if lock.get("curation_manifest_sha256") != cm_sha(manifest_path):
        raise ValidationError("the curation manifest differs from the one the dev lock pins")
    check_manifest(committed)
    result, restricted, config = build_dev(catalog, manifest, load, config)
    for name, blob in ((TASKS_FILE, render_tasks(result)), (KEYS_FILE, render_keys(result))):
        if (committed / name).read_bytes() != blob:
            raise ValidationError(f"{name} differs from a rebuild from the pinned data")
    return _check_tasks(restricted, result, load, config, manifest, min_live)


def _check_tasks(
    catalog: Catalog,
    result: BuildResult,
    load: FrameLoader,
    config: BuildConfig,
    manifest: cm.RealManifest,
    min_live: int | None,
) -> DevReport:
    floor = manifest.rules.min_live_sensors if min_live is None else min_live
    source = CatalogTaskSource(catalog, load, config.id_namespace)
    rule = WindowKeyRule(config.pre_margin_s, config.post_margin_s)
    wells = dev_wells(result, catalog)
    grader = task_set_grader()
    errors: list[float] = []
    center_hits = oracle = 0
    for spec in result.tasks:
        key = result.keys[spec.task_id]
        if not oracle_passes(key, grader):
            raise ValidationError(f"oracle fails task {spec.task_id}")
        oracle += 1
        instance = catalog.get(result.sources[spec.task_id])
        frame = load(instance)
        window = crop_window(frame, spec.window_start_s, spec.window_length_s)
        if rule(window.labels, instance.class_folder) != key:
            raise ValidationError(f"key of {spec.task_id} disagrees with the raw labels")
        if count_live(window.sensors)[0] < floor:
            raise ValidationError(f"task {spec.task_id} window has fewer than {floor} live sensors")
        data = source.load(spec)
        if float(data.sensors.index[0]) != 0.0 or len(data.sensors) != spec.window_length_s:
            raise ValidationError(f"task {spec.task_id} is not on a zero-based relative clock")
        if key.onset_s is None:
            continue
        estimate = detect_onset(data.sensors)
        errors.append(float("inf") if estimate is None else abs(estimate - key.onset_s))
        center_hits += int(abs(spec.window_length_s / 2 - key.onset_s) <= ONSET_TOLERANCE_S)
    recovered = sum(e <= ONSET_TOLERANCE_S for e in errors)
    finite = [e for e in errors if np.isfinite(e)]
    return DevReport(
        tasks=len(result.tasks),
        wells=len(wells),
        classes=tuple(sorted({result.keys[t.task_id].event_type for t in result.tasks})),
        oracle_passes=oracle,
        baseline_recovered=recovered,
        baseline_events=len(errors),
        baseline_median_error_s=float(np.median(finite)) if finite else float("nan"),
        center_guess_hits=center_hits,
    )


@dataclass(frozen=True, slots=True)
class PoolBaseline:
    """The baseline on every curated event instance, several windows each."""

    windows: int
    hits: dict[float, int]
    center_hits: dict[float, int]
    random_hits: dict[float, float]
    median_error_s: float


def pool_baseline(
    catalog: Catalog,
    manifest: cm.RealManifest,
    load: FrameLoader,
    config: BuildConfig,
    tolerances: tuple[float, ...] = (60.0, 90.0, 120.0, 150.0, 180.0),
    windows_per_instance: int = 3,
) -> PoolBaseline:
    """Run the change-point baseline on many windows, to size the tolerance honestly.

    `random_hits` is the expected number of hits of a uniformly random guess and
    `center_hits` those of always answering the window center.
    """
    rule = WindowKeyRule(config.pre_margin_s, config.post_margin_s)
    errors: list[float] = []
    centers: list[float] = []
    onsets: list[float] = []
    length = float(config.window_s)
    for entry in manifest.entries:
        if entry.class_folder == 0:
            continue
        frame = load(catalog.get(entry.catalog_id))
        for n in range(windows_per_instance):
            try:
                window, key = find_window(
                    frame,
                    entry.class_folder,
                    length_s=config.window_s,
                    seed=config.seed,
                    salt=f"{entry.catalog_id}/{n}",
                    key_rule=rule,
                )
            except WindowError:
                continue
            assert key.onset_s is not None
            estimate = detect_onset(window.sensors)
            errors.append(float("inf") if estimate is None else abs(estimate - key.onset_s))
            centers.append(abs(length / 2 - key.onset_s))
            onsets.append(key.onset_s)
    err, cen = np.array(errors), np.array(centers)
    grid = np.linspace(0.0, length, 2001)
    rand = {
        t: float(np.mean([np.mean(np.abs(grid - o) <= t) for o in onsets])) * len(onsets)
        for t in tolerances
    }
    return PoolBaseline(
        windows=len(errors),
        hits={t: int((err <= t).sum()) for t in tolerances},
        center_hits={t: int((cen <= t).sum()) for t in tolerances},
        random_hits=rand,
        median_error_s=float(np.median(err[np.isfinite(err)])),
    )
