"""Offline tests for measurement, curation rules, the manifest and the baseline."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.tasks_helpers import many_wells_catalog, synthetic_loader
from well_bench.curation import manifest as cm
from well_bench.curation.baseline import detect_onset
from well_bench.curation.measure import InstanceStats, count_live, measure_frame, onset_code
from well_bench.curation.params import CurationRules
from well_bench.data.catalog import Instance
from well_bench.data.fixtures import FixtureSpec, generate_instance
from well_bench.data.schema import SENSOR_COLUMNS

RULES = CurationRules(min_live_sensors=3, min_pre_normal_rows=100, min_rows_after_onset=100)


def stats(**changes: int | None) -> InstanceStats:
    base: dict[str, int | None] = {
        "rows": 600,
        "live": 10,
        "all_nan": 10,
        "frozen": 7,
        "event_live": 10,
        "class_nan_rows": 30,
        "onset_row": 230,
        "pre_normal_rows": 200,
        "rows_after_onset": 370,
        "transient_rows": 60,
        "event_rows": 310,
    }
    base.update(changes)
    return InstanceStats(**base)  # type: ignore[arg-type]


def test_count_live_separates_dead_frozen_and_live() -> None:
    frame = pd.DataFrame(
        {
            "dead": [np.nan, np.nan, np.nan],
            "frozen": [5.0, 5.0, np.nan],
            "live": [1.0, 2.0, 3.0],
        }
    )
    assert count_live(frame) == (1, 1, 1)


def test_onset_code_follows_the_label_scheme() -> None:
    assert onset_code(0) is None
    assert onset_code(2) == 102
    assert onset_code(3) == 3
    assert onset_code(4) == 4


def test_measure_frame_finds_onset_and_margins() -> None:
    frame = generate_instance(FixtureSpec(event_class=2))
    s = measure_frame(frame, 2)
    assert s.rows == 600
    assert s.onset_row == 230
    assert s.pre_normal_rows == 200
    assert s.rows_after_onset == 370
    assert s.transient_rows == 60
    assert s.class_nan_rows == 30
    assert s.live >= 20
    assert s.all_nan == 2


def test_measure_frame_normal_has_no_onset() -> None:
    s = measure_frame(generate_instance(FixtureSpec(event_class=0)), 0)
    assert s.onset_row is None
    assert s.event_rows == 0


def test_measure_frame_unlabeled_onset() -> None:
    frame = generate_instance(FixtureSpec(event_class=4, normal_rows=0, unlabeled_head=40))
    s = measure_frame(frame, 4)
    assert s.onset_row == 40
    assert s.pre_normal_rows == 0


@pytest.mark.parametrize(
    ("instance_class", "changes", "reason"),
    [
        (2, {}, None),
        (0, {"onset_row": None}, None),
        (2, {"onset_row": None}, "onset_unlabeled"),
        (4, {"onset_row": 30, "pre_normal_rows": 0}, "onset_unlabeled"),
        (2, {"event_live": 2}, "too_few_live_sensors"),
        (0, {"live": 1}, "too_few_live_sensors"),
        (2, {"pre_normal_rows": 50}, "too_little_normal_before_onset"),
        (2, {"rows_after_onset": 50}, "ends_before_event"),
        (0, {"rows": 100, "class_nan_rows": 30}, "too_little_normal_data"),
    ],
)
def test_exclusion_reasons(
    instance_class: int, changes: dict[str, int | None], reason: str | None
) -> None:
    rules = dataclasses.replace(RULES, min_normal_rows=200)
    assert cm.exclusion_reason(instance_class, stats(**changes), rules) == reason


def _manifest() -> tuple[cm.RealManifest, list[Instance]]:
    catalog = many_wells_catalog(n_wells=4, per_well=3)
    manifest = cm.curate(
        catalog,
        cm.measure_with(synthetic_loader),
        CurationRules(min_live_sensors=3, min_pre_normal_rows=100, min_rows_after_onset=100),
    )
    return manifest, list(catalog.by_tier("real"))


def test_curate_counts_every_real_instance_once() -> None:
    manifest, real = _manifest()
    assert len(manifest.entries) + sum(manifest.excluded.values()) == len(real)
    assert [e.catalog_id for e in manifest.entries] == sorted(
        e.catalog_id for e in manifest.entries
    )
    assert manifest.entries


def test_manifest_round_trips_and_checks_against_the_catalog(tmp_path: Path) -> None:
    manifest, _ = _manifest()
    path = tmp_path / "m.json"
    cm.write(path, manifest)
    again = cm.read(path)
    assert again == manifest
    cm.check_against_catalog(again, many_wells_catalog(n_wells=4, per_well=3))


def test_check_against_catalog_rejects_changed_hash() -> None:
    manifest, _ = _manifest()
    entry = manifest.entries[0]
    bad = cm.RealManifest(
        manifest.catalog_commit_sha,
        manifest.rules,
        (cm.Entry(entry.catalog_id, "f" * 64, entry.class_folder, entry.well_id, entry.stats),),
        {},
    )
    with pytest.raises(cm.CurationError):
        cm.check_against_catalog(bad, many_wells_catalog(n_wells=4, per_well=3))


def test_parse_rejects_wrong_format() -> None:
    with pytest.raises(cm.CurationError):
        cm.parse('{"format": 99}')


def test_restrict_catalog_keeps_only_listed_instances() -> None:
    catalog = many_wells_catalog(n_wells=4, per_well=3)
    manifest, _ = _manifest()
    restricted = cm.restrict_catalog(catalog, manifest.ids())
    assert {i.catalog_id for i in restricted} == manifest.ids()
    assert not restricted.by_tier("simulated")


def _noisy_step(onset: int, n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 0.3, size=(n, 4))
    data[onset:, :2] += 3.0
    frame = pd.DataFrame(data, columns=list(SENSOR_COLUMNS[:4]))
    frame.index = pd.Index(np.arange(n, dtype="float64"), name="t_s")
    return frame


def test_baseline_recovers_a_clear_step() -> None:
    estimate = detect_onset(_noisy_step(350))
    assert estimate is not None
    assert abs(estimate - 350) <= 10


def test_baseline_returns_none_without_signal() -> None:
    flat = pd.DataFrame({"a": np.ones(300), "b": np.full(300, np.nan)})
    assert detect_onset(flat) is None
