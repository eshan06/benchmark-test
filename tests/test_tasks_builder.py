from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.tasks_helpers import SMALL, fixture_catalog, many_wells_catalog, synthetic_loader
from well_bench.data.catalog import Catalog
from well_bench.tasks.builder import BuildConfig, CatalogTaskSource, build_tasks
from well_bench.tasks.manifest import (
    KEYS_FILE,
    LOCK_FILE,
    TASKS_FILE,
    ManifestError,
    check_manifest,
    write_manifest,
)
from well_bench.tasks.models import AnswerKey
from well_bench.tasks.splits import SplitConfig
from well_bench.tasks.windows import LabelSlice

BIG = BuildConfig(
    seed=2,
    window_s=120,
    pre_margin_s=20,
    post_margin_s=20,
    pool_windows_per_instance=1,
    splits=SplitConfig(
        dev_tasks=4,
        test_tasks=8,
        simulated_tasks=5,
        drawn_tasks=3,
        min_dev_wells=2,
        min_test_wells=4,
    ),
)


def _bytes(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


def test_build_is_deterministic_for_a_seed(tmp_path: Path) -> None:
    catalog = many_wells_catalog()
    a = build_tasks(catalog, synthetic_loader, BIG)
    b = build_tasks(catalog, synthetic_loader, BIG)
    assert a == b
    write_manifest(tmp_path / "a", a, catalog, BIG)
    write_manifest(tmp_path / "b", b, catalog, BIG)
    assert _bytes(tmp_path / "a") == _bytes(tmp_path / "b")
    other = build_tasks(catalog, synthetic_loader, dataclasses.replace(BIG, seed=3))
    assert [t.task_id for t in other.tasks] != [t.task_id for t in a.tasks]


def test_no_well_is_shared_across_dev_test_and_pool_tasks() -> None:
    catalog = many_wells_catalog()
    result = build_tasks(catalog, synthetic_loader, BIG)
    wells: dict[str, set[str]] = {"dev": set(), "test": set(), "pool": set()}
    for task in result.tasks:
        if task.split in wells:
            well = catalog.get(result.sources[task.task_id]).well_id
            assert well is not None
            wells[task.split].add(well)
    assert all(wells.values())
    assert not wells["dev"] & wells["test"]
    assert not wells["dev"] & wells["pool"]
    assert not wells["test"] & wells["pool"]
    counts = {
        s: sum(t.split == s for t in result.tasks) for s in ("dev", "test", "simulated", "drawn")
    }
    assert counts == {"dev": 4, "test": 8, "simulated": 5, "drawn": 3}
    assert {t.tier for t in result.tasks if t.split in ("simulated", "drawn")} == {
        "simulated",
        "drawn",
    }


def test_keys_match_labels_for_every_task() -> None:
    catalog = many_wells_catalog()
    result = build_tasks(catalog, synthetic_loader, BIG)
    source = CatalogTaskSource(catalog, synthetic_loader, BIG.id_namespace)
    for task in result.tasks:
        key = result.keys[task.task_id]
        instance = catalog.get(result.sources[task.task_id])
        assert key.event_type == instance.class_folder
        data = source.load(task)
        assert len(data.sensors) == task.window_length_s
        assert data.sensors.index[0] == 0.0
        if key.onset_s is not None:
            assert 0 < key.onset_s < task.window_length_s


def _forbidden(catalog: Catalog) -> list[str]:
    tokens: set[str] = {"WELL-", "SIMULATED", "DRAWN", "dataset/", ".parquet", "fixture/", "x/"}
    for i in catalog:
        tokens |= {i.catalog_id, i.raw_path}
        if i.well_id:
            tokens |= {i.well_id, i.well_id.removeprefix("WELL-")}
    return sorted(tokens)


def test_no_source_identity_or_timestamp_in_any_emitted_row(tmp_path: Path) -> None:
    catalog, load = fixture_catalog(tmp_path / "raw")
    result = build_tasks(catalog, load, SMALL)
    assert {t.split for t in result.tasks} == {"dev", "test", "pool", "simulated", "drawn"}
    out = tmp_path / "out"
    write_manifest(out, result, catalog, SMALL)
    forbidden = _forbidden(catalog)
    # The fixture timestamps start 2017-02-01 01:02:07; no date, clock time or stamp may leak.
    time_like = re.compile(r"20\d\d-\d\d-\d\d|\d{2}:\d{2}:\d{2}|\d{14}|2017")
    for path in out.iterdir():
        text = path.read_text("utf-8")
        for token in forbidden:
            assert token not in text, f"{token!r} leaked into {path.name}"
        if path.name != LOCK_FILE:  # the lock holds hex digests, which can look like dates
            assert not time_like.search(text), f"timestamp-like text in {path.name}"
    for row in map(json.loads, (out / TASKS_FILE).read_text("utf-8").splitlines()):
        assert set(row) == {
            "task_id",
            "instance_ref",
            "tier",
            "split",
            "window_start_s",
            "window_end_s",
            "clock_shift_s",
            "question_type",
            "corruption_seed",
        }
        for field_value in map(str, row.values()):
            for token in forbidden:
                assert token not in field_value
            assert not re.search(r"20\d\d-\d\d-\d\d|\d{2}:\d{2}:\d{2}", field_value)
        assert re.fullmatch(r"[0-9a-f]{16}", row["task_id"])
        assert re.fullmatch(r"[0-9a-f]{16}", row["instance_ref"])


def test_ids_do_not_encode_class_or_tier() -> None:
    catalog = many_wells_catalog()
    result = build_tasks(catalog, synthetic_loader, BIG)
    refs = {t.instance_ref for t in result.tasks}
    assert not refs & {i.catalog_id for i in catalog}
    ids = [t.task_id for t in result.tasks]
    assert len(ids) == len(set(ids))


def test_task_source_returns_model_safe_data(tmp_path: Path) -> None:
    catalog, load = fixture_catalog(tmp_path / "raw")
    result = build_tasks(catalog, load, SMALL)
    source = CatalogTaskSource(catalog, load, SMALL.id_namespace)
    assert result.tasks
    for task in result.tasks:
        data = source.load(task)
        assert data.spec == task
        assert list(data.sensors.columns) and "class" not in data.sensors.columns
        np.testing.assert_array_equal(data.sensors.index.to_numpy()[:3], [0.0, 1.0, 2.0])


def test_manifest_lock_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    catalog = many_wells_catalog()
    result = build_tasks(catalog, synthetic_loader, BIG)
    out = tmp_path / "m"
    write_manifest(out, result, catalog, BIG)
    tasks, keys = check_manifest(out)
    assert tasks == result.tasks
    assert keys == result.keys
    lock = json.loads((out / LOCK_FILE).read_text("utf-8"))
    assert lock["catalog_commit_sha"] == catalog.commit_sha
    assert lock["files"][TASKS_FILE]["rows"] == len(result.tasks)

    tasks_path = out / TASKS_FILE
    original = tasks_path.read_bytes()
    tasks_path.write_bytes(original.replace(b'"dev"', b'"test"', 1))
    with pytest.raises(ManifestError, match="sha256"):
        check_manifest(out)
    tasks_path.write_bytes(original)
    check_manifest(out)
    (out / KEYS_FILE).unlink()
    with pytest.raises(ManifestError, match="missing"):
        check_manifest(out)


def test_custom_key_rule_flows_into_the_manifest() -> None:
    catalog = many_wells_catalog()

    def rule(labels: LabelSlice, instance_class: int) -> AnswerKey:
        return AnswerKey(instance_class, None if instance_class == 0 else 1.0)

    result = build_tasks(catalog, synthetic_loader, BIG, key_rule=rule)
    assert all(k.onset_s in (None, 1.0) for k in result.keys.values())


def test_check_command_verifies_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from well_bench.tasks.__main__ import main

    catalog = many_wells_catalog()
    out = tmp_path / "m"
    write_manifest(out, build_tasks(catalog, synthetic_loader, BIG), catalog, BIG)
    assert main(["check", str(out)]) == 0
    assert "ok:" in capsys.readouterr().out
    (out / TASKS_FILE).write_bytes(b"")
    assert main(["check", str(out)]) == 1
    assert "lock check failed" in capsys.readouterr().err


def test_per_well_cap_and_report_hold_and_shortfall_warns() -> None:
    catalog = many_wells_catalog()
    result = build_tasks(catalog, synthetic_loader, BIG)
    for split in ("dev", "test"):
        counts: dict[str, int] = {}
        for task in result.tasks:
            if task.split == split:
                well = catalog.get(result.sources[task.task_id]).well_id
                assert well is not None
                counts[well] = counts.get(well, 0) + 1
        assert max(counts.values()) <= BIG.splits.max_tasks_per_well
        assert result.report[split].wells == len(counts)
    assert result.warnings == ()
    short = dataclasses.replace(
        BIG, splits=dataclasses.replace(BIG.splits, test_tasks=40, min_test_wells=40)
    )
    warned = build_tasks(catalog, synthetic_loader, short).warnings
    assert any(w.startswith("test: built") for w in warned)
    assert any(w.startswith("test: spans") for w in warned)
