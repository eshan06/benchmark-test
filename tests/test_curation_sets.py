"""Offline tests for the dev set, the held-out set and the committed v0 artifacts."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.tasks_helpers import many_wells_catalog, synthetic_loader
from well_bench.curation import manifest as cm
from well_bench.curation import sets, wording
from well_bench.curation.params import CurationRules
from well_bench.data.catalog import load_catalog
from well_bench.tasks.builder import BuildConfig
from well_bench.tasks.manifest import KEYS_FILE, LOCK_FILE, TASKS_FILE, check_manifest
from well_bench.tasks.splits import SplitConfig

ROOT = Path(__file__).resolve().parents[1]
SMALL = BuildConfig(
    seed=0,
    window_s=120,
    pre_margin_s=20,
    post_margin_s=20,
    pool_windows_per_instance=0,
    splits=SplitConfig(dev_tasks=4, min_dev_wells=2, test_tasks=6, min_test_wells=2),
)
RULES = CurationRules(min_live_sensors=3, min_pre_normal_rows=100, min_rows_after_onset=100)


def _fixture_manifest() -> tuple[cm.RealManifest, object]:
    catalog = many_wells_catalog(n_wells=12, per_well=6)
    return cm.curate(catalog, cm.measure_with(synthetic_loader), RULES), catalog


def test_dev_build_validates_and_rebuilds_byte_identically(tmp_path: Path) -> None:
    manifest, _ = _fixture_manifest()
    catalog = many_wells_catalog(n_wells=12, per_well=6)
    manifest_path = tmp_path / "m.json"
    cm.write(manifest_path, manifest)
    result, restricted, config = sets.build_dev(catalog, manifest, synthetic_loader, SMALL)
    dev_dir = tmp_path / "dev"
    sets.write_set(dev_dir, result, restricted, config, manifest_path)
    assert {t.split for t in result.tasks} == {"dev"}
    report = sets.validate_dev(
        catalog, manifest, synthetic_loader, dev_dir, manifest_path, config=SMALL
    )
    assert report.tasks == len(result.tasks) > 0
    assert report.oracle_passes == report.tasks
    lock = json.loads((dev_dir / LOCK_FILE).read_text("utf-8"))
    assert lock["curation_manifest_sha256"] == sets.cm_sha(manifest_path)


def test_validate_rejects_a_changed_manifest(tmp_path: Path) -> None:
    manifest, _ = _fixture_manifest()
    catalog = many_wells_catalog(n_wells=12, per_well=6)
    manifest_path = tmp_path / "m.json"
    cm.write(manifest_path, manifest)
    result, restricted, config = sets.build_dev(catalog, manifest, synthetic_loader, SMALL)
    sets.write_set(tmp_path / "dev", result, restricted, config, manifest_path)
    manifest_path.write_text(manifest_path.read_text("utf-8") + " ", encoding="utf-8")
    with pytest.raises(sets.ValidationError, match="curation manifest"):
        sets.validate_dev(
            catalog, manifest, synthetic_loader, tmp_path / "dev", manifest_path, config=SMALL
        )


def test_validate_rejects_tampered_tasks(tmp_path: Path) -> None:
    manifest, _ = _fixture_manifest()
    catalog = many_wells_catalog(n_wells=12, per_well=6)
    manifest_path = tmp_path / "m.json"
    cm.write(manifest_path, manifest)
    result, restricted, config = sets.build_dev(catalog, manifest, synthetic_loader, SMALL)
    dev_dir = tmp_path / "dev"
    sets.write_set(dev_dir, result, restricted, config, manifest_path)
    keys = dev_dir / KEYS_FILE
    keys.write_bytes(keys.read_bytes().replace(b'"onset_s":', b'"onset_s": 1e0,"x":', 1))
    with pytest.raises(Exception, match=r"sha256|keys|expected"):
        sets.validate_dev(catalog, manifest, synthetic_loader, dev_dir, manifest_path, config=SMALL)


def test_heldout_uses_other_wells_and_a_different_seed(tmp_path: Path) -> None:
    manifest, _ = _fixture_manifest()
    catalog = many_wells_catalog(n_wells=12, per_well=6)
    dev, _, _ = sets.build_dev(catalog, manifest, synthetic_loader, SMALL)
    avoid = sets.dev_wells(dev, catalog)
    held, usable, config = sets.build_heldout(
        catalog, manifest, synthetic_loader, seed=987654321, avoid_wells=avoid, base=SMALL
    )
    held_wells = sets.dev_wells(held, usable)
    assert held.tasks
    assert {t.split for t in held.tasks} == {"test"}
    assert not (held_wells & avoid)
    assert not ({t.task_id for t in held.tasks} & {t.task_id for t in dev.tasks})
    out = tmp_path / "held"
    sets.write_set(out, held, usable, config, None)
    tasks, keys = check_manifest(out)
    assert len(tasks) == len(keys) == len(held.tasks)


def test_new_private_seed_is_random() -> None:
    assert sets.new_private_seed() != sets.new_private_seed()


# ---- the committed v0 artifacts -------------------------------------------------------


def test_committed_dev_set_matches_its_lock_and_manifest() -> None:
    tasks, keys = check_manifest(ROOT / sets.DEV_DIR)
    manifest = cm.read(ROOT / sets.MANIFEST_PATH)
    catalog = load_catalog()
    cm.check_against_catalog(manifest, catalog)
    lock = json.loads((ROOT / sets.DEV_DIR / LOCK_FILE).read_text("utf-8"))
    assert lock["curation_manifest_sha256"] == sets.cm_sha(ROOT / sets.MANIFEST_PATH)
    assert 12 <= len(tasks) <= 18
    assert {t.split for t in tasks} == {"dev"}
    assert {t.tier for t in tasks} == {"real"}
    assert len({k.event_type for k in keys.values()}) >= 6
    assert lock["splits"]["dev"]["wells"] >= 8


def test_committed_manifest_hashes_all_come_from_the_pinned_catalog() -> None:
    manifest = cm.read(ROOT / sets.MANIFEST_PATH)
    catalog = load_catalog()
    assert manifest.entries
    assert all(len(e.sha256) == 64 for e in manifest.entries)
    assert all(e.stats.event_live >= manifest.rules.min_live_sensors for e in manifest.entries)
    assert all(catalog.get(e.catalog_id).tier == "real" for e in manifest.entries)


def test_task_wording_doc_is_current() -> None:
    assert (ROOT / "docs/task-wording.md").read_text("utf-8") == wording.render_doc()


def test_task_wording_lists_all_ten_event_types_and_hides_the_source() -> None:
    prompt = wording.render_prompt()
    assert all(f"{code}: " in prompt for code in range(10))
    assert "{" not in prompt
    for forbidden in ("3W", "dataset", "SIMULATED", "WELL-"):
        assert forbidden not in prompt


def _tracked_files() -> list[str]:
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        [git, "-C", str(ROOT), "ls-files"], check=True, capture_output=True, text=True
    )
    return out.stdout.splitlines()


def test_heldout_and_plots_are_git_ignored() -> None:
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text("utf-8").splitlines()}
    assert "/heldout/" in lines
    assert "/plots/" in lines


def test_no_held_out_or_test_keys_are_committed() -> None:
    tracked = _tracked_files()
    assert not [f for f in tracked if f.startswith(("heldout/", "plots/"))]
    dev_dir = sets.DEV_DIR.as_posix()
    key_files = [f for f in tracked if f.endswith(KEYS_FILE)]
    assert all(f.startswith(dev_dir) for f in key_files), key_files
    for name in tracked:
        if name.endswith((TASKS_FILE, KEYS_FILE, LOCK_FILE)):
            text = (ROOT / name).read_text("utf-8")
            assert '"split":"test"' not in text.replace(" ", ""), name
            assert '"split":"simulated"' not in text.replace(" ", ""), name
