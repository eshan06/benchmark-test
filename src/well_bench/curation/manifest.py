"""The curated real-instance manifest.

One entry per real instance that passes the inclusion rules, with the file hash from the
pinned catalog and the measurements the decision was based on.
The manifest is committed; `restrict_catalog` turns it back into a catalog for the builder.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd

from well_bench.curation.measure import InstanceStats, measure_frame
from well_bench.curation.params import CurationRules
from well_bench.data.catalog import Catalog, Instance

MANIFEST_FORMAT = 1
MANIFEST_FILE = "real_manifest.json"

Reason = str
REASONS: tuple[Reason, ...] = (
    "onset_unlabeled",
    "too_few_live_sensors",
    "too_little_normal_before_onset",
    "ends_before_event",
    "too_little_normal_data",
)


class CurationError(ValueError):
    """The manifest is malformed or disagrees with the pinned catalog."""


def exclusion_reason(
    instance_class: int, stats: InstanceStats, rules: CurationRules
) -> Reason | None:
    """Why an instance is left out, or None if it is included."""
    if instance_class == 0:
        if stats.live < rules.min_live_sensors:
            return "too_few_live_sensors"
        if stats.rows - stats.class_nan_rows < rules.min_normal_rows:
            return "too_little_normal_data"
        return None
    if stats.onset_row is None:
        return "onset_unlabeled"
    if stats.pre_normal_rows == 0 and stats.onset_row == stats.class_nan_rows:
        return "onset_unlabeled"  # labels begin mid-event, so the onset itself is not labeled
    if stats.event_live < rules.min_live_sensors:
        return "too_few_live_sensors"
    if stats.pre_normal_rows < rules.min_pre_normal_rows:
        return "too_little_normal_before_onset"
    if stats.rows_after_onset < rules.min_rows_after_onset:
        return "ends_before_event"
    return None


@dataclass(frozen=True, slots=True)
class Entry:
    catalog_id: str
    sha256: str
    class_folder: int
    well_id: str
    stats: InstanceStats

    def to_dict(self) -> dict[str, object]:
        return {
            "catalog_id": self.catalog_id,
            "sha256": self.sha256,
            "class_folder": self.class_folder,
            "well_id": self.well_id,
            **self.stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, row: dict[str, object]) -> Entry:
        fields = dict(row)
        try:
            head = {k: fields.pop(k) for k in ("catalog_id", "sha256", "class_folder", "well_id")}
            stats = InstanceStats(**cast("dict[str, Any]", fields))
        except (KeyError, TypeError) as error:
            raise CurationError(f"malformed manifest entry: {row!r}") from error
        return cls(
            catalog_id=cast("str", head["catalog_id"]),
            sha256=cast("str", head["sha256"]),
            class_folder=cast("int", head["class_folder"]),
            well_id=cast("str", head["well_id"]),
            stats=stats,
        )


@dataclass(frozen=True, slots=True)
class RealManifest:
    catalog_commit_sha: str
    rules: CurationRules
    entries: tuple[Entry, ...]
    excluded: dict[str, int]

    def ids(self) -> frozenset[str]:
        return frozenset(e.catalog_id for e in self.entries)


def curate(
    catalog: Catalog,
    measure: Callable[[Instance], InstanceStats],
    rules: CurationRules | None = None,
) -> RealManifest:
    """Apply `rules` to every real instance of `catalog`."""
    rules = rules or CurationRules()
    entries: list[Entry] = []
    excluded: Counter[str] = Counter()
    for instance in sorted(catalog.by_tier("real"), key=lambda i: i.catalog_id):
        assert instance.well_id is not None
        stats = measure(instance)
        reason = exclusion_reason(instance.class_folder, stats, rules)
        if reason is not None:
            excluded[reason] += 1
            continue
        entries.append(
            Entry(
                instance.catalog_id,
                instance.sha256,
                instance.class_folder,
                instance.well_id,
                stats,
            )
        )
    return RealManifest(catalog.commit_sha, rules, tuple(entries), dict(sorted(excluded.items())))


def measure_with(load: Callable[[Instance], pd.DataFrame]) -> Callable[[Instance], InstanceStats]:
    return lambda instance: measure_frame(load(instance), instance.class_folder)


def render(manifest: RealManifest) -> str:
    from dataclasses import asdict

    body = {
        "format": MANIFEST_FORMAT,
        "catalog_commit_sha": manifest.catalog_commit_sha,
        "rules": asdict(manifest.rules),
        "excluded": manifest.excluded,
        "entries": [e.to_dict() for e in manifest.entries],
    }
    return json.dumps(body, sort_keys=True, indent=1) + "\n"


def parse(text: str) -> RealManifest:
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        raise CurationError("unsupported manifest format")
    try:
        return RealManifest(
            catalog_commit_sha=str(data["catalog_commit_sha"]),
            rules=CurationRules(**data["rules"]),
            entries=tuple(Entry.from_dict(row) for row in data["entries"]),
            excluded={str(k): int(v) for k, v in data["excluded"].items()},
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CurationError(f"malformed manifest: {error}") from error


def write(path: Path, manifest: RealManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(manifest), encoding="utf-8")


def read(path: Path) -> RealManifest:
    return parse(path.read_text("utf-8"))


def check_against_catalog(manifest: RealManifest, catalog: Catalog) -> None:
    """Every entry must exist in the pinned catalog with the same hash, class and well."""
    if manifest.catalog_commit_sha != catalog.commit_sha:
        raise CurationError("manifest was curated at a different catalog commit")
    for entry in manifest.entries:
        instance = catalog.get(entry.catalog_id)
        same = (instance.sha256, instance.class_folder, instance.well_id) == (
            entry.sha256,
            entry.class_folder,
            entry.well_id,
        )
        if instance.tier != "real" or not same:
            raise CurationError(f"manifest entry {entry.catalog_id} disagrees with the catalog")


def restrict_catalog(catalog: Catalog, keep: Iterable[str]) -> Catalog:
    """A catalog holding only the given real instances (simulated and drawn are dropped)."""
    wanted = frozenset(keep)
    return Catalog(
        commit_sha=catalog.commit_sha,
        instances=tuple(i for i in catalog.instances if i.catalog_id in wanted),
    )
