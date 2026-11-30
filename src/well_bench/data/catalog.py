"""Catalog of the pinned 3W instances.

The catalog is a generated JSON file committed next to this module.
It lists every Parquet instance of the dataset at one pinned commit, keyed by an opaque
catalog ID, with the size and sha256 of each file.
Folder and file names of the raw dataset leak the answer (class folder, simulated or
real), so `raw_path` and `well_id` are internal and must never be shown to a model.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Literal, cast

Tier = Literal["real", "simulated", "drawn"]
TIERS: tuple[Tier, ...] = ("real", "simulated", "drawn")

CATALOG_FORMAT = 1
RAW_FILE_PREFIXES: Mapping[str, Tier] = {
    "WELL-": "real",
    "SIMULATED_": "simulated",
    "DRAWN_": "drawn",
}
_CATALOG_RESOURCE = "catalog.json"


class CatalogError(ValueError):
    """The catalog file is malformed or a lookup failed."""


@dataclass(frozen=True, slots=True)
class Instance:
    """One 3W Parquet instance."""

    catalog_id: str
    tier: Tier
    class_folder: int
    well_id: str | None
    raw_path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True, eq=False)
class Catalog:
    """All instances at one pinned 3W commit."""

    commit_sha: str
    instances: tuple[Instance, ...]
    _index: dict[str, Instance] | None = field(default=None, init=False, repr=False)

    def __len__(self) -> int:
        return len(self.instances)

    def __iter__(self) -> Iterator[Instance]:
        return iter(self.instances)

    def get(self, catalog_id: str) -> Instance:
        try:
            return self._by_id()[catalog_id]
        except KeyError:
            raise CatalogError(f"unknown catalog id: {catalog_id!r}") from None

    def by_tier(self, tier: Tier) -> tuple[Instance, ...]:
        return tuple(i for i in self.instances if i.tier == tier)

    def _by_id(self) -> dict[str, Instance]:
        index = self._index
        if index is None:
            index = {i.catalog_id: i for i in self.instances}
            object.__setattr__(self, "_index", index)
        return index


def tier_of_filename(filename: str) -> Tier:
    """Return the tier encoded in a raw 3W file name."""
    for prefix, tier in RAW_FILE_PREFIXES.items():
        if filename.startswith(prefix):
            return tier
    raise CatalogError(f"cannot determine tier of {filename!r}")


def well_id_of_filename(filename: str) -> str | None:
    """Return the well ID of a real-instance file name, or None for other tiers."""
    if tier_of_filename(filename) != "real":
        return None
    return filename.split("_", 1)[0]


def parse_catalog(data: object) -> Catalog:
    """Validate decoded catalog JSON and build a `Catalog`."""
    if not isinstance(data, dict):
        raise CatalogError("catalog root must be an object")
    root = cast("dict[str, object]", data)
    if root.get("format") != CATALOG_FORMAT:
        raise CatalogError(f"unsupported catalog format: {root.get('format')!r}")
    commit_sha, rows = root.get("commit_sha"), root.get("instances")
    if not isinstance(commit_sha, str) or not isinstance(rows, list):
        raise CatalogError("catalog needs string commit_sha and list instances")
    instances = tuple(_parse_instance(row) for row in cast("list[object]", rows))
    if len({i.catalog_id for i in instances}) != len(instances):
        raise CatalogError("duplicate catalog ids")
    return Catalog(commit_sha=commit_sha, instances=instances)


def _parse_instance(row: object) -> Instance:
    if not isinstance(row, dict):
        raise CatalogError("instance must be an object")
    r = cast("dict[str, object]", row)
    catalog_id, tier, folder = r.get("catalog_id"), r.get("tier"), r.get("class_folder")
    well_id, raw_path, size, sha = (
        r.get("well_id"),
        r.get("raw_path"),
        r.get("size"),
        r.get("sha256"),
    )
    if not (
        isinstance(catalog_id, str)
        and tier in TIERS
        and isinstance(folder, int)
        and (well_id is None or isinstance(well_id, str))
        and isinstance(raw_path, str)
        and isinstance(size, int)
        and isinstance(sha, str)
        and len(sha) == 64
    ):
        raise CatalogError(f"malformed instance row: {row!r}")
    if (tier == "real") != (well_id is not None):
        raise CatalogError(f"well_id must be set exactly for real instances: {catalog_id}")
    return Instance(
        catalog_id=catalog_id,
        tier=tier,
        class_folder=folder,
        well_id=well_id,
        raw_path=raw_path,
        size=size,
        sha256=sha,
    )


def load_catalog_text(text: str) -> Catalog:
    """Parse catalog JSON text."""
    return parse_catalog(json.loads(text))


@cache
def load_catalog() -> Catalog:
    """Load the committed catalog shipped with the package."""
    text = resources.files("well_bench.data").joinpath(_CATALOG_RESOURCE).read_text("utf-8")
    return load_catalog_text(text)
