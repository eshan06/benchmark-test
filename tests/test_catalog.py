from __future__ import annotations

import re
from typing import Any

import pytest

from well_bench.data.build_catalog import catalog_id_for, dumps
from well_bench.data.catalog import (
    CatalogError,
    load_catalog,
    load_catalog_text,
    parse_catalog,
    tier_of_filename,
    well_id_of_filename,
)


def test_committed_catalog_matches_the_dataset() -> None:
    catalog = load_catalog()
    assert len(catalog) == 2228
    assert (len(catalog.by_tier("real")), len(catalog.by_tier("simulated"))) == (1119, 1089)
    assert len(catalog.by_tier("drawn")) == 20
    assert re.fullmatch(r"[0-9a-f]{40}", catalog.commit_sha)
    assert {i.class_folder for i in catalog} == set(range(10))
    assert all(re.fullmatch(r"[0-9a-f]{64}", i.sha256) for i in catalog)
    assert all(i.size > 0 for i in catalog)


def test_ids_are_opaque_and_unique() -> None:
    catalog = load_catalog()
    assert len({i.catalog_id for i in catalog}) == len(catalog)
    for instance in catalog:
        assert re.fullmatch(r"w[0-9a-f]{11}", instance.catalog_id)
        assert instance.catalog_id == catalog_id_for(instance.raw_path)
        assert catalog.get(instance.catalog_id) is instance


def test_well_ids_only_on_real_instances() -> None:
    catalog = load_catalog()
    assert all((i.well_id is not None) == (i.tier == "real") for i in catalog)
    assert len({i.well_id for i in catalog.by_tier("real")}) >= 40


def test_unknown_id() -> None:
    with pytest.raises(CatalogError, match="unknown"):
        load_catalog().get("nope")


def test_dumps_round_trips() -> None:
    catalog = load_catalog()
    again = load_catalog_text(dumps(catalog))
    assert again.commit_sha == catalog.commit_sha
    assert again.instances == catalog.instances


def test_filename_helpers() -> None:
    assert tier_of_filename("WELL-00001_20170201010207.parquet") == "real"
    assert tier_of_filename("SIMULATED_00001.parquet") == "simulated"
    assert tier_of_filename("DRAWN_00001.parquet") == "drawn"
    assert well_id_of_filename("WELL-00001_20170201010207.parquet") == "WELL-00001"
    assert well_id_of_filename("SIMULATED_00001.parquet") is None
    with pytest.raises(CatalogError):
        tier_of_filename("other.parquet")


def _doc() -> dict[str, Any]:
    row = {
        "catalog_id": "wabc",
        "tier": "drawn",
        "class_folder": 1,
        "well_id": None,
        "raw_path": "dataset/1/DRAWN_1.parquet",
        "size": 5,
        "sha256": "b" * 64,
    }
    return {"format": 1, "commit_sha": "a" * 40, "instances": [row]}


def test_parse_rejects_malformed() -> None:
    assert len(parse_catalog(_doc())) == 1
    bad_format = _doc() | {"format": 2}
    with pytest.raises(CatalogError, match="format"):
        parse_catalog(bad_format)
    bad_tier = _doc()
    bad_tier["instances"][0]["tier"] = "weird"
    with pytest.raises(CatalogError, match="malformed"):
        parse_catalog(bad_tier)
    leaky = _doc()
    leaky["instances"][0]["well_id"] = "WELL-1"
    with pytest.raises(CatalogError, match="well_id"):
        parse_catalog(leaky)
    dup = _doc()
    dup["instances"] *= 2
    with pytest.raises(CatalogError, match="duplicate"):
        parse_catalog(dup)
    with pytest.raises(CatalogError, match="root"):
        parse_catalog([])
