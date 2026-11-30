from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from well_bench.data.fixtures import (
    FixtureSpec,
    generate_instance,
    write_fixture_set,
    write_instance,
)
from well_bench.data.load import SchemaError, is_one_hz, load_instance, normalize
from well_bench.data.schema import ALL_COLUMNS, SENSOR_COLUMNS


def test_schema_shape() -> None:
    frame = generate_instance()
    assert len(SENSOR_COLUMNS) == 27
    assert list(frame.columns) == list(ALL_COLUMNS)
    assert all(str(frame[c].dtype) == "float64" for c in SENSOR_COLUMNS)
    assert str(frame["class"].dtype) == "Int16"
    assert str(frame["state"].dtype) == "Int16"
    assert frame.index.name == "timestamp"
    assert is_one_hz(frame)


def test_generator_is_seeded() -> None:
    pd.testing.assert_frame_equal(
        generate_instance(FixtureSpec(seed=3)), generate_instance(FixtureSpec(seed=3))
    )
    other = generate_instance(FixtureSpec(seed=4))
    assert not generate_instance(FixtureSpec(seed=3))["P-PDG"].equals(other["P-PDG"])


def test_round_trip_preserves_everything(tmp_path: Path) -> None:
    frame = generate_instance(FixtureSpec(seed=7, event_class=2))
    path = tmp_path / "x.parquet"
    write_instance(frame, path)
    loaded = load_instance(path)
    pd.testing.assert_frame_equal(loaded, frame, check_freq=False)


def test_quirks_survive_round_trip(tmp_path: Path) -> None:
    spec = FixtureSpec(event_class=2)
    path = tmp_path / "x.parquet"
    write_instance(generate_instance(spec), path)
    loaded = load_instance(path)
    for name in spec.nan_sensors:
        assert loaded[name].isna().all()
    frozen = loaded["P-TPT"].iloc[spec.frozen_start : spec.frozen_start + spec.frozen_rows]
    assert frozen.nunique() == 1
    assert loaded["class"].iloc[: spec.unlabeled_head].isna().all()
    assert loaded["state"].iloc[: spec.unlabeled_head].isna().all()
    assert set(loaded["class"].dropna().unique()) == {0, 102, 2}
    assert loaded["P-PDG"].notna().all()


@pytest.mark.parametrize("event_class", [3, 4])
def test_classes_without_transient_have_none(event_class: int) -> None:
    codes = set(generate_instance(FixtureSpec(event_class=event_class))["class"].dropna().unique())
    assert codes == {0, event_class}


def test_normal_instance_has_only_normal_code() -> None:
    codes = set(generate_instance(FixtureSpec(event_class=0))["class"].dropna().unique())
    assert codes == {0}


def test_spec_validation() -> None:
    with pytest.raises(ValueError, match="event_class"):
        generate_instance(FixtureSpec(event_class=12))
    with pytest.raises(ValueError, match="fit"):
        generate_instance(FixtureSpec(n_rows=100))


def test_normalize_rejects_bad_frames() -> None:
    frame = generate_instance()
    with pytest.raises(SchemaError, match="missing"):
        normalize(frame.drop(columns=["QGL"]))
    with pytest.raises(SchemaError, match="extra"):
        normalize(frame.assign(bonus=1.0))
    with pytest.raises(SchemaError, match="DatetimeIndex"):
        normalize(frame.reset_index(drop=True))
    with pytest.raises(SchemaError, match="increasing"):
        normalize(frame.iloc[::-1])


def test_fixture_set_matches_its_catalog(tmp_path: Path) -> None:
    from well_bench.data.download import ensure_instance

    catalog = write_fixture_set(tmp_path)
    assert {i.tier for i in catalog} == {"real", "simulated", "drawn"}
    for instance in catalog:
        path = ensure_instance(catalog, instance, tmp_path)
        assert load_instance(path).shape[1] == 29
