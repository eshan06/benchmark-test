from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from well_bench.data.fixtures import FixtureSpec, generate_instance
from well_bench.data.schema import SENSOR_COLUMNS
from well_bench.grading.keys import WindowKeyRule
from well_bench.tasks.models import AnswerKey
from well_bench.tasks.windows import (
    LabelSlice,
    WindowError,
    crop_window,
    find_window,
)

RULE = WindowKeyRule(pre_margin_s=20, post_margin_s=20)


def _find(frame: pd.DataFrame, cls: int, salt: str = "a", **kw: object) -> tuple[int, AnswerKey]:
    window, key = find_window(
        frame,
        cls,
        length_s=120,
        seed=1,
        salt=salt,
        key_rule=RULE,
        **kw,  # type: ignore[arg-type]
    )
    return window.start_s, key


def test_clock_shift_leaves_only_relative_seconds() -> None:
    frame = generate_instance(FixtureSpec(seed=2, event_class=1))
    window = crop_window(frame, 250, 120)
    index = window.sensors.index
    assert index.name == "t_s"
    assert not isinstance(index, pd.DatetimeIndex)
    assert list(index[:3]) == [0.0, 1.0, 2.0]
    assert index[-1] == 119.0
    assert list(window.sensors.columns) == list(SENSOR_COLUMNS)
    np.testing.assert_array_equal(
        window.sensors.to_numpy(), frame.iloc[250:370].loc[:, list(SENSOR_COLUMNS)].to_numpy()
    )
    assert "2017" not in repr(window.sensors.index) + repr(window.sensors.columns)


def test_crop_rejects_out_of_range_and_gaps() -> None:
    frame = generate_instance(FixtureSpec())
    with pytest.raises(WindowError):
        crop_window(frame, 550, 120)
    gappy = frame.drop(frame.index[300])
    with pytest.raises(WindowError):
        crop_window(gappy, 250, 120)


def test_key_points_at_the_first_transient_row() -> None:
    frame = generate_instance(FixtureSpec(seed=4, event_class=2))
    start, key = _find(frame, 2)
    assert key.event_type == 2
    assert key.onset_s is not None
    # Fixture layout: 30 unlabeled + 200 normal rows, then transient code 102.
    assert start + key.onset_s == 230
    assert frame["class"].iloc[start + int(key.onset_s)] == 102


def test_classes_without_transient_use_the_steady_code() -> None:
    frame = generate_instance(FixtureSpec(seed=4, event_class=3))
    start, key = _find(frame, 3)
    assert key.event_type == 3
    assert key.onset_s is not None
    assert frame["class"].iloc[start + int(key.onset_s)] == 3
    assert frame["class"].iloc[start + int(key.onset_s) - 1] == 0


def test_normal_window_has_no_onset_and_never_touches_unlabeled_rows() -> None:
    frame = generate_instance(FixtureSpec(seed=4, event_class=0))
    for n in range(40):
        start, key = _find(frame, 0, salt=f"n{n}")
        assert key == AnswerKey(0, None)
        assert start >= 30  # the first 30 rows are unlabeled


def test_windows_never_start_inside_an_unlabeled_onset() -> None:
    # The event begins right after an unlabeled head, so its onset is not observable.
    frame = generate_instance(FixtureSpec(event_class=1, unlabeled_head=30, normal_rows=0))
    assert frame["class"].iloc[:30].isna().all()
    assert frame["class"].iloc[30] == 101
    with pytest.raises(WindowError):
        _find(frame, 1)


def _with_gap(frame: pd.DataFrame, rows: slice) -> pd.DataFrame:
    labels = frame["class"].astype("Float64").copy()
    labels.iloc[rows] = np.nan
    out = frame.copy()
    out["class"] = labels.astype("Int16")
    return out


def test_an_unlabeled_gap_right_before_the_onset_drops_every_window() -> None:
    frame = _with_gap(generate_instance(FixtureSpec(seed=6, event_class=1)), slice(225, 230))
    with pytest.raises(WindowError):
        _find(frame, 1)


def test_an_unlabeled_gap_far_from_the_onset_is_allowed_outside_the_margin() -> None:
    frame = _with_gap(generate_instance(FixtureSpec(seed=6, event_class=1)), slice(100, 110))
    for n in range(30):
        start, key = _find(frame, 1, salt=f"g{n}")
        assert key.onset_s is not None
        onset = start + int(key.onset_s)
        assert not frame["class"].iloc[onset - 20 : onset].isna().any()


def test_window_choice_is_seeded_and_varies_with_salt() -> None:
    frame = generate_instance(FixtureSpec(seed=8, event_class=5))
    assert _find(frame, 5, salt="x") == _find(frame, 5, salt="x")
    starts = {_find(frame, 5, salt=f"s{n}")[0] for n in range(10)}
    assert len(starts) > 1
    start, _ = _find(frame, 5, salt="x")
    other, _ = _find(frame, 5, salt="x", exclude_starts=frozenset({start}))
    assert other != start


def test_key_rule_hook_can_be_replaced() -> None:
    frame = generate_instance(FixtureSpec(seed=8, event_class=5))

    def always(labels: LabelSlice, instance_class: int) -> AnswerKey:
        return AnswerKey(instance_class, 7.0)

    _, key = find_window(frame, 5, length_s=120, seed=1, salt="h", key_rule=always)
    assert key == AnswerKey(5, 7.0)
