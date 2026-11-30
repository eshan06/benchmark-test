from __future__ import annotations

import numpy as np
import pytest

from well_bench.data.fixtures import FixtureSpec, generate_instance
from well_bench.grading import WindowKeyRule, allowed_codes, onset_code
from well_bench.tasks.models import AnswerKey
from well_bench.tasks.windows import LabelSlice, find_window

RULE = WindowKeyRule(pre_margin_s=20, post_margin_s=20)


def _slice(*runs: tuple[float, int]) -> LabelSlice:
    codes = np.concatenate([np.full(n, c) for c, n in runs]).astype("float64")
    return LabelSlice(codes, np.zeros_like(codes))


NAN = float("nan")


def test_onset_codes_follow_the_class() -> None:
    assert {c: onset_code(c) for c in (1, 2, 5, 6, 7, 8, 9)} == {
        1: 101,
        2: 102,
        5: 105,
        6: 106,
        7: 107,
        8: 108,
        9: 109,
    }
    assert onset_code(3) == 3
    assert onset_code(4) == 4
    for bad in (0, 10, -1):
        with pytest.raises(ValueError):
            onset_code(bad)


def test_allowed_codes() -> None:
    assert allowed_codes(0) == {0}
    assert allowed_codes(3) == {0, 3}
    assert allowed_codes(4) == {0, 4}
    assert allowed_codes(6) == {0, 6, 106}


def test_margins_must_be_positive_and_class_in_range() -> None:
    with pytest.raises(ValueError):
        WindowKeyRule(pre_margin_s=0)
    with pytest.raises(ValueError):
        WindowKeyRule(post_margin_s=0)
    with pytest.raises(ValueError):
        RULE(_slice((0, 100)), 10)


def test_normal_window_needs_every_row_labeled_normal() -> None:
    assert RULE(_slice((0, 100)), 0) == AnswerKey(0, None)
    assert RULE(_slice((0, 50), (NAN, 1), (0, 49)), 0) is None
    assert RULE(_slice((0, 50), (101, 50)), 0) is None


def test_event_onset_is_the_first_transient_row() -> None:
    key = RULE(_slice((0, 40), (101, 5), (1, 55)), 1)
    assert key == AnswerKey(1, 40.0)


def test_classes_three_and_four_start_at_the_steady_code() -> None:
    assert RULE(_slice((0, 40), (3, 60)), 3) == AnswerKey(3, 40.0)
    assert RULE(_slice((0, 40), (4, 60)), 4) == AnswerKey(4, 40.0)
    # A transient code is not part of those classes.
    assert RULE(_slice((0, 40), (103, 5), (3, 55)), 3) is None


def test_onset_next_to_an_unlabeled_stretch_is_rejected() -> None:
    assert RULE(_slice((0, 40), (NAN, 1), (101, 59)), 1) is None
    assert RULE(_slice((NAN, 40), (101, 60)), 1) is None
    # An unlabeled stretch beyond the margin does not hide the onset.
    assert RULE(_slice((NAN, 10), (0, 40), (101, 50)), 1) == AnswerKey(1, 50.0)


def test_unlabeled_gap_right_after_the_onset_is_fine() -> None:
    assert RULE(_slice((0, 40), (101, 1), (NAN, 59)), 1) == AnswerKey(1, 40.0)


def test_inconsistent_or_partial_labels_are_rejected() -> None:
    assert RULE(_slice((0, 100)), 3) is None  # no event row
    assert RULE(_slice((105, 100)), 5) is None  # starts mid-transient
    assert RULE(_slice((0, 30), (5, 10), (105, 60)), 5) is None  # steady before transient
    assert RULE(_slice((0, 40), (101, 60), (2, 10)), 1) is None  # foreign code
    assert RULE(_slice((0, 40), (3, 60)), 1) is None  # wrong class entirely


def test_margins_are_inclusive_bounds() -> None:
    assert RULE(_slice((0, 19), (101, 81)), 1) is None
    assert RULE(_slice((0, 20), (101, 80)), 1) == AnswerKey(1, 20.0)
    assert RULE(_slice((0, 80), (101, 19)), 1) is None
    assert RULE(_slice((0, 80), (101, 20)), 1) == AnswerKey(1, 80.0)


@pytest.mark.parametrize("event_class", range(10))
def test_every_class_keys_correctly_on_fixtures(event_class: int) -> None:
    frame = generate_instance(FixtureSpec(seed=event_class, event_class=event_class))
    codes = frame["class"].to_numpy(dtype="float64", na_value=np.nan)
    for n in range(15):
        window, key = find_window(
            frame, event_class, length_s=120, seed=3, salt=f"k{n}", key_rule=RULE
        )
        assert key.event_type == event_class
        rows = codes[window.start_s : window.end_s]
        if event_class == 0:
            assert key.onset_s is None
            assert not np.isnan(rows).any()
            continue
        assert key.onset_s is not None
        onset = int(key.onset_s)
        assert rows[onset] == onset_code(event_class)
        assert (np.isnan(rows[:onset]) | (rows[:onset] == 0)).all()
        assert (rows[onset - 20 : onset] == 0).all()
