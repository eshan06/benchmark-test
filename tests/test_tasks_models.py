from __future__ import annotations

import pytest

from well_bench.tasks.models import Answer, AnswerKey, FieldScores, ModelError, TaskSpec


def _spec(**over: object) -> TaskSpec:
    row: dict[str, object] = {
        "task_id": "t1",
        "instance_ref": "i1",
        "tier": "real",
        "split": "dev",
        "window_start_s": 100,
        "window_end_s": 220,
        "clock_shift_s": 100,
        "question_type": "event_and_onset",
        "corruption_seed": None,
    }
    row.update(over)
    return TaskSpec.from_dict(row)


def test_task_spec_round_trip() -> None:
    spec = _spec(corruption_seed=3)
    assert TaskSpec.from_dict(spec.to_dict()) == spec
    assert spec.window_length_s == 120


@pytest.mark.parametrize(
    "over",
    [
        {"tier": "fake"},
        {"split": "nope"},
        {"split": "simulated"},  # real tier with a non-real split
        {"window_end_s": 100},
        {"window_start_s": -1, "clock_shift_s": -1},
        {"clock_shift_s": 5},
        {"window_start_s": 1.5},
        {"window_start_s": True},
        {"question_type": "other"},
        {"corruption_seed": "x"},
        {"task_id": ""},
    ],
)
def test_task_spec_rejects_bad_rows(over: dict[str, object]) -> None:
    with pytest.raises(ModelError):
        _spec(**over)


def test_task_spec_rejects_unknown_and_missing_keys() -> None:
    row = _spec().to_dict()
    with pytest.raises(ModelError):
        TaskSpec.from_dict({**row, "well": "WELL-1"})
    del row["tier"]
    with pytest.raises(ModelError):
        TaskSpec.from_dict(row)


def test_answer_validation() -> None:
    assert Answer(3, 12.5).onset_s == 12.5
    assert Answer(0, None).onset_s is None
    for bad in (-1, 10, True, 2.0):
        with pytest.raises(ModelError):
            Answer(bad, None)  # type: ignore[arg-type]
    for onset in (float("nan"), float("inf"), "5"):
        with pytest.raises(ModelError):
            Answer(1, onset)  # type: ignore[arg-type]


def test_answer_key_ties_onset_to_event() -> None:
    assert AnswerKey(0, None).to_dict() == {"event_type": 0, "onset_s": None}
    with pytest.raises(ModelError):
        AnswerKey(0, 4.0)
    with pytest.raises(ModelError):
        AnswerKey(2, None)
    assert AnswerKey.from_dict(AnswerKey(2, 4.0).to_dict()) == AnswerKey(2, 4.0)
    assert Answer.from_dict({"event_type": 2, "onset_s": 4}) == Answer(2, 4.0)


def test_field_scores_bounds() -> None:
    FieldScores(1.0, 0.0)
    with pytest.raises(ModelError):
        FieldScores(1.5, 0.0)
