from __future__ import annotations

import pytest

from well_bench.grading import (
    DEFAULT_ONSET_TOLERANCE_S,
    Grade,
    GraderConfig,
    WellGrader,
    malformed,
)
from well_bench.tasks.models import Answer, AnswerKey, FieldScores, Grader, ModelError

GRADER = WellGrader()
EVENT_KEY = AnswerKey(2, 600.0)
NORMAL_KEY = AnswerKey(0, None)


def _grade(event: int, onset: float | None, key: AnswerKey = EVENT_KEY) -> Grade:
    return GRADER.evaluate(Answer(event, onset), key)


def test_grader_satisfies_the_m2_protocol() -> None:
    grader: Grader = WellGrader()
    assert grader.grade(Answer(2, 600.0), EVENT_KEY) == FieldScores(1.0, 1.0)


def test_default_tolerance_is_provisional_but_makes_uniform_guesses_rare() -> None:
    assert GraderConfig().onset_tolerance_s == DEFAULT_ONSET_TOLERANCE_S
    window = 1800
    hits = sum(abs(guess - 900) <= DEFAULT_ONSET_TOLERANCE_S for guess in range(window))
    assert hits / window < 0.04


def test_strict_pass_needs_both_fields() -> None:
    assert _grade(2, 600).strict_pass
    assert not _grade(2, 700).strict_pass
    assert not _grade(3, 600).strict_pass
    assert _grade(0, None, NORMAL_KEY).strict_pass
    assert not _grade(0, 10, NORMAL_KEY).strict_pass


def test_per_field_scores_are_independent() -> None:
    assert _grade(3, 600).scores == FieldScores(0.0, 1.0)
    assert _grade(2, 0).scores == FieldScores(1.0, 0.0)
    assert _grade(2, None).scores == FieldScores(1.0, 0.0)


def test_onset_is_symmetric_and_the_tolerance_is_inclusive() -> None:
    assert _grade(2, 570).scores.onset == 1.0
    assert _grade(2, 630).scores.onset == 1.0
    assert _grade(2, 569).scores.onset == 0.0
    assert _grade(2, 631).scores.onset == 0.0
    assert _grade(2, 590).reward == _grade(2, 610).reward
    assert _grade(2, 500).reward == pytest.approx(_grade(2, 700).reward)


def test_reward_is_gated_by_event_type() -> None:
    assert _grade(3, 600).reward == 0.0
    assert _grade(0, None).reward == 0.0
    assert _grade(0, None, NORMAL_KEY).reward == 1.0
    assert _grade(5, None, NORMAL_KEY).reward == 0.0


def test_reward_decays_monotonically_with_onset_distance() -> None:
    rewards = [_grade(2, 600 + d).reward for d in range(0, 400, 5)]
    assert rewards == sorted(rewards, reverse=True)
    assert rewards[0] == 1.0
    assert rewards[-1] == 0.5  # event credit only
    assert all(0.0 <= r <= 1.0 for r in rewards)
    assert len(set(rewards)) > 5


def test_reward_is_one_exactly_when_the_answer_passes_strictly() -> None:
    for event in range(10):
        for onset in (None, 0, 300, 570, 600, 631, 900):
            grade = _grade(event, onset)
            assert (grade.reward == 1.0) == grade.strict_pass


def test_onset_error_is_reported_only_when_both_onsets_exist() -> None:
    assert _grade(2, 640).onset_error_s == 40.0
    assert _grade(2, None).onset_error_s is None
    assert _grade(0, 5, NORMAL_KEY).onset_error_s is None


def test_custom_config_changes_scores() -> None:
    tight = WellGrader(GraderConfig(onset_tolerance_s=5.0, onset_decay_s=10.0, event_weight=0.25))
    grade = tight.evaluate(Answer(2, 610.0), EVENT_KEY)
    assert grade.scores == FieldScores(1.0, 0.0)
    assert grade.reward == pytest.approx(0.25 + 0.75 * 0.5)


def test_config_validation() -> None:
    for bad in (
        {"onset_tolerance_s": -1.0},
        {"onset_tolerance_s": float("nan")},
        {"onset_decay_s": 0.0},
        {"onset_decay_s": float("inf")},
        {"event_weight": 0.0},
        {"event_weight": 1.0},
    ):
        with pytest.raises(ModelError):
            GraderConfig(**bad)


def test_grade_raw_scores_malformed_submissions_zero() -> None:
    grade = GRADER.grade_raw("maybe 2, around 600", EVENT_KEY)
    assert grade == malformed(grade.parse_error or "")
    assert not grade.parsed
    assert grade.reward == 0.0
    assert not grade.strict_pass
    assert GRADER.grade_raw({"event_type": 2, "onset_s": 600}, EVENT_KEY).strict_pass


def test_grading_is_deterministic() -> None:
    first = [_grade(e, o) for e in range(10) for o in (None, 0, 600, 650)]
    second = [_grade(e, o) for e in range(10) for o in (None, 0, 600, 650)]
    assert first == second
