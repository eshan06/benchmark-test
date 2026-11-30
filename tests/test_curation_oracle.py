"""The oracle answer is graded by the real grader with the task set's tolerance."""

from __future__ import annotations

from well_bench.curation.oracle import oracle_answer, oracle_passes, task_set_grader
from well_bench.curation.params import ONSET_TOLERANCE_S
from well_bench.tasks.models import Answer, AnswerKey


def test_task_set_grader_uses_the_task_set_tolerance() -> None:
    assert task_set_grader().config.onset_tolerance_s == ONSET_TOLERANCE_S


def test_oracle_passes_event_and_normal_keys() -> None:
    assert oracle_passes(AnswerKey(0, None))
    assert oracle_passes(AnswerKey(3, 450.0))


def test_strict_pass_boundary_is_the_task_set_tolerance() -> None:
    grader = task_set_grader()
    key = AnswerKey(1, 400.0)
    near = Answer(1, 400.0 + ONSET_TOLERANCE_S)
    far = Answer(1, 400.0 + ONSET_TOLERANCE_S + 1)
    assert grader.evaluate(near, key).strict_pass
    assert not grader.evaluate(far, key).strict_pass
    assert oracle_answer(key) == Answer(1, 400.0)
