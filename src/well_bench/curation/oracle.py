"""The oracle answer and the task-set grader.

The oracle submits each task's own key; validation checks it with the grader's real strict pass,
configured with the task set's tolerance.
"""

from __future__ import annotations

from well_bench.curation.params import ONSET_TOLERANCE_S
from well_bench.grading import GraderConfig, WellGrader
from well_bench.tasks.models import Answer, AnswerKey


def task_set_grader() -> WellGrader:
    """The grader of task set v0: library defaults except the onset tolerance."""
    return WellGrader(GraderConfig(onset_tolerance_s=ONSET_TOLERANCE_S))


def oracle_answer(key: AnswerKey) -> Answer:
    """The answer a perfect solver submits."""
    return Answer(event_type=key.event_type, onset_s=key.onset_s)


def oracle_passes(key: AnswerKey, grader: WellGrader | None = None) -> bool:
    """Whether the oracle answer for `key` earns the grader's strict pass."""
    return (grader or task_set_grader()).evaluate(oracle_answer(key), key).strict_pass
