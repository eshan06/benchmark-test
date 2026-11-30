"""The oracle answer and a provisional strict pass rule.

The M3 grader has not landed yet, so the pass rule here is a stand-in with the same shape as
the plan's headline pass: right event type and, for an event, an onset within the tolerance.
Once M3 is merged, `provisional_pass` should be replaced by the grader's strict pass.
"""

from __future__ import annotations

from well_bench.curation.params import ONSET_TOLERANCE_S
from well_bench.tasks.models import Answer, AnswerKey


def oracle_answer(key: AnswerKey) -> Answer:
    """The answer a perfect solver submits."""
    return Answer(event_type=key.event_type, onset_s=key.onset_s)


def provisional_pass(
    answer: Answer, key: AnswerKey, tolerance_s: float = ONSET_TOLERANCE_S
) -> bool:
    if answer.event_type != key.event_type:
        return False
    if key.onset_s is None:
        return answer.onset_s is None
    return answer.onset_s is not None and abs(answer.onset_s - key.onset_s) <= tolerance_s
