"""The deterministic grader: per-field scores, the strict pass and the gated RL reward.

No model, judge or randomness is involved: the same answer and key always give the same
result.

Per-field scores (each 0 or 1):

* event type: 1 when it equals the key's event type exactly.
* onset: 1 when the answer's onset is within `onset_tolerance_s` seconds of the key's
  (inclusive).
  A normal key has no onset, and then the field is 1 exactly when the answer has none either.
  An event key with no onset in the answer scores 0.
  The field is scored on its own, whatever the event type, so it stays a clean diagnostic.

Strict pass (the headline metric): both fields are 1.

Reward (the gated partial credit for RL), in [0, 1]:

    reward = event_weight * E + onset_weight * E * onset_credit

where `E` is the event-type score.
The onset credit only counts when the event type is right (the gate), so guessing a
plausible onset never pays for a wrong event type.
Within the tolerance the credit is 1; beyond it, it decays linearly to 0 over
`onset_decay_s` more seconds.
A normal key's credit is 1 for a null onset and 0 otherwise, with no decay.
A reward of 1 therefore needs exactly the strict pass.

`DEFAULT_ONSET_TOLERANCE_S` is PROVISIONAL.
It is chosen so a uniform guess over a default 1800 s window rarely lands inside it
(61 of 1800 whole-second guesses, under 4%).
The task set milestone will measure real onsets (how sharp the labeled transition is, how
far the sensors lag it) and set the final value; scores only depend on it through
`GraderConfig`, so the change is one parameter.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from well_bench.grading.parsing import ParseError, parse_answer
from well_bench.tasks.models import Answer, AnswerKey, FieldScores, ModelError

DEFAULT_ONSET_TOLERANCE_S = 30.0  # provisional, see the module docstring
DEFAULT_ONSET_DECAY_S = 120.0
DEFAULT_EVENT_WEIGHT = 0.5


@dataclass(frozen=True, slots=True)
class GraderConfig:
    """Grading parameters; the defaults are provisional until the task set milestone."""

    onset_tolerance_s: float = DEFAULT_ONSET_TOLERANCE_S
    onset_decay_s: float = DEFAULT_ONSET_DECAY_S
    event_weight: float = DEFAULT_EVENT_WEIGHT

    def __post_init__(self) -> None:
        if not (math.isfinite(self.onset_tolerance_s) and self.onset_tolerance_s >= 0):
            raise ModelError("onset_tolerance_s must be a finite number >= 0")
        if not (math.isfinite(self.onset_decay_s) and self.onset_decay_s > 0):
            raise ModelError("onset_decay_s must be a finite number > 0")
        if not 0.0 < self.event_weight < 1.0:
            raise ModelError("event_weight must be strictly between 0 and 1")


@dataclass(frozen=True, slots=True)
class Grade:
    """Everything the grader says about one submission.

    `scores` are the per-field scores, `strict_pass` the headline metric and `reward` the
    gated partial credit; `onset_error_s` is the absolute onset distance when both the answer
    and the key have an onset.
    `parse_error` is set (and everything else zero) when the submission was malformed.
    """

    scores: FieldScores
    strict_pass: bool
    reward: float
    onset_error_s: float | None = None
    parse_error: str | None = None

    @property
    def parsed(self) -> bool:
        return self.parse_error is None


FAILED_SCORES = FieldScores(event_type=0.0, onset=0.0)


def malformed(reason: str) -> Grade:
    """The grade of a submission that is not exactly one well-formed answer."""
    return Grade(FAILED_SCORES, strict_pass=False, reward=0.0, parse_error=reason)


@dataclass(frozen=True, slots=True)
class WellGrader:
    """Deterministic grader; satisfies the `Grader` protocol (`grade`) and adds the rest."""

    config: GraderConfig = GraderConfig()

    def grade(self, answer: Answer, key: AnswerKey) -> FieldScores:
        """Per-field scores of a parsed answer against its key."""
        return self.evaluate(answer, key).scores

    def evaluate(self, answer: Answer, key: AnswerKey) -> Grade:
        """Scores, strict pass and gated reward of a parsed answer."""
        event = 1.0 if answer.event_type == key.event_type else 0.0
        error = _onset_error(answer, key)
        if key.onset_s is None or answer.onset_s is None:
            within = 1.0 if key.onset_s is None and answer.onset_s is None else 0.0
            credit = within
        else:
            assert error is not None
            within = 1.0 if error <= self.config.onset_tolerance_s else 0.0
            credit = self._onset_credit(error)
        weight = self.config.event_weight
        reward = weight * event + (1.0 - weight) * event * credit
        return Grade(
            scores=FieldScores(event_type=event, onset=within),
            strict_pass=event == 1.0 and within == 1.0,
            reward=reward,
            onset_error_s=error,
        )

    def grade_raw(self, raw: str | Mapping[str, object], key: AnswerKey) -> Grade:
        """Parse a raw submission strictly, then grade it; malformed input scores zero."""
        try:
            answer = parse_answer(raw)
        except ParseError as exc:
            return malformed(str(exc))
        return self.evaluate(answer, key)

    def _onset_credit(self, error_s: float) -> float:
        excess = error_s - self.config.onset_tolerance_s
        if excess <= 0:
            return 1.0
        return max(0.0, 1.0 - excess / self.config.onset_decay_s)


def _onset_error(answer: Answer, key: AnswerKey) -> float | None:
    if answer.onset_s is None or key.onset_s is None:
        return None
    return abs(answer.onset_s - key.onset_s)
