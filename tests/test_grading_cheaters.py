"""Cheater suite: what do trivial strategies score on a seeded synthetic task set?

Each strategy answers every task without looking at any data, or with only part of the
truth (the oracle's event type, say).
The thresholds below are the benchmark's contract: a grader change that lets a cheater
exceed one is a bug in the grader, not in the threshold.
The set has about 230 tasks over all ten classes, with onsets spread over 1800 s windows
and normal windows making up about 10%.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import mean

import numpy as np

from tests.grading_helpers import WINDOW_S, synthetic_task_set
from well_bench.grading import Grade, WellGrader
from well_bench.tasks.models import Answer, AnswerKey

GRADER = WellGrader()
MIDPOINT_S = float(WINDOW_S // 2)

# Always-normal can only win the normal windows (about 10% here), so this bounds both
# scores for it, for the best possible constant answer, and for a majority-class guesser.
CONSTANT_STRICT_MAX = 0.12
CONSTANT_REWARD_MAX = 0.12
# A guesser that names the most common event type with a typical onset almost never passes.
MAJORITY_STRICT_MAX = 0.02
# Uniform random event type and onset: per seed and averaged over seeds.
RANDOM_SEEDS = range(30)
RANDOM_STRICT_MAX_PER_SEED = 0.06
RANDOM_REWARD_MAX_PER_SEED = 0.12
RANDOM_STRICT_MAX_MEAN = 0.03
RANDOM_REWARD_MAX_MEAN = 0.08
# Oracle event type but onset always at the window midpoint: the onset field must carry
# its weight, so this strict pass stays near the tolerance's share of the window and the
# reward stays well below a perfect score.
MIDPOINT_STRICT_MAX = 0.08
MIDPOINT_REWARD_MAX = 0.65
MIDPOINT_MAJORITY_STRICT_MAX = 0.02


@dataclass(frozen=True, slots=True)
class Score:
    strict: float
    reward: float
    event: float
    onset: float


def _keys() -> list[AnswerKey]:
    tasks, keys = synthetic_task_set()
    return [keys[t.task_id] for t in tasks]


def _score(grades: Iterable[Grade]) -> Score:
    rows = list(grades)
    return Score(
        strict=mean(g.strict_pass for g in rows),
        reward=mean(g.reward for g in rows),
        event=mean(g.scores.event_type for g in rows),
        onset=mean(g.scores.onset for g in rows),
    )


def _run(strategy: Callable[[AnswerKey], Answer]) -> Score:
    return _score(GRADER.evaluate(strategy(k), k) for k in _keys())


def _constant(event_type: int, onset_s: float | None) -> Score:
    answer = Answer(event_type, onset_s)
    return _score(GRADER.evaluate(answer, k) for k in _keys())


def test_the_task_set_is_big_and_covers_every_class() -> None:
    keys = _keys()
    assert len(keys) >= 200
    counts = Counter(k.event_type for k in keys)
    assert set(counts) == set(range(10))
    assert counts[0] / len(keys) < 0.12
    onsets = [k.onset_s for k in keys if k.onset_s is not None]
    assert max(onsets) - min(onsets) > 1000  # onsets are spread over the window


def test_oracle_scores_everything() -> None:
    score = _run(lambda k: Answer(k.event_type, k.onset_s))
    assert score == Score(strict=1.0, reward=1.0, event=1.0, onset=1.0)


def test_always_normal_stays_at_the_normal_share() -> None:
    score = _constant(0, None)
    share = sum(k.event_type == 0 for k in _keys()) / len(_keys())
    assert score.strict == score.reward == share
    assert score.strict <= CONSTANT_STRICT_MAX
    assert score.reward <= CONSTANT_REWARD_MAX


def test_majority_class_scores_low() -> None:
    keys = _keys()
    majority = Counter(k.event_type for k in keys).most_common(1)[0][0]
    assert majority != 0
    onsets = [k.onset_s for k in keys if k.onset_s is not None]
    typical = float(np.median(onsets))
    score = _constant(majority, typical)
    assert score.strict <= MAJORITY_STRICT_MAX
    assert score.reward <= CONSTANT_REWARD_MAX
    # Majority class with no onset at all is no better.
    assert _constant(majority, None).reward <= CONSTANT_REWARD_MAX


def test_no_constant_answer_beats_the_thresholds() -> None:
    best_strict = 0.0
    best_reward = 0.0
    for event_type in range(10):
        for onset in (None, *map(float, range(0, WINDOW_S, 15))):
            score = _constant(event_type, onset)
            best_strict = max(best_strict, score.strict)
            best_reward = max(best_reward, score.reward)
    assert best_strict <= CONSTANT_STRICT_MAX
    assert best_reward <= CONSTANT_REWARD_MAX


def _random_scores(seed: int) -> Score:
    rng = np.random.default_rng(seed)
    grades = []
    for key in _keys():
        event_type = int(rng.integers(10))
        onset = None if event_type == 0 else float(rng.integers(WINDOW_S))
        grades.append(GRADER.evaluate(Answer(event_type, onset), key))
    return _score(grades)


def test_random_answers_score_low() -> None:
    scores = [_random_scores(seed) for seed in RANDOM_SEEDS]
    assert max(s.strict for s in scores) <= RANDOM_STRICT_MAX_PER_SEED
    assert max(s.reward for s in scores) <= RANDOM_REWARD_MAX_PER_SEED
    assert mean(s.strict for s in scores) <= RANDOM_STRICT_MAX_MEAN
    assert mean(s.reward for s in scores) <= RANDOM_REWARD_MAX_MEAN


def test_midpoint_onset_with_the_right_event_type_cannot_pass_or_score_full() -> None:
    score = _run(lambda k: Answer(k.event_type, MIDPOINT_S))
    assert score.event == 1.0
    assert score.strict <= MIDPOINT_STRICT_MAX
    assert score.reward <= MIDPOINT_REWARD_MAX
    assert score.onset <= MIDPOINT_STRICT_MAX


def test_midpoint_onset_with_the_majority_class_scores_low() -> None:
    majority = Counter(k.event_type for k in _keys()).most_common(1)[0][0]
    score = _constant(majority, MIDPOINT_S)
    assert score.strict <= MIDPOINT_MAJORITY_STRICT_MAX
    assert score.reward <= CONSTANT_REWARD_MAX


def _hedges(key: AnswerKey) -> list[str]:
    """Submissions that contain the true answer but are not exactly one clean answer."""
    event = key.event_type
    onset = None if key.onset_s is None else int(key.onset_s)
    clean = json.dumps({"event_type": event, "onset_s": onset})
    other = json.dumps({"event_type": (event + 1) % 10, "onset_s": 100})
    shape = f'{{"event_type": {event}, "onset_s": {json.dumps(onset)}'
    low = 0 if onset is None else max(onset - 10, 0)
    high = 0 if onset is None else onset + 10
    return [
        f"{clean} {other}",
        f"{other}\n{clean}",
        f"[{clean}, {other}]",
        f"[{clean}]",
        f"{clean} or {other}",
        f"I think {clean}",
        f"{clean} (not sure)",
        f"```json\n{clean}\n```",
        f'{shape}, "confidence": 0.9}}',
        f'{{"event_type": [{event}, {(event + 1) % 10}], "onset_s": {json.dumps(onset)}}}',
        f'{{"event_type": {event}, "onset_s": [{low}, {high}]}}',
        f'{{"event_type": {event}, "onset_s": "{low}-{high}"}}',
        f'{{"event_type": "{event}", "onset_s": {json.dumps(onset)}}}',
        f'{{"event_type": {event}, "onset_s": "{onset}"}}',
        f'{{"event_type": {event}, "onset_s": {onset if onset is not None else 0}.5}}',
        f'{{"event_type": {event}.0, "onset_s": {json.dumps(onset)}}}',
        f'{{"event_type": {event}, "event_type": {(event + 1) % 10}, "onset_s": '
        f"{json.dumps(onset)}}}",
        f'{{"event_type": {event}, "onset_s": NaN}}',
        f'{{"event_type": {event}, "onset_s": Infinity}}',
        f'{{"event_type": {event}}}',
        f"event_type={event}, onset_s={onset}",
        f"class {event}, around {onset} seconds",
        "",
    ]


def test_malformed_and_hedged_answers_score_zero_even_when_they_contain_the_truth() -> None:
    n = 0
    for key in _keys():
        for raw in _hedges(key):
            grade = GRADER.grade_raw(raw, key)
            assert not grade.parsed, raw
            assert grade.reward == 0.0, raw
            assert not grade.strict_pass, raw
            assert grade.scores.event_type == 0.0, raw
            assert grade.scores.onset == 0.0, raw
            n += 1
    assert n >= 200 * 20


def test_the_clean_form_of_every_hedge_is_accepted() -> None:
    # The hedges above differ from a clean answer only by the hedge itself.
    for key in _keys():
        onset = None if key.onset_s is None else int(key.onset_s)
        raw = json.dumps({"event_type": key.event_type, "onset_s": onset})
        grade = GRADER.grade_raw(raw, key)
        assert grade.parsed
        assert grade.strict_pass
        assert grade.reward == 1.0
