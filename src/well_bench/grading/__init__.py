"""Deterministic grader (M3): answer-key rules, strict answer parsing, scores and reward."""

from __future__ import annotations

from well_bench.grading.grader import (
    DEFAULT_EVENT_WEIGHT,
    DEFAULT_ONSET_DECAY_S,
    DEFAULT_ONSET_TOLERANCE_S,
    Grade,
    GraderConfig,
    WellGrader,
    malformed,
)
from well_bench.grading.keys import WindowKeyRule, allowed_codes, onset_code
from well_bench.grading.parsing import MAX_ONSET_S, ParseError, parse_answer

__all__ = [
    "DEFAULT_EVENT_WEIGHT",
    "DEFAULT_ONSET_DECAY_S",
    "DEFAULT_ONSET_TOLERANCE_S",
    "MAX_ONSET_S",
    "Grade",
    "GraderConfig",
    "ParseError",
    "WellGrader",
    "WindowKeyRule",
    "allowed_codes",
    "malformed",
    "onset_code",
    "parse_answer",
]
