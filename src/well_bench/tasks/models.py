"""Typed, strict task schema and the interfaces M3 (grader) and M4 (environment) build on.

Everything here is framework-free (dataclasses and typing only) so the Inspect AI task
and the RL wrapper can share it.
Rows serialize to JSON with `to_dict` and parse back, with unknown or missing keys rejected.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, cast, get_args

import pandas as pd

from well_bench.data.catalog import TIERS, Tier

Split = Literal["dev", "test", "pool", "simulated", "drawn"]
SPLITS: tuple[Split, ...] = get_args(Split)
QuestionType = Literal["event_and_onset"]
QUESTION_TYPES: tuple[QuestionType, ...] = get_args(QuestionType)
NUM_EVENT_TYPES = 10


class ModelError(ValueError):
    """A task, answer or key failed validation."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _check_event_type(value: object) -> None:
    if not _is_int(value) or not 0 <= cast("int", value) < NUM_EVENT_TYPES:
        raise ModelError(f"event_type must be an int in 0-9, got {value!r}")


def _check_onset(value: object) -> None:
    if value is not None and not (_is_number(value) and math.isfinite(cast("float", value))):
        raise ModelError(f"onset_s must be a finite number or None, got {value!r}")


def _exact_keys(row: Mapping[str, object], keys: tuple[str, ...], what: str) -> None:
    if set(row) != set(keys):
        raise ModelError(f"{what}: expected keys {sorted(keys)}, got {sorted(row)}")


@dataclass(frozen=True, slots=True)
class Answer:
    """What a model submits: the event type (0-9) and its onset in window-relative seconds.

    `onset_s` is None when the model reports no event onset (normal operation).
    """

    event_type: int
    onset_s: float | None

    def __post_init__(self) -> None:
        _check_event_type(self.event_type)
        _check_onset(self.onset_s)

    def to_dict(self) -> dict[str, object]:
        return {"event_type": self.event_type, "onset_s": self.onset_s}

    @classmethod
    def from_dict(cls, row: Mapping[str, object]) -> Answer:
        _exact_keys(row, ("event_type", "onset_s"), "Answer")
        onset = row["onset_s"]
        return cls(
            event_type=cast("int", row["event_type"]),
            onset_s=None if onset is None else float(cast("float", onset)),
        )


@dataclass(frozen=True, slots=True)
class AnswerKey:
    """The truth for one task, in the same relative time the model sees.

    A normal window (event type 0) has no onset; any event window has one.
    """

    event_type: int
    onset_s: float | None

    def __post_init__(self) -> None:
        _check_event_type(self.event_type)
        _check_onset(self.onset_s)
        if (self.event_type == 0) != (self.onset_s is None):
            raise ModelError("onset_s must be None exactly when event_type is 0")

    def to_dict(self) -> dict[str, object]:
        return {"event_type": self.event_type, "onset_s": self.onset_s}

    @classmethod
    def from_dict(cls, row: Mapping[str, object]) -> AnswerKey:
        _exact_keys(row, ("event_type", "onset_s"), "AnswerKey")
        onset = row["onset_s"]
        return cls(
            event_type=cast("int", row["event_type"]),
            onset_s=None if onset is None else float(cast("float", onset)),
        )


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """One benchmark task, as written to `tasks.jsonl`.

    `window_start_s` and `window_end_s` are offsets in seconds from the first sample of the
    source instance (end exclusive); they locate the window for the builder and never reach
    a model.
    `clock_shift_s` is subtracted from those offsets to get model-visible time, so the model
    sees seconds from window start and never the original timestamps.
    `instance_ref` and `task_id` are keyed hashes: they reveal no class, well, tier or file.
    """

    task_id: str
    instance_ref: str
    tier: Tier
    split: Split
    window_start_s: int
    window_end_s: int
    clock_shift_s: int
    question_type: QuestionType = "event_and_onset"
    corruption_seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("task_id", "instance_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ModelError(f"{name} must be a non-empty string")
        if self.tier not in TIERS:
            raise ModelError(f"unknown tier {self.tier!r}")
        if self.split not in SPLITS:
            raise ModelError(f"unknown split {self.split!r}")
        if self.question_type not in QUESTION_TYPES:
            raise ModelError(f"unknown question type {self.question_type!r}")
        for name in ("window_start_s", "window_end_s", "clock_shift_s"):
            if not _is_int(getattr(self, name)):
                raise ModelError(f"{name} must be an int")
        if self.window_start_s < 0 or self.window_end_s <= self.window_start_s:
            raise ModelError("need 0 <= window_start_s < window_end_s")
        if self.clock_shift_s != self.window_start_s:
            raise ModelError("clock_shift_s must equal window_start_s (time starts at 0)")
        if self.corruption_seed is not None and not _is_int(self.corruption_seed):
            raise ModelError("corruption_seed must be an int or None")
        if (self.tier == "real") != (self.split in ("dev", "test", "pool")):
            raise ModelError(f"split {self.split!r} does not match tier {self.tier!r}")

    @property
    def window_length_s(self) -> int:
        return self.window_end_s - self.window_start_s

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "instance_ref": self.instance_ref,
            "tier": self.tier,
            "split": self.split,
            "window_start_s": self.window_start_s,
            "window_end_s": self.window_end_s,
            "clock_shift_s": self.clock_shift_s,
            "question_type": self.question_type,
            "corruption_seed": self.corruption_seed,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, object]) -> TaskSpec:
        keys = tuple(cls.__dataclass_fields__)
        _exact_keys(row, keys, "TaskSpec")
        return cls(**cast("dict[str, object]", dict(row)))  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class FieldScores:
    """Per-field grades in [0, 1]; M3 decides how they combine into pass and reward."""

    event_type: float
    onset: float

    def __post_init__(self) -> None:
        for name in ("event_type", "onset"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 <= value <= 1.0:
                raise ModelError(f"{name} score must be in [0, 1], got {value!r}")


class Grader(Protocol):
    """Deterministic grader (M3): per-field scores of an answer against its key."""

    def grade(self, answer: Answer, key: AnswerKey) -> FieldScores: ...


@dataclass(frozen=True, slots=True, eq=False)
class TaskData:
    """Everything an environment needs to serve one task, with no source identity.

    `sensors` has one row per second, indexed by relative seconds from window start
    (`float64`, named `t_s`), and only the 27 sensor columns: no labels, no timestamps.
    """

    spec: TaskSpec
    sensors: pd.DataFrame


class TaskSource(Protocol):
    """Environment-facing interface (M4): turn a task into the data its tools read."""

    def load(self, spec: TaskSpec) -> TaskData: ...
