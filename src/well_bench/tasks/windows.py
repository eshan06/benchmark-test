"""Window cropping, clock shift and the answer-key hook.

A window is a fixed-length run of rows (the data is 1 Hz) cut at a seeded offset.
The model-facing part keeps only sensors, with time replaced by seconds from window start.
The label slice stays on the builder side: it is what answer keys are computed from.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from well_bench.data.load import is_one_hz
from well_bench.data.schema import CLASS_COLUMN, SENSOR_COLUMNS, STATE_COLUMN
from well_bench.tasks.ids import derive_seed
from well_bench.tasks.models import AnswerKey

TIME_INDEX_NAME = "t_s"
# Steady codes 0-9; transient codes are 100 + steady code (classes 3 and 4 have none).
TRANSIENT_OFFSET = 100
NO_TRANSIENT_CLASSES = frozenset({3, 4})


class WindowError(ValueError):
    """A window cannot be cut (instance too short, not 1 Hz, or no valid offset)."""


@dataclass(frozen=True, slots=True, eq=False)
class LabelSlice:
    """The label columns of one window; NaN marks unlabeled rows. Never shown to a model."""

    class_codes: NDArray[np.float64]
    state_codes: NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.class_codes)


@dataclass(frozen=True, slots=True, eq=False)
class Window:
    """A cropped window: sensors on a relative clock, plus the hidden label slice."""

    start_s: int
    end_s: int
    sensors: pd.DataFrame
    labels: LabelSlice


# A key rule maps a window's labels (and the instance's class) to an answer key, or to None
# when the window is unusable (for example its onset is unlabeled).
KeyRule = Callable[[LabelSlice, int], AnswerKey | None]


def shift_clock(sensors: pd.DataFrame, origin: pd.Timestamp, clock_shift_s: int) -> pd.DataFrame:
    """Replace the timestamp index by relative seconds: `(timestamp - origin) - shift`.

    `origin` is the first timestamp of the source instance and `clock_shift_s` the window
    start offset, so time starts at zero at the window start.
    Nothing of the original timestamps survives in the result.
    """
    index = pd.DatetimeIndex(sensors.index)
    seconds = (index - origin).total_seconds().to_numpy(dtype="float64")
    out = sensors.copy()
    out.index = pd.Index(seconds - float(clock_shift_s), name=TIME_INDEX_NAME)
    return out


def crop_window(frame: pd.DataFrame, start_s: int, length_s: int) -> Window:
    """Cut rows `[start_s, start_s + length_s)` of a 1 Hz instance frame."""
    if start_s < 0 or length_s <= 0 or start_s + length_s > len(frame):
        raise WindowError(f"window [{start_s}, {start_s + length_s}) outside {len(frame)} rows")
    cut = frame.iloc[start_s : start_s + length_s]
    if not is_one_hz(cut):
        raise WindowError("window is not sampled at exactly 1 Hz")
    sensors = shift_clock(cut.loc[:, list(SENSOR_COLUMNS)], frame.index[0], start_s)
    labels = LabelSlice(
        class_codes=cut[CLASS_COLUMN].to_numpy(dtype="float64", na_value=np.nan),
        state_codes=cut[STATE_COLUMN].to_numpy(dtype="float64", na_value=np.nan),
    )
    return Window(start_s, start_s + length_s, sensors, labels)


@dataclass(frozen=True, slots=True)
class DefaultKeyRule:
    """PLACEHOLDER key rule: M3 owns the real per-class answer-key rules and replaces this.

    Event type is the instance class.
    A normal instance needs a fully labeled all-normal window and has no onset.
    Otherwise the onset is the first transient code (`100 + class`), or for classes 3 and 4
    (no transient code) the first steady event code.
    A window is dropped (None) when the onset is missing, is not preceded by `pre_margin_s`
    rows of labeled normal operation (so it never sits next to an unlabeled stretch), or
    has fewer than `post_margin_s` rows after it.
    """

    pre_margin_s: int = 60
    post_margin_s: int = 60

    def __call__(self, labels: LabelSlice, instance_class: int) -> AnswerKey | None:
        codes = labels.class_codes
        if instance_class == 0:
            return AnswerKey(0, None) if bool(np.all(codes == 0)) else None
        onset_code = (
            instance_class
            if instance_class in NO_TRANSIENT_CLASSES
            else TRANSIENT_OFFSET + instance_class
        )
        hits = np.flatnonzero(codes == onset_code)
        if hits.size == 0:
            return None
        onset = int(hits[0])
        if onset < self.pre_margin_s or len(codes) - onset < self.post_margin_s:
            return None
        if not bool(np.all(codes[onset - self.pre_margin_s : onset] == 0)):
            return None
        return AnswerKey(instance_class, float(onset))


def find_window(
    frame: pd.DataFrame,
    instance_class: int,
    *,
    length_s: int,
    seed: int,
    salt: str,
    key_rule: KeyRule,
    max_attempts: int = 4000,
    exclude_starts: frozenset[int] = frozenset(),
) -> tuple[Window, AnswerKey]:
    """Pick a seeded window offset the key rule accepts.

    Offsets are visited in a seeded random order (`salt` separates instances and window
    numbers), so the result is a pure function of the arguments.
    Raises `WindowError` if none of the first `max_attempts` offsets is accepted.
    """
    n_offsets = len(frame) - length_s + 1
    if n_offsets <= 0:
        raise WindowError(f"instance has {len(frame)} rows, shorter than window {length_s}")
    if not is_one_hz(frame):
        raise WindowError("instance is not sampled at exactly 1 Hz")
    rng = np.random.default_rng(derive_seed("window", seed, salt))
    order = rng.permutation(n_offsets)[:max_attempts]
    classes = frame[CLASS_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    states = frame[STATE_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    for offset in map(int, order):
        if offset in exclude_starts:
            continue
        labels = LabelSlice(classes[offset : offset + length_s], states[offset : offset + length_s])
        key = key_rule(labels, instance_class)
        if key is not None:
            return crop_window(frame, offset, length_s), key
    raise WindowError("no valid window offset found")
