"""Answer-key rules: turn a window's label columns into the truth the grader checks against.

The rules, per instance class `c` (the 3W class folder; the event type to name):

* Event type is always `c`.
* Class 0 (normal operation) has no onset.
  The window must be fully labeled normal: every row is code 0, with no unlabeled (NaN) row
  and no event code, so "nothing happens" is a fact and not a gap in the labels.
* Any other class has an onset: the row index (which is also seconds from window start, since
  the data is 1 Hz and time starts at 0) of the first row carrying the class's onset code.
  Classes with a transient phase (1, 2, 5, 6, 7, 8, 9) use the transient code `100 + c`:
  the event is first labeled when the transient begins.
  Classes 3 and 4 have no transient code, so they use the first steady code `c` itself.
* A window is dropped (the rule returns None) unless the onset is fully observed:
  - the window contains the onset code at all (otherwise it starts mid-event or ends early);
  - the first labeled event row of any kind (a non-normal code) is the onset row, so no
    earlier event code, such as a steady code before its transient, hides the real onset;
  - the `pre_margin_s` rows before the onset are labeled normal (code 0), so the onset sits
    next to observed normal operation and never next to an unlabeled stretch, where the real
    onset could be anywhere in the gap;
  - at least `post_margin_s` rows start at the onset, so the event is visible after it;
  - every labeled row is the normal code, the class's steady code or its transient code,
    so a window with foreign codes is never keyed from inconsistent labels.

Rejection happens at build time: `find_window` keeps trying seeded offsets until the rule
accepts one, so no emitted task has an unobserved onset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from well_bench.data.schema import NO_TRANSIENT_CLASSES, TRANSIENT_OFFSET
from well_bench.tasks.models import NUM_EVENT_TYPES, AnswerKey
from well_bench.tasks.windows import LabelSlice

NORMAL_CODE = 0


def onset_code(event_type: int) -> int:
    """The label code whose first row marks the onset of an event of this class.

    The transient code (`100 + class`) when the class has one, else the steady code.
    """
    if not 1 <= event_type < NUM_EVENT_TYPES:
        raise ValueError(f"event type with an onset must be in 1-9, got {event_type}")
    return event_type if event_type in NO_TRANSIENT_CLASSES else TRANSIENT_OFFSET + event_type


def allowed_codes(event_type: int) -> frozenset[int]:
    """Label codes a window of this class may contain (besides unlabeled rows)."""
    if event_type == 0:
        return frozenset({NORMAL_CODE})
    if event_type in NO_TRANSIENT_CLASSES:
        return frozenset({NORMAL_CODE, event_type})
    return frozenset({NORMAL_CODE, event_type, TRANSIENT_OFFSET + event_type})


@dataclass(frozen=True, slots=True)
class WindowKeyRule:
    """The answer-key rule (see the module docstring); callable as a `KeyRule`."""

    pre_margin_s: int = 60
    post_margin_s: int = 60

    def __post_init__(self) -> None:
        if self.pre_margin_s < 1 or self.post_margin_s < 1:
            raise ValueError("margins must be at least 1 row")

    def __call__(self, labels: LabelSlice, instance_class: int) -> AnswerKey | None:
        if not 0 <= instance_class < NUM_EVENT_TYPES:
            raise ValueError(f"instance class must be in 0-9, got {instance_class}")
        codes = labels.class_codes
        labeled = ~np.isnan(codes)
        if not bool(np.all(np.isin(codes[labeled], sorted(allowed_codes(instance_class))))):
            return None
        if instance_class == 0:
            return AnswerKey(0, None) if bool(np.all(labeled)) else None
        event_rows = np.flatnonzero(labeled & (codes != NORMAL_CODE))
        if event_rows.size == 0:
            return None
        onset = int(event_rows[0])
        if codes[onset] != onset_code(instance_class):
            return None
        if onset < self.pre_margin_s or len(codes) - onset < self.post_margin_s:
            return None
        if not bool(np.all(codes[onset - self.pre_margin_s : onset] == NORMAL_CODE)):
            return None
        return AnswerKey(instance_class, float(onset))
