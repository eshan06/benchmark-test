"""Per-instance measurements on a full 3W instance frame.

These numbers drive the curation rules and the window and tolerance proposals in the data
note.
A sensor is "dead" when it is all NaN over the span, and "frozen" when it has values but
never changes; live sensors are the rest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from well_bench.data.schema import CLASS_COLUMN, SENSOR_COLUMNS
from well_bench.tasks.windows import NO_TRANSIENT_CLASSES, TRANSIENT_OFFSET


def count_live(sensors: pd.DataFrame) -> tuple[int, int, int]:
    """Return `(live, all_nan, frozen)` sensor counts for a sensor frame."""
    values = sensors.to_numpy(dtype="float64", na_value=np.nan)
    finite = np.isfinite(values)
    any_value = finite.any(axis=0)
    with np.errstate(all="ignore"):
        lo = np.where(finite, values, np.inf).min(axis=0)
        hi = np.where(finite, values, -np.inf).max(axis=0)
    frozen = any_value & (hi == lo)
    live = any_value & ~frozen
    return int(live.sum()), int((~any_value).sum()), int(frozen.sum())


def onset_code(instance_class: int) -> int | None:
    """The label code whose first appearance marks the event onset (None for normal)."""
    if instance_class == 0:
        return None
    if instance_class in NO_TRANSIENT_CLASSES:
        return instance_class
    return TRANSIENT_OFFSET + instance_class


@dataclass(frozen=True, slots=True)
class InstanceStats:
    """Everything curation needs to know about one real instance."""

    rows: int
    live: int
    all_nan: int
    frozen: int
    event_live: int
    class_nan_rows: int
    onset_row: int | None
    pre_normal_rows: int
    rows_after_onset: int
    transient_rows: int
    event_rows: int

    def to_dict(self) -> dict[str, int | None]:
        return asdict(self)


def measure_frame(frame: pd.DataFrame, instance_class: int, span_s: int = 900) -> InstanceStats:
    """Measure `frame`, an instance of class folder `instance_class`.

    `event_live` counts live sensors in `span_s` rows either side of the onset (or the
    whole file for a normal instance), the part a task window will actually cover.
    `pre_normal_rows` is the run of labeled-normal rows directly before the onset.
    """
    sensors = frame.loc[:, list(SENSOR_COLUMNS)]
    live, all_nan, frozen = count_live(sensors)
    codes = frame[CLASS_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    rows = len(frame)
    code = onset_code(instance_class)
    onset: int | None = None
    pre_normal = 0
    if code is not None:
        hits = np.flatnonzero(codes == code)
        if hits.size:
            onset = int(hits[0])
            before = codes[:onset]
            not_normal = np.flatnonzero(before != 0)
            pre_normal = onset - (int(not_normal[-1]) + 1 if not_normal.size else 0)
    span = sensors if onset is None else sensors.iloc[max(0, onset - span_s) : onset + span_s]
    event_live = count_live(span)[0]
    transient_rows = (
        0
        if instance_class in NO_TRANSIENT_CLASSES or instance_class == 0
        else int((codes == TRANSIENT_OFFSET + instance_class).sum())
    )
    return InstanceStats(
        rows=rows,
        live=live,
        all_nan=all_nan,
        frozen=frozen,
        event_live=event_live,
        class_nan_rows=int(np.isnan(codes).sum()),
        onset_row=onset,
        pre_normal_rows=pre_normal,
        rows_after_onset=0 if onset is None else rows - onset,
        transient_rows=transient_rows,
        event_rows=0 if instance_class == 0 else int((codes == instance_class).sum()),
    )
