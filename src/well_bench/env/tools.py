"""The model-facing tools: pure functions over one window of sensor data.

Every tool is read-only and speaks relative seconds from the window start.
Bad arguments raise `ToolError` with a fixed message that never echoes the argument, so a
model cannot make the environment repeat arbitrary text back.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from well_bench.data.schema import SENSOR_COLUMNS
from well_bench.tasks.windows import TIME_INDEX_NAME

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

TOOL_NAMES: tuple[str, ...] = ("list_sensors", "get_readings", "get_summary_stats", "submit")
SIG_DIGITS = 8
MAX_EXACT_INT = 10**12


class ToolError(ValueError):
    """A tool call had bad arguments; the message is safe to show a model."""


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """What a tool call returns: model-visible text plus flags for the episode log.

    `truncated` is true when a `get_readings` result holds fewer samples than the range had.
    `is_error` is true for refused or invalid calls.
    """

    text: str
    truncated: bool = False
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool's name, description and JSON-schema parameters, for the Inspect and RL wrappers."""

    name: str
    description: str
    parameters: Mapping[str, object]


def _schema(properties: dict[str, object], required: tuple[str, ...] = ()) -> dict[str, object]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


_SENSOR = {"type": "string", "description": "A sensor name from list_sensors."}
_START = {"type": "number", "description": "Range start, seconds from window start (default 0)."}
_END = {
    "type": "number",
    "description": "Range end, seconds from window start, exclusive (default window end).",
}
TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "list_sensors",
        "List the names of the sensors that have data in this window.",
        _schema({}),
    ),
    ToolSpec(
        "get_readings",
        "Get one sensor's readings over a time range. If the range holds more samples than "
        "max_points (or than the per-call output limit allows), evenly spaced samples are "
        "returned and truncated is true. Missing readings are null.",
        _schema(
            {
                "sensor": _SENSOR,
                "start": _START,
                "end": _END,
                "max_points": {"type": "integer", "description": "Most samples to return."},
            },
            ("sensor",),
        ),
    ),
    ToolSpec(
        "get_summary_stats",
        "Get descriptive statistics of one sensor over a time range: sample counts, min, max, "
        "mean, standard deviation, median, 10th and 90th percentile.",
        _schema({"sensor": _SENSOR, "start": _START, "end": _END}, ("sensor",)),
    ),
    ToolSpec(
        "submit",
        "Submit the final answer. Allowed once; it ends the episode.",
        _schema(
            {
                "event_type": {"type": "integer", "description": "Event type, 0 to 9."},
                "onset_seconds": {
                    "type": ["number", "null"],
                    "description": "Event onset, seconds from window start; null if normal.",
                },
            },
            ("event_type", "onset_seconds"),
        ),
    ),
)


def num(x: float) -> int | float:
    """Round to `SIG_DIGITS` significant digits; whole numbers print as ints."""
    rounded = float(f"{x:.{SIG_DIGITS}g}")
    if rounded.is_integer() and abs(rounded) < MAX_EXACT_INT:
        return int(rounded)
    return rounded


def dumps(payload: Mapping[str, JsonValue]) -> str:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def as_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ToolError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        raise ToolError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ToolError(f"{name} must be a finite number")
    return number


def as_int(value: object, name: str) -> int:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} must be an integer")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class SensorView:
    """One window of sensor data as arrays, with the all-missing sensors dropped."""

    times: NDArray[np.float64]
    series: Mapping[str, NDArray[np.float64]]
    window_length_s: int

    @property
    def live(self) -> tuple[str, ...]:
        return tuple(self.series)

    @classmethod
    def from_frame(cls, sensors: pd.DataFrame, window_length_s: int) -> SensorView:
        """Validate a task's sensor frame and wrap it; reject anything but sensors and `t_s`."""
        if set(sensors.columns) != set(SENSOR_COLUMNS):
            raise ValueError("task data must have exactly the sensor columns and nothing else")
        if sensors.index.name != TIME_INDEX_NAME or isinstance(sensors.index, pd.DatetimeIndex):
            raise ValueError(
                f"task data must be indexed by relative seconds named {TIME_INDEX_NAME!r}"
            )
        times = np.asarray(sensors.index, dtype="float64")
        if len(times) == 0 or not bool(np.all(np.isfinite(times))):
            raise ValueError("task data needs finite relative times")
        if not bool(np.all(np.diff(times) > 0)):
            raise ValueError("relative times must be strictly increasing")
        if times[0] < 0 or times[-1] >= window_length_s:
            raise ValueError("relative times must lie inside the window")
        series: dict[str, NDArray[np.float64]] = {}
        for name in SENSOR_COLUMNS:
            values = sensors[name].to_numpy(dtype="float64", na_value=np.nan)
            if not bool(np.all(np.isnan(values))):
                series[name] = values
        return cls(times, series, window_length_s)


def _sensor(view: SensorView, value: object) -> NDArray[np.float64]:
    if not isinstance(value, str) or value not in view.series:
        raise ToolError("unknown sensor; use a name from list_sensors")
    return view.series[value]


def _range(view: SensorView, start: object, end: object) -> tuple[int, int, float, float]:
    lo_s = 0.0 if start is None else as_number(start, "start")
    hi_s = float(view.window_length_s) if end is None else as_number(end, "end")
    lo = int(np.searchsorted(view.times, lo_s, side="left"))
    hi = int(np.searchsorted(view.times, hi_s, side="left"))
    if hi <= lo:
        raise ToolError("the time range holds no samples")
    return lo, hi, lo_s, hi_s


def list_sensors(view: SensorView, meta: Mapping[str, JsonValue]) -> ToolOutput:
    payload: dict[str, JsonValue] = {
        "sensors": list(view.live),
        "window_length_s": view.window_length_s,
        **meta,
    }
    return ToolOutput(dumps(payload))


def _pick(n: int, k: int) -> NDArray[np.int64]:
    """`k` evenly spaced indices of `n` rows, always including the first and the last."""
    if k >= n:
        return np.arange(n, dtype=np.int64)
    if k == 1:
        return np.zeros(1, dtype=np.int64)
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(np.int64))


def get_readings(
    view: SensorView,
    arguments: Mapping[str, object],
    meta: Mapping[str, JsonValue],
    *,
    max_points_cap: int,
    max_chars: int,
) -> ToolOutput:
    values = _sensor(view, arguments.get("sensor"))
    lo, hi, _, _ = _range(view, arguments.get("start"), arguments.get("end"))
    requested = arguments.get("max_points")
    wanted = max_points_cap if requested is None else as_int(requested, "max_points")
    if wanted < 1:
        raise ToolError("max_points must be at least 1")
    n = hi - lo
    k = min(wanted, max_points_cap, n)
    times = view.times[lo:hi]
    window = values[lo:hi]
    while True:
        chosen = _pick(n, k)
        points: list[JsonValue] = [
            [num(float(times[i])), None if math.isnan(window[i]) else num(float(window[i]))]
            for i in chosen
        ]
        payload: dict[str, JsonValue] = {
            "points": points,
            "n_in_range": n,
            "n_returned": len(chosen),
            "truncated": len(chosen) < n,
            **meta,
        }
        text = dumps(payload)
        if len(text) <= max_chars or k == 1:
            return ToolOutput(text, truncated=len(chosen) < n)
        k = max(1, int(k * 0.8))


def get_summary_stats(
    view: SensorView, arguments: Mapping[str, object], meta: Mapping[str, JsonValue]
) -> ToolOutput:
    values = _sensor(view, arguments.get("sensor"))
    lo, hi, _, _ = _range(view, arguments.get("start"), arguments.get("end"))
    window = values[lo:hi]
    valid = window[~np.isnan(window)]
    stats: dict[str, JsonValue] = {
        "n_samples": hi - lo,
        "n_missing": int(len(window) - len(valid)),
    }
    if len(valid):
        p10, median, p90 = (float(v) for v in np.percentile(valid, [10, 50, 90]))
        stats |= {
            "min": num(float(valid.min())),
            "max": num(float(valid.max())),
            "mean": num(float(valid.mean())),
            "std": num(float(valid.std())),
            "median": num(median),
            "p10": num(p10),
            "p90": num(p90),
        }
    else:
        stats |= dict.fromkeys(("min", "max", "mean", "std", "median", "p10", "p90"))
    return ToolOutput(dumps({**stats, **meta}))


def parse_submission(
    arguments: Mapping[str, object], window_length_s: int
) -> tuple[int, float | None]:
    """Validate `submit` arguments; raises `ToolError` so a bad submit can be retried."""
    if set(arguments) != {"event_type", "onset_seconds"}:
        raise ToolError("submit takes event_type and onset_seconds")
    event_type = as_int(arguments["event_type"], "event_type")
    if not 0 <= event_type <= 9:
        raise ToolError("event_type must be an integer from 0 to 9")
    raw = arguments["onset_seconds"]
    if raw is None:
        return event_type, None
    onset = as_number(raw, "onset_seconds")
    if not 0 <= onset <= window_length_s:
        raise ToolError("onset_seconds must be null or inside the window")
    return event_type, onset


def check_arguments(name: str, arguments: Mapping[str, object], allowed: tuple[str, ...]) -> None:
    extra = set(arguments) - set(allowed)
    if extra:
        raise ToolError(f"{name} takes only: {', '.join(allowed) or 'no arguments'}")


ALLOWED_ARGUMENTS: Mapping[str, tuple[str, ...]] = {
    "list_sensors": (),
    "get_readings": ("sensor", "start", "end", "max_points"),
    "get_summary_stats": ("sensor", "start", "end"),
    "submit": ("event_type", "onset_seconds"),
}

__all__ = [
    "ALLOWED_ARGUMENTS",
    "TOOL_NAMES",
    "TOOL_SPECS",
    "JsonValue",
    "SensorView",
    "ToolError",
    "ToolOutput",
    "ToolSpec",
    "check_arguments",
    "get_readings",
    "get_summary_stats",
    "list_sensors",
    "parse_submission",
]
