"""Read a 3W Parquet instance into a typed frame.

No imputation: NaNs stay NaNs, and all-NaN sensors stay as all-NaN columns.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from well_bench.data.schema import (
    ALL_COLUMNS,
    INDEX_NAME,
    LABEL_COLUMNS,
    SENSOR_COLUMNS,
)


class SchemaError(ValueError):
    """A Parquet file does not match the 3W instance schema."""


def load_instance(path: Path) -> pd.DataFrame:
    """Load one instance.

    The result has a 1 Hz `DatetimeIndex` named `timestamp`, 27 `float64` sensor columns,
    and nullable `Int16` `class` and `state` columns, in the canonical column order.
    """
    return normalize(pd.read_parquet(path), source=str(path))


def normalize(frame: pd.DataFrame, *, source: str = "<frame>") -> pd.DataFrame:
    """Validate `frame` against the 3W schema and coerce dtypes."""
    missing = sorted(set(ALL_COLUMNS) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(ALL_COLUMNS))
    if missing or extra:
        raise SchemaError(f"{source}: unexpected columns (missing={missing}, extra={extra})")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SchemaError(f"{source}: index must be a DatetimeIndex, got {type(frame.index)}")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise SchemaError(f"{source}: timestamps must be strictly increasing")
    out = frame.loc[:, list(ALL_COLUMNS)].copy()
    out[list(SENSOR_COLUMNS)] = out[list(SENSOR_COLUMNS)].astype("float64")
    out[list(LABEL_COLUMNS)] = out[list(LABEL_COLUMNS)].astype("Int16")
    out.index = pd.DatetimeIndex(out.index, name=INDEX_NAME)
    return out


def is_one_hz(frame: pd.DataFrame) -> bool:
    """True if every step between consecutive timestamps is exactly one second."""
    steps = frame.index.to_series().diff().dropna()
    return bool((steps == pd.Timedelta(seconds=1)).all())
