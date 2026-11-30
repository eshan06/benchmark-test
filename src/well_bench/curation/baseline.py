"""A plain change-point baseline for the onset half of the task.

It robustly standardizes every sensor (median and step noise, clipped at four units so spikes
cannot dominate), scans every split point for the best single mean shift
(the usual least-squares change-point statistic), sums the shift evidence over sensors and
returns the split with the most.
It knows nothing about event types, so it only reports onsets.
It exists to show that the onset is recoverable from the data, not to be a strong detector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

MIN_SEGMENT_S = 30


CLIP = 4.0


def _clean(sensors: pd.DataFrame) -> NDArray[np.float64]:
    """Fill gaps, drop sensors with no data or no variation, then scale robustly and clip."""
    filled = sensors.interpolate(limit_direction="both")
    values = filled.to_numpy(dtype="float64", na_value=np.nan)
    keep = np.isfinite(values).all(axis=0) & (values.std(axis=0) > 0)
    values = values[:, keep]
    if values.shape[1] == 0 or len(values) < 2:
        return values
    step = np.median(np.abs(np.diff(values, axis=0)), axis=0) * 1.4826 / np.sqrt(2)
    scale = np.where(step > 0, step, values.std(axis=0))
    clipped = np.clip((values - np.median(values, axis=0)) / scale, -CLIP, CLIP)
    result: NDArray[np.float64] = clipped[:, clipped.std(axis=0) > 0]
    return result


def shift_scores(
    values: NDArray[np.float64], min_segment: int = MIN_SEGMENT_S
) -> NDArray[np.float64]:
    """Evidence of a mean shift at each row, summed over the columns of `values`.

    Row `t` splits the series into `[0, t)` and `[t, n)`.
    Each column is standardized first, and its evidence at `t` is the share of its total
    variance that the two-segment mean model explains, so no single sensor dominates.
    Rows closer than `min_segment` to either end score zero.
    """
    n = len(values)
    scores = np.zeros(n)
    if n < 2 * min_segment or values.shape[1] == 0:
        return scores
    z = (values - values.mean(axis=0)) / values.std(axis=0)
    csum = np.cumsum(z, axis=0)
    total = csum[-1]
    t = np.arange(min_segment, n - min_segment + 1)
    left = csum[t - 1]
    right = total - left
    explained = left**2 / t[:, None] + right**2 / (n - t)[:, None]
    scores[t] = (explained / n).sum(axis=1)
    return scores


def detect_onset(sensors: pd.DataFrame, min_segment: int = MIN_SEGMENT_S) -> float | None:
    """Return the window-relative onset second with the strongest mean shift, or None."""
    values = _clean(sensors)
    scores = shift_scores(values, min_segment)
    if not scores.any():
        return None
    return float(np.asarray(sensors.index, dtype="float64")[int(scores.argmax())])
