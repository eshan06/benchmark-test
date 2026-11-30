"""Label plots: one figure per event class, built from real instances.

Each row is one instance (different wells where possible): live sensors standardized over
the whole file on top of a strip showing the label codes (unlabeled rows left blank).
Figures go to a git-ignored folder and are never committed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from well_bench.data.catalog import Catalog, Instance
from well_bench.data.schema import CLASS_COLUMN, SENSOR_COLUMNS

MAX_POINTS = 3000
PER_CLASS = 3
STEADY_COLOR = "#c0392b"
TRANSIENT_COLOR = "#e67e22"
NORMAL_COLOR = "#7f8c8d"


def pick_instances(catalog: Catalog, instance_class: int, count: int = PER_CLASS) -> list[Instance]:
    """Up to `count` real instances of a class, one per well first, in catalog ID order."""
    chosen: list[Instance] = []
    seen: set[str | None] = set()
    pool = sorted(
        (i for i in catalog.by_tier("real") if i.class_folder == instance_class),
        key=lambda i: i.catalog_id,
    )
    for instance in pool:
        if instance.well_id not in seen:
            chosen.append(instance)
            seen.add(instance.well_id)
        if len(chosen) == count:
            return chosen
    for instance in pool:
        if instance not in chosen and len(chosen) < count:
            chosen.append(instance)
    return chosen


def _plot_instance(ax_signal: Axes, ax_labels: Axes, frame: pd.DataFrame, title: str) -> None:
    step = max(1, len(frame) // MAX_POINTS)
    view = frame.iloc[::step]
    x = np.arange(len(frame))[::step] / 3600.0
    for column in SENSOR_COLUMNS:
        series = frame[column]
        if series.notna().sum() == 0 or series.nunique() < 2:
            continue
        z = (view[column] - series.mean()) / series.std()
        ax_signal.plot(x, z.clip(-6, 6), lw=0.6)
    ax_signal.set_title(title, fontsize=9, loc="left")
    ax_signal.set_ylabel("sensors (z)")
    codes = view[CLASS_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    for lo, hi, color in ((-0.5, 0.5, NORMAL_COLOR), (99.5, 109.5, TRANSIENT_COLOR)):
        mask = (codes >= lo) & (codes <= hi)
        ax_labels.fill_between(x, 0, 1, where=mask, color=color, step="mid", linewidth=0)
    steady = (codes >= 0.5) & (codes <= 9.5)
    ax_labels.fill_between(x, 0, 1, where=steady, color=STEADY_COLOR, step="mid", linewidth=0)
    ax_labels.set_yticks([])
    ax_labels.set_xlabel("hours from file start")
    ax_labels.set_xlim(ax_signal.get_xlim())


def plot_class(
    catalog: Catalog,
    instance_class: int,
    load: Callable[[Instance], pd.DataFrame],
    out_dir: Path,
) -> Path | None:
    """Write `class_<n>.png`; returns None when the class has no real instance."""
    picks = pick_instances(catalog, instance_class)
    if not picks:
        return None
    fig, axes = plt.subplots(
        2 * len(picks),
        1,
        figsize=(12, 3.4 * len(picks)),
        gridspec_kw={"height_ratios": [4, 0.5] * len(picks)},
    )
    axes = np.atleast_1d(axes)
    for n, instance in enumerate(picks):
        frame = load(instance)
        title = (
            f"class {instance_class} | instance {instance.catalog_id[:8]} | "
            f"{len(frame)} rows | grey normal, orange transient, red steady, blank unlabeled"
        )
        _plot_instance(axes[2 * n], axes[2 * n + 1], frame, title)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"class_{instance_class}.png"
    fig.savefig(path, dpi=70)
    plt.close(fig)
    return path
