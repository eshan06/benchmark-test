"""Task set v0 parameters, chosen from the real-tier measurements in `docs/data-note.md`."""

from __future__ import annotations

from dataclasses import dataclass

from well_bench.tasks.builder import BuildConfig
from well_bench.tasks.splits import SplitConfig

# Onset tolerance (seconds) for the strict headline pass; provisional until the grader lands.
ONSET_TOLERANCE_S = 120.0
WINDOW_S = 900
MARGIN_S = 90
V0_SEED = 0


@dataclass(frozen=True, slots=True)
class CurationRules:
    """Instance-level inclusion rules for the real tier."""

    min_live_sensors: int = 3
    min_pre_normal_rows: int = 300
    min_rows_after_onset: int = 300
    min_normal_rows: int = 3 * WINDOW_S


def v0_config(seed: int = V0_SEED) -> BuildConfig:
    """The build config of task set v0 (window, margins and split sizes)."""
    return BuildConfig(
        seed=seed,
        window_s=WINDOW_S,
        pre_margin_s=MARGIN_S,
        post_margin_s=MARGIN_S,
        pool_windows_per_instance=0,
        splits=SplitConfig(min_dev_wells=9),
    )
