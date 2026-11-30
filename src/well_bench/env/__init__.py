"""Environment core (M4): read-only sensor tools, one submit, budgets, leakage defenses.

Framework-free: the Inspect AI task (M5) and the RL wrapper (M6) both drive `WellEnv`.
"""

from __future__ import annotations

from well_bench.env.config import EnvConfig
from well_bench.env.environment import WellEnv
from well_bench.env.leakage import LeakageError, find_leaks
from well_bench.env.record import CallRecord, EndReason, EpisodeRecord
from well_bench.env.tools import TOOL_NAMES, TOOL_SPECS, ToolOutput, ToolSpec

__all__ = [
    "TOOL_NAMES",
    "TOOL_SPECS",
    "CallRecord",
    "EndReason",
    "EnvConfig",
    "EpisodeRecord",
    "LeakageError",
    "ToolOutput",
    "ToolSpec",
    "WellEnv",
    "find_leaks",
]
