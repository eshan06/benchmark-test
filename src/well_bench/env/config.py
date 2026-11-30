"""Environment budgets."""

from __future__ import annotations

from dataclasses import dataclass

MIN_OUTPUT_CHARS = 500


@dataclass(frozen=True, slots=True)
class EnvConfig:
    """Limits that bound one episode.

    `max_tool_calls` counts every call of an active episode (errors and submit included).
    `max_points` caps the samples one `get_readings` call returns, whatever the model asks.
    `max_output_chars` caps the text of any single tool output.
    """

    max_tool_calls: int = 30
    max_points: int = 200
    max_output_chars: int = 6000

    def __post_init__(self) -> None:
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1")
        if self.max_points < 1:
            raise ValueError("max_points must be at least 1")
        if self.max_output_chars < MIN_OUTPUT_CHARS:
            raise ValueError(f"max_output_chars must be at least {MIN_OUTPUT_CHARS}")
