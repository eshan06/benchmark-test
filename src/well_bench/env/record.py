"""The episode record: everything about one episode a log needs, and nothing a model sees twice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from well_bench.tasks.models import Answer, FieldScores

EndReason = Literal["submitted", "tool_budget"]
MAX_LOGGED_STRING = 200
type Logged = bool | int | float | str | list[Logged] | None


def sanitize(value: object) -> Logged:
    """Make a model-supplied argument safe and small enough to log."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return value[:MAX_LOGGED_STRING]
    if isinstance(value, list | tuple):
        return [sanitize(v) for v in value[:20]]
    return f"<{type(value).__name__}>"


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One tool call: its arguments, output size, truncation flag and whether it was refused."""

    index: int
    tool: str
    arguments: dict[str, Logged]
    output_chars: int
    truncated: bool
    is_error: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "tool": self.tool,
            "arguments": self.arguments,
            "output_chars": self.output_chars,
            "truncated": self.truncated,
            "is_error": self.is_error,
        }


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """A snapshot of one episode.

    `ignored_calls` counts calls made after the episode ended (they were refused and not
    counted against the budget).
    `end_reason` is None while the episode is still running.
    This record is for logs and holds the task ID, tier and split; it is never shown to a model.
    """

    task_id: str
    tier: str
    split: str
    max_tool_calls: int
    calls: tuple[CallRecord, ...]
    ignored_calls: int
    end_reason: EndReason | None
    answer: Answer | None
    scores: FieldScores | None

    @property
    def terminated(self) -> bool:
        return self.end_reason == "submitted"

    @property
    def truncated(self) -> bool:
        return self.end_reason == "tool_budget"

    @property
    def truncated_calls(self) -> int:
        return sum(c.truncated for c in self.calls)

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "tier": self.tier,
            "split": self.split,
            "max_tool_calls": self.max_tool_calls,
            "calls": [c.to_dict() for c in self.calls],
            "ignored_calls": self.ignored_calls,
            "end_reason": self.end_reason,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "truncated_calls": self.truncated_calls,
            "answer": None if self.answer is None else self.answer.to_dict(),
            "scores": (
                None
                if self.scores is None
                else {"event_type": self.scores.event_type, "onset": self.scores.onset}
            ),
        }
