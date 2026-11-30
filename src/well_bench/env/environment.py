"""`WellEnv`: one episode of the diagnosis task, as a plain Python object.

Flow: `reset()` returns the prompt, then tools are called with `call(name, arguments)`
(or the named methods) until `submit` succeeds (the episode is *terminated*) or the call
budget runs out (the episode is *truncated*).
The answer key and grader live inside the environment and are used once, on submit; no tool
output ever carries the key, the score, or anything about the source instance.
"""

from __future__ import annotations

from collections.abc import Mapping

from well_bench.env.config import EnvConfig
from well_bench.env.leakage import check_clean
from well_bench.env.prompt import build_prompt
from well_bench.env.record import CallRecord, EndReason, EpisodeRecord, sanitize
from well_bench.env.tools import (
    ALLOWED_ARGUMENTS,
    JsonValue,
    SensorView,
    ToolError,
    ToolOutput,
    check_arguments,
    get_readings,
    get_summary_stats,
    list_sensors,
    parse_submission,
)
from well_bench.tasks.models import Answer, AnswerKey, FieldScores, Grader, TaskSource, TaskSpec

_OVER = "The episode is over; no further tool calls are accepted."
_BUDGET_NOTE = "The tool call budget is used up; the episode has ended without an answer."


class WellEnv:
    """One task, one episode at a time; `reset()` starts a fresh episode on the same task."""

    def __init__(
        self,
        spec: TaskSpec,
        source: TaskSource,
        key: AnswerKey,
        grader: Grader,
        config: EnvConfig | None = None,
    ) -> None:
        self._spec = spec
        self._key = key
        self._grader = grader
        self._config = config or EnvConfig()
        data = source.load(spec)
        if data.spec != spec:
            raise ValueError("the task source returned data for a different task")
        self._view = SensorView.from_frame(data.sensors, spec.window_length_s)
        self._prompt = build_prompt(spec.window_length_s, self._config)
        self._literals = (spec.task_id, spec.instance_ref)
        check_clean(self._prompt, self._literals)
        self._start_episode()

    def __repr__(self) -> str:
        return f"WellEnv(calls={len(self._calls)}/{self._config.max_tool_calls}, end={self._end})"

    def _start_episode(self) -> None:
        self._calls: list[CallRecord] = []
        self._ignored = 0
        self._end: EndReason | None = None
        self._answer: Answer | None = None
        self._scores: FieldScores | None = None

    def reset(self) -> str:
        """Start a fresh episode and return the task prompt."""
        self._start_episode()
        return self._prompt

    @property
    def config(self) -> EnvConfig:
        return self._config

    @property
    def done(self) -> bool:
        return self._end is not None

    @property
    def terminated(self) -> bool:
        return self._end == "submitted"

    @property
    def truncated(self) -> bool:
        return self._end == "tool_budget"

    @property
    def end_reason(self) -> EndReason | None:
        return self._end

    @property
    def calls_remaining(self) -> int:
        return self._config.max_tool_calls - len(self._calls)

    @property
    def scores(self) -> FieldScores | None:
        """Per-field scores of the submitted answer, or None before a successful submit."""
        return self._scores

    @property
    def record(self) -> EpisodeRecord:
        return EpisodeRecord(
            task_id=self._spec.task_id,
            tier=self._spec.tier,
            split=self._spec.split,
            max_tool_calls=self._config.max_tool_calls,
            calls=tuple(self._calls),
            ignored_calls=self._ignored,
            end_reason=self._end,
            answer=self._answer,
            scores=self._scores,
        )

    def list_sensors(self) -> ToolOutput:
        return self.call("list_sensors", {})

    def get_readings(
        self,
        sensor: object,
        start: object = None,
        end: object = None,
        max_points: object = None,
    ) -> ToolOutput:
        arguments = {"sensor": sensor, "start": start, "end": end, "max_points": max_points}
        return self.call("get_readings", {k: v for k, v in arguments.items() if v is not None})

    def get_summary_stats(
        self, sensor: object, start: object = None, end: object = None
    ) -> ToolOutput:
        arguments = {"sensor": sensor, "start": start, "end": end}
        return self.call("get_summary_stats", {k: v for k, v in arguments.items() if v is not None})

    def submit(self, event_type: object, onset_seconds: object) -> ToolOutput:
        return self.call("submit", {"event_type": event_type, "onset_seconds": onset_seconds})

    def call(self, name: str, arguments: Mapping[str, object] | None = None) -> ToolOutput:
        """Run one tool call and update the budget, the record and the end state."""
        args: Mapping[str, object] = arguments or {}
        if self._end is not None:
            self._ignored += 1
            return ToolOutput(_OVER, is_error=True)
        last_call = self.calls_remaining <= 1
        meta: dict[str, JsonValue] = {"calls_remaining": self.calls_remaining - 1}
        if last_call:
            meta["note"] = _BUDGET_NOTE
        submitted: Answer | None = None
        try:
            if name not in ALLOWED_ARGUMENTS:
                raise ToolError(
                    "unknown tool; use list_sensors, get_readings, get_summary_stats or submit"
                )
            check_arguments(name, args, ALLOWED_ARGUMENTS[name])
            if name == "list_sensors":
                out = list_sensors(self._view, meta)
            elif name == "get_readings":
                out = get_readings(
                    self._view,
                    args,
                    meta,
                    max_points_cap=self._config.max_points,
                    max_chars=self._config.max_output_chars,
                )
            elif name == "get_summary_stats":
                out = get_summary_stats(self._view, args, meta)
            else:
                event_type, onset = parse_submission(args, self._spec.window_length_s)
                submitted = Answer(event_type, onset)
                out = ToolOutput('{"status":"answer recorded"}')
        except ToolError as error:
            out = ToolOutput(f"Error: {error}", is_error=True)
        if submitted is not None:
            self._answer = submitted
            self._scores = self._grader.grade(submitted, self._key)
            self._end = "submitted"
        elif last_call:
            self._end = "tool_budget"
            if out.is_error:
                out = ToolOutput(f"{out.text} {_BUDGET_NOTE}", out.truncated, True)
        check_clean(out.text, self._literals)
        if len(out.text) > self._config.max_output_chars:
            out = ToolOutput(out.text[: self._config.max_output_chars], True, out.is_error)
        self._calls.append(
            CallRecord(
                index=len(self._calls),
                tool=name[:64],
                arguments={str(k)[:64]: sanitize(v) for k, v in list(args.items())[:10]},
                output_chars=len(out.text),
                truncated=out.truncated,
                is_error=out.is_error,
            )
        )
        return out
