"""Strict parsing of a model's submission into exactly one `Answer`.

A submission is one JSON object with exactly the keys `event_type` and `onset_s`:

    {"event_type": 5, "onset_s": 742}      an event and its onset, in whole seconds
    {"event_type": 0, "onset_s": null}     normal operation, so no onset

Anything else is a `ParseError`, and the grader scores it zero.
That covers lists, ranges, several answers, hedged or prose text, code fences or any text
around the object, extra or missing or duplicate keys, strings or booleans where numbers
belong, floats (even `742.0`), `NaN` and `Infinity`.
Event type is an integer 0-9 and onset an integer from 0 to `MAX_ONSET_S`.
Whether the onset suits the event type (for example a null onset for a fault) is left to the
grader, which scores each field on its own.
A submission already split into a mapping (a tool call's arguments) follows the same rules.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import cast

from well_bench.tasks.models import NUM_EVENT_TYPES, Answer

MAX_SUBMISSION_CHARS = 512
MAX_ONSET_S = 1_000_000
ANSWER_KEYS = frozenset({"event_type", "onset_s"})


class ParseError(ValueError):
    """The submission is not exactly one well-formed answer."""


def _reject_constant(name: str) -> object:
    raise ParseError(f"{name} is not a valid number")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ParseError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_answer(raw: str | Mapping[str, object]) -> Answer:
    """Parse one submission into an `Answer`, or raise `ParseError`."""
    if isinstance(raw, str):
        if len(raw) > MAX_SUBMISSION_CHARS:
            raise ParseError("submission is too long to be a single answer")
        try:
            decoded: object = json.loads(
                raw,
                object_pairs_hook=_no_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except json.JSONDecodeError as exc:
            raise ParseError(f"not a single JSON object: {exc.msg}") from exc
        except RecursionError as exc:
            raise ParseError("submission is nested too deeply") from exc
    else:
        decoded = raw
    if not isinstance(decoded, Mapping):
        raise ParseError("submission must be one JSON object")
    fields = cast("Mapping[str, object]", decoded)
    if set(fields) != ANSWER_KEYS:
        raise ParseError(f"expected exactly the keys {sorted(ANSWER_KEYS)}, got {sorted(fields)}")
    event_type = fields["event_type"]
    if not _is_int(event_type) or not 0 <= cast("int", event_type) < NUM_EVENT_TYPES:
        raise ParseError(f"event_type must be an integer 0-9, got {event_type!r}")
    onset = fields["onset_s"]
    if onset is not None and (not _is_int(onset) or not 0 <= cast("int", onset) <= MAX_ONSET_S):
        raise ParseError(f"onset_s must be null or an integer 0-{MAX_ONSET_S}, got {onset!r}")
    return Answer(
        event_type=cast("int", event_type),
        onset_s=None if onset is None else float(cast("int", onset)),
    )
