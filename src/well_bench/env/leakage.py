"""Guard against identity leaks in anything a model can read.

Folder names, file names, well IDs, catalog and task IDs, real timestamps and the `class`
and `state` label columns all reveal the answer or the source.
`find_leaks` scans a text for them.
The environment runs it on every output and on the prompt, so a leak is a bug that fails
loudly instead of reaching a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("path separator", re.compile(r"[/\\]")),
    ("file extension", re.compile(r"\.(parquet|jsonl?|csv|npy|pkl|txt)\b", re.IGNORECASE)),
    ("well id", re.compile(r"WELL[-_ ]?\d", re.IGNORECASE)),
    ("source prefix", re.compile(r"\b(SIMULATED|DRAWN)[_-]", re.IGNORECASE)),
    ("catalog id", re.compile(r"\bw[0-9a-f]{11}\b")),
    ("opaque hex id", re.compile(r"\b[0-9a-f]{16,}\b", re.IGNORECASE)),
    ("calendar date", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("clock time", re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")),
    (
        "identity word",
        re.compile(
            r"\b(class|classes|state|label|labels|timestamp|filename|folder|catalog|dataset)\b",
            re.IGNORECASE,
        ),
    ),
)


class LeakageError(RuntimeError):
    """Model-visible text contained identity information; this is a bug in the environment."""


def find_leaks(text: str, literals: Iterable[str] = ()) -> list[str]:
    """Return the names of every forbidden pattern or literal found in `text`."""
    found = [name for name, pattern in FORBIDDEN_PATTERNS if pattern.search(text)]
    found.extend(f"literal {lit!r}" for lit in literals if lit and lit in text)
    return found


def check_clean(text: str, literals: Iterable[str] = ()) -> None:
    """Raise `LeakageError` if `text` contains anything `find_leaks` flags."""
    leaks = find_leaks(text, literals)
    if leaks:
        raise LeakageError(f"model-visible text leaks: {', '.join(leaks)}")
