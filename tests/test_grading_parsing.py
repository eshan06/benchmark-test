from __future__ import annotations

import pytest

from well_bench.grading import MAX_ONSET_S, ParseError, parse_answer
from well_bench.tasks.models import Answer


def test_parses_an_event_and_a_normal_answer() -> None:
    assert parse_answer('{"event_type": 5, "onset_s": 742}') == Answer(5, 742.0)
    assert parse_answer('  {"onset_s": null, "event_type": 0}\n') == Answer(0, None)
    assert parse_answer('{"event_type": 9, "onset_s": 0}') == Answer(9, 0.0)
    assert parse_answer({"event_type": 1, "onset_s": 12}) == Answer(1, 12.0)
    assert parse_answer({"event_type": 0, "onset_s": None}) == Answer(0, None)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "null",
        "2",
        '"event_type 2"',
        "[2, 600]",
        '[{"event_type": 2, "onset_s": 600}]',
        '{"event_type": 2, "onset_s": 600} {"event_type": 2, "onset_s": 600}',
        '{"event_type": 2, "onset_s": 600} or {"event_type": 3, "onset_s": 600}',
        'Answer: {"event_type": 2, "onset_s": 600}',
        '{"event_type": 2, "onset_s": 600} probably',
        '```json\n{"event_type": 2, "onset_s": 600}\n```',
        '{"event_type": 2, "onset_s": 600,}',
        "{'event_type': 2, 'onset_s': 600}",
        '{"event_type": 2}',
        '{"onset_s": 600}',
        '{"event_type": 2, "onset_s": 600, "note": "x"}',
        '{"event_type": 2, "event_type": 2, "onset_s": 600}',
        '{"event_type": 2, "onset_s": 600, "onset_s": 600}',
        '{"event_type": [2], "onset_s": 600}',
        '{"event_type": [2, 3], "onset_s": 600}',
        '{"event_type": "2", "onset_s": 600}',
        '{"event_type": 2.0, "onset_s": 600}',
        '{"event_type": true, "onset_s": 600}',
        '{"event_type": null, "onset_s": 600}',
        '{"event_type": 10, "onset_s": 600}',
        '{"event_type": -1, "onset_s": 600}',
        '{"event_type": 2, "onset_s": 600.0}',
        '{"event_type": 2, "onset_s": 600.5}',
        '{"event_type": 2, "onset_s": 6e2}',
        '{"event_type": 2, "onset_s": "600"}',
        '{"event_type": 2, "onset_s": "about 600"}',
        '{"event_type": 2, "onset_s": [590, 610]}',
        '{"event_type": 2, "onset_s": {"from": 590, "to": 610}}',
        '{"event_type": 2, "onset_s": "590-610"}',
        '{"event_type": 2, "onset_s": true}',
        '{"event_type": 2, "onset_s": -1}',
        '{"event_type": 2, "onset_s": NaN}',
        '{"event_type": 2, "onset_s": Infinity}',
        '{"event_type": 2, "onset_s": -Infinity}',
        '{"event_type": 2, "onset_s": 1e999}',
        '{"event_type": 2, "onset_s": ' + str(MAX_ONSET_S + 1) + "}",
        '{"event_type": 2, "onset_s": ' + "9" * 200 + "}",
        "[" * 5000,
        '{"event_type": 2, "onset_s": 600}' + " " * 600,
    ],
)
def test_rejects_anything_but_exactly_one_clean_answer(raw: str) -> None:
    with pytest.raises(ParseError):
        parse_answer(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {"event_type": 2},
        {"event_type": 2, "onset_s": 600, "extra": 1},
        {"event_type": 2.0, "onset_s": 600},
        {"event_type": 2, "onset_s": 600.0},
        {"event_type": True, "onset_s": 600},
        {"event_type": 2, "onset_s": [600]},
        {"event_type": 2, "onset_s": "600"},
        {"event_type": 11, "onset_s": 600},
    ],
)
def test_mapping_submissions_follow_the_same_rules(raw: dict[str, object]) -> None:
    with pytest.raises(ParseError):
        parse_answer(raw)


def test_onset_bounds_are_inclusive() -> None:
    assert parse_answer(f'{{"event_type": 1, "onset_s": {MAX_ONSET_S}}}').onset_s == MAX_ONSET_S
    assert parse_answer('{"event_type": 1, "onset_s": 0}').onset_s == 0.0
