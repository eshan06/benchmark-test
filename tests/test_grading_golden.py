"""Golden cases: hand-computed key/answer/score expectations, locked by a hash.

The expectations in `tests/golden/grading_cases.json` were worked out by hand, not produced
by the grader.
Changing grading behavior on purpose means editing that file and `GOLDEN_SHA256` together,
so the change is reviewed as a change to the benchmark's scoring.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from well_bench.grading import GraderConfig, WellGrader, WindowKeyRule
from well_bench.tasks.models import AnswerKey
from well_bench.tasks.windows import LabelSlice

GOLDEN_PATH = Path(__file__).parent / "golden" / "grading_cases.json"
GOLDEN_SHA256 = "26b9ace6ea10f14d4888bfb3828f7065481a6f468f1c86473177e566ccd65278"


def _doc() -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(GOLDEN_PATH.read_text()))


def _labels(runs: list[list[int | None]]) -> LabelSlice:
    codes = np.concatenate(
        [np.full(n or 0, np.nan if c is None else float(c)) for c, n in runs]
    ).astype("float64")
    return LabelSlice(class_codes=codes, state_codes=np.zeros_like(codes))


def test_golden_file_is_locked() -> None:
    digest = hashlib.sha256(GOLDEN_PATH.read_bytes()).hexdigest()
    assert digest == GOLDEN_SHA256, (
        "tests/golden/grading_cases.json changed: if the scoring change is intended, "
        f"review the expectations and set GOLDEN_SHA256 to {digest}"
    )


def test_golden_file_is_not_trivially_small() -> None:
    doc = _doc()
    assert len(doc["grade_cases"]) >= 40
    assert len(doc["key_cases"]) >= 14


def test_golden_grade_cases() -> None:
    doc = _doc()
    grader = WellGrader(GraderConfig(**doc["config"]))
    for case in doc["grade_cases"]:
        grade = grader.grade_raw(case["submission"], AnswerKey.from_dict(case["key"]))
        want = case["expected"]
        where = case["name"]
        assert grade.parsed == want["parsed"], where
        assert grade.scores.event_type == want["event_type"], where
        assert grade.scores.onset == want["onset"], where
        assert grade.strict_pass == want["strict_pass"], where
        assert grade.reward == pytest.approx(want["reward"], abs=1e-9), where


def test_golden_key_cases() -> None:
    for case in _doc()["key_cases"]:
        rule = WindowKeyRule(case["pre_margin_s"], case["post_margin_s"])
        key = rule(_labels(case["labels"]), case["instance_class"])
        want = case["expected"]
        assert (None if key is None else key.to_dict()) == want, case["name"]
