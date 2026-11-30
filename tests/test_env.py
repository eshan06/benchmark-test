from __future__ import annotations

import dataclasses
import json
import math
import random

import numpy as np
import pandas as pd
import pytest

from tests.env_helpers import Case, StubGrader, make_cases
from well_bench.data.schema import CLASS_COLUMN, SENSOR_COLUMNS, STATE_COLUMN
from well_bench.env import (
    TOOL_NAMES,
    TOOL_SPECS,
    EnvConfig,
    LeakageError,
    WellEnv,
    environment,
    find_leaks,
)
from well_bench.env.leakage import check_clean
from well_bench.env.tools import ToolOutput
from well_bench.tasks.models import Answer, AnswerKey, Grader, TaskData, TaskSpec

NAN_SENSORS = {"ABER-CKGL", "QBS"}  # all-NaN in every fixture instance


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> list[Case]:
    found = make_cases(tmp_path_factory.mktemp("env"))
    assert found, "fixture build produced no tasks"
    return found


@pytest.fixture
def case(cases: list[Case]) -> Case:
    return cases[0]


def _json(text: str) -> dict[str, object]:
    out = json.loads(text)
    assert isinstance(out, dict)
    return out


def test_stub_grader_satisfies_the_grader_interface() -> None:
    grader: Grader = StubGrader()
    assert grader.grade(Answer(1, 5.0), AnswerKey(1, 5.0)).event_type == 1.0


def test_scripted_episode_runs_to_submit_and_is_graded(case: Case) -> None:
    env = case.env()
    prompt = env.reset()
    assert str(case.spec.window_length_s) in prompt
    assert not env.done

    sensors = _json(env.list_sensors().text)["sensors"]
    assert isinstance(sensors, list)
    assert set(sensors) == set(SENSOR_COLUMNS) - NAN_SENSORS
    for name in sensors[:3]:
        assert not env.get_summary_stats(name).is_error
    assert not env.get_readings(sensors[0], 0, 60, 10).is_error
    assert not env.done

    out = env.submit(case.key.event_type, case.key.onset_s)
    assert not out.is_error
    assert env.terminated and not env.truncated and env.done
    assert env.end_reason == "submitted"
    assert env.scores is not None
    assert (env.scores.event_type, env.scores.onset) == (1.0, 1.0)
    assert "score" not in out.text and "correct" not in out.text

    record = env.record
    assert record.terminated and not record.truncated
    assert record.answer == Answer(case.key.event_type, case.key.onset_s)
    assert [c.tool for c in record.calls][-1] == "submit"
    assert [c.index for c in record.calls] == list(range(len(record.calls)))
    assert json.loads(json.dumps(record.to_dict()))["end_reason"] == "submitted"


def test_wrong_answer_is_scored_lower(case: Case) -> None:
    env = case.env()
    other = (case.key.event_type + 1) % 10
    env.submit(other, 3.0)
    assert env.scores is not None
    assert env.scores.event_type == 0.0


def test_submit_twice_is_refused(case: Case) -> None:
    env = case.env()
    env.submit(case.key.event_type, case.key.onset_s)
    first = env.record
    second = env.submit(0, None)
    assert second.is_error
    assert env.record.answer == first.answer
    assert env.scores == first.scores
    assert env.record.ignored_calls == 1
    assert len(env.record.calls) == len(first.calls)
    assert env.get_readings("P-TPT").is_error


@pytest.mark.parametrize(
    ("event_type", "onset"),
    [
        (10, 5.0),
        (-1, 5.0),
        (True, 5.0),
        ("3", 5.0),
        (None, 5.0),
        (3, "5"),
        (3, math.nan),
        (3, math.inf),
        (3, -1.0),
        (3, 10**6),
        (3, True),
    ],
)
def test_invalid_submit_is_refused_and_can_be_retried(
    case: Case, event_type: object, onset: object
) -> None:
    env = case.env()
    out = env.submit(event_type, onset)
    assert out.is_error
    assert not env.done and env.record.answer is None and env.scores is None
    assert not env.submit(case.key.event_type, case.key.onset_s).is_error
    assert env.terminated


def test_submit_accepts_integral_float_event_type_and_null_onset(case: Case) -> None:
    env = case.env()
    assert not env.call("submit", {"event_type": 0.0, "onset_seconds": None}).is_error
    assert env.record.answer == Answer(0, None)


def test_submit_requires_both_fields(case: Case) -> None:
    env = case.env()
    assert env.call("submit", {"event_type": 1}).is_error
    assert env.call("submit", {}).is_error
    assert env.call("submit", {"event_type": 1, "onset_seconds": 2, "extra": 1}).is_error
    assert not env.done


def test_tool_budget_truncates_the_episode(case: Case) -> None:
    env = case.env(EnvConfig(max_tool_calls=3))
    for _ in range(2):
        out = env.list_sensors()
        assert not env.done
        assert "calls_remaining" in out.text
    last = env.list_sensors()
    assert env.truncated and not env.terminated and env.done
    assert env.end_reason == "tool_budget"
    assert "budget" in last.text
    assert env.scores is None and env.record.answer is None
    again = env.submit(case.key.event_type, case.key.onset_s)
    assert again.is_error
    assert env.record.ignored_calls == 1
    assert env.scores is None and env.record.answer is None
    assert env.record.truncated and len(env.record.calls) == 3


def test_a_submit_on_the_last_call_still_terminates(case: Case) -> None:
    env = case.env(EnvConfig(max_tool_calls=2))
    env.list_sensors()
    env.submit(case.key.event_type, case.key.onset_s)
    assert env.terminated and not env.truncated


def test_errors_count_against_the_budget(case: Case) -> None:
    env = case.env(EnvConfig(max_tool_calls=2))
    assert env.call("nope").is_error
    assert env.call("get_readings", {"sensor": "nope"}).is_error
    assert env.truncated


def test_reset_starts_a_fresh_episode(case: Case) -> None:
    env = case.env(EnvConfig(max_tool_calls=2))
    first = env.reset()
    env.list_sensors()
    env.list_sensors()
    assert env.truncated
    assert env.reset() == first
    assert not env.done and env.calls_remaining == 2
    assert env.record.calls == () and env.record.ignored_calls == 0
    assert not env.list_sensors().is_error


def test_readings_are_downsampled_and_flagged_truncated(case: Case) -> None:
    env = case.env()
    length = case.spec.window_length_s
    out = env.get_readings("P-TPT", 0, length, 10)
    body = _json(out.text)
    points = body["points"]
    assert isinstance(points, list)
    assert out.truncated and body["truncated"] is True
    assert body["n_in_range"] == length and body["n_returned"] == len(points) == 10
    assert points[0][0] == 0 and points[-1][0] == length - 1
    times = [p[0] for p in points]
    assert times == sorted(set(times))
    assert env.record.calls[-1].truncated is True
    assert env.record.truncated_calls == 1


def test_small_ranges_come_back_whole_and_unflagged(case: Case) -> None:
    env = case.env()
    out = env.get_readings("P-TPT", 10, 20)
    body = _json(out.text)
    assert not out.truncated and body["truncated"] is False
    assert body["n_in_range"] == body["n_returned"] == 10
    assert [p[0] for p in body["points"]] == list(range(10, 20))  # type: ignore[attr-defined]
    assert env.record.calls[-1].truncated is False


def test_readings_values_match_the_source_and_missing_is_null(case: Case) -> None:
    env = case.env()
    raw = case.source.load(case.spec).sensors
    body = _json(env.get_readings("P-TPT", 0, 5).text)
    expected = [float(f"{v:.8g}") for v in raw["P-TPT"].to_numpy()[:5]]
    got = [p[1] for p in body["points"]]  # type: ignore[attr-defined]
    assert got == pytest.approx(expected)
    assert env.get_readings("QBS").is_error  # all-NaN sensors are not live


def test_max_points_is_capped_by_config_not_the_model(case: Case) -> None:
    env = case.env(EnvConfig(max_points=7))
    body = _json(env.get_readings("P-TPT", max_points=10_000).text)
    assert body["n_returned"] == 7 and body["truncated"] is True
    assert env.get_readings("P-TPT", max_points=0).is_error
    assert env.get_readings("P-TPT", max_points="5").is_error


def test_output_size_cap_forces_further_downsampling(case: Case) -> None:
    env = case.env(EnvConfig(max_points=500, max_output_chars=500))
    out = env.get_readings("P-TPT")
    body = _json(out.text)
    assert len(out.text) <= 500
    assert out.truncated and body["truncated"] is True
    assert int(body["n_returned"]) < case.spec.window_length_s  # type: ignore[call-overload]
    assert env.record.calls[-1].output_chars == len(out.text)


def test_time_range_is_clamped_to_the_window_and_empty_ranges_error(case: Case) -> None:
    env = case.env()
    length = case.spec.window_length_s
    body = _json(env.get_readings("P-TPT", -50, length + 500, 10_000).text)
    assert body["n_in_range"] == length
    assert env.get_readings("P-TPT", 50, 50).is_error
    assert env.get_readings("P-TPT", 70, 10).is_error
    assert env.get_readings("P-TPT", length + 5, length + 9).is_error
    for bad in (math.nan, math.inf, "0", True):
        assert env.get_readings("P-TPT", start=bad).is_error


def test_huge_integers_are_tool_errors_not_crashes(case: Case) -> None:
    env = case.env()
    huge = 10**400
    for sign in (huge, -huge):
        assert env.get_readings("P-TPT", start=sign).is_error
        assert env.get_readings("P-TPT", end=sign).is_error
        assert env.get_summary_stats("P-TPT", start=sign).is_error
        assert env.submit(case.key.event_type, sign).is_error
    assert not env.get_readings("P-TPT", max_points=huge).is_error
    assert not env.done


def test_summary_stats_are_descriptive_only(case: Case) -> None:
    env = case.env()
    raw = case.source.load(case.spec).sensors["P-TPT"].to_numpy()
    body = _json(env.get_summary_stats("P-TPT", 0, 100).text)
    window = raw[:100]
    assert body["n_samples"] == 100 and body["n_missing"] == 0
    assert body["min"] == pytest.approx(window.min())
    assert body["max"] == pytest.approx(window.max())
    assert body["mean"] == pytest.approx(window.mean())
    assert body["std"] == pytest.approx(window.std())
    assert body["median"] == pytest.approx(np.median(window))
    assert set(body) == {
        "n_samples",
        "n_missing",
        "min",
        "max",
        "mean",
        "std",
        "median",
        "p10",
        "p90",
        "calls_remaining",
    }


def test_summary_stats_of_missing_data_are_null() -> None:
    sensors = _frame_with(missing_prefix=30)
    env = _make_env(sensors)
    body = _json(env.get_summary_stats("P-TPT", 0, 20).text)
    assert body["n_missing"] == 20 and body["min"] is None and body["mean"] is None
    partial = _json(env.get_summary_stats("P-TPT", 0, 60).text)
    assert partial["n_missing"] == 30 and partial["min"] is not None
    readings = _json(env.get_readings("P-TPT", 0, 5).text)
    assert [p[1] for p in readings["points"]] == [None] * 5  # type: ignore[attr-defined]


def test_unknown_tool_and_stray_arguments_are_errors(case: Case) -> None:
    env = case.env()
    assert env.call("get_label", {}).is_error
    assert env.call("list_sensors", {"x": 1}).is_error
    assert env.call("get_readings", {"sensor": "P-TPT", "label": 1}).is_error
    assert env.call("get_readings", {}).is_error
    assert env.call("get_summary_stats", {"sensor": ["P-TPT"]}).is_error
    assert {s.name for s in TOOL_SPECS} == set(TOOL_NAMES)


def test_error_messages_never_echo_arguments(case: Case) -> None:
    env = case.env()
    probe = "WELL-00042_20170201010207.parquet /dataset/3/ class state"
    for out in (
        env.get_readings(probe),
        env.get_summary_stats(probe),
        env.call(probe),
        env.call("list_sensors", {probe: 1}),
        env.submit(probe, probe),
    ):
        assert out.is_error
        assert "WELL" not in out.text and "parquet" not in out.text and "dataset" not in out.text
        assert find_leaks(out.text) == []


def test_environment_rejects_data_that_carries_labels_or_timestamps(case: Case) -> None:
    data = case.source.load(case.spec)

    def env_for(frame: pd.DataFrame) -> WellEnv:
        class Source:
            def load(self, spec: TaskSpec) -> TaskData:
                return TaskData(spec=spec, sensors=frame)

        return WellEnv(case.spec, Source(), case.key, StubGrader())

    labeled = data.sensors.assign(**{CLASS_COLUMN: 1.0})
    with pytest.raises(ValueError, match="exactly the sensor columns"):
        env_for(labeled)
    with pytest.raises(ValueError, match="exactly the sensor columns"):
        env_for(data.sensors.assign(**{STATE_COLUMN: 0.0}).drop(columns=["QBS"]))
    stamped = data.sensors.copy()
    stamped.index = pd.date_range("2017-02-01", periods=len(stamped), freq="1s", name="t_s")
    with pytest.raises(ValueError, match="relative seconds"):
        env_for(stamped)
    shifted = data.sensors.copy()
    shifted.index = shifted.index + 10_000
    with pytest.raises(ValueError, match="inside the window"):
        env_for(shifted)
    other = dataclasses.replace(case.spec, task_id="other")

    class WrongSource:
        def load(self, spec: TaskSpec) -> TaskData:
            return TaskData(spec=other, sensors=data.sensors)

    with pytest.raises(ValueError, match="different task"):
        WellEnv(case.spec, WrongSource(), case.key, StubGrader())


def test_leak_scanner_flags_known_leaks() -> None:
    assert find_leaks('{"sensors":["P-TPT","T-TPT"],"calls_remaining":3}') == []
    for leak in (
        "dataset/3/WELL-00001_20170201010207.parquet",
        "WELL-00001",
        "SIMULATED_00007",
        "w33ef3006c21",
        "0123456789abcdef",
        "2017-02-01",
        "01:02:07",
        "the class is 3",
        "state column",
        "timestamp",
    ):
        assert find_leaks(leak), leak
    assert find_leaks("abc", ["abc"]) == ["literal 'abc'"]
    with pytest.raises(LeakageError):
        check_clean("see dataset")


def test_prompt_is_clean_and_lists_every_event_type(cases: list[Case]) -> None:
    for case in cases:
        prompt = case.env().reset()
        assert find_leaks(prompt, case.forbidden_literals()) == []
        for code in range(10):
            assert f"{code}:" in prompt
        assert str(EnvConfig().max_tool_calls) in prompt


# ---- property tests: random tool calls never leak ----------------------------------------

JUNK: list[object] = [
    None,
    True,
    False,
    0,
    1,
    -7,
    3.5,
    1e308,
    float("nan"),
    float("inf"),
    "",
    "P-TPT",
    "QBS",
    "class",
    "state",
    "WELL-00001",
    "dataset/3/WELL-00001_20170201010207.parquet",
    "2017-02-01 01:02:07",
    "../../etc/passwd",
    ["P-TPT"],
    {"a": 1},
]


def _rand_value(rng: random.Random, live: list[str]) -> object:
    roll = rng.random()
    if roll < 0.35:
        return rng.choice(live)
    if roll < 0.65:
        return rng.uniform(-100, 2500)
    return rng.choice(JUNK)


def _rand_call(rng: random.Random, live: list[str]) -> tuple[str, dict[str, object]]:
    name = rng.choice([*TOOL_NAMES, *TOOL_NAMES, "get_label", "get_class", "", "x/y"])
    keys = ["sensor", "start", "end", "max_points", "event_type", "onset_seconds", "label"]
    args: dict[str, object] = {}
    if rng.random() < 0.8:
        for key in rng.sample(keys, rng.randint(0, 4)):
            args[key] = _rand_value(rng, live)
    if name == "get_readings" and rng.random() < 0.7:
        args["sensor"] = rng.choice(live)
    return name, args


def _times(value: object, bound: float) -> None:
    """Every time stamp in a `points` list is a small relative number, never an epoch."""
    assert isinstance(value, list)
    for point in value:
        assert isinstance(point, list) and len(point) == 2
        assert isinstance(point[0], int | float) and 0 <= point[0] <= bound


@pytest.mark.parametrize("seed", range(12))
def test_random_tool_calls_never_leak_identity(cases: list[Case], seed: int) -> None:
    rng = random.Random(seed)
    for case in cases:
        literals = case.forbidden_literals()
        env = case.env()
        live = sorted(set(SENSOR_COLUMNS) - NAN_SENSORS)
        for _ in range(4):
            env.reset()
            for _ in range(rng.randint(5, 45)):
                name, args = _rand_call(rng, live)
                if name == "submit" and rng.random() < 0.8:
                    continue  # keep most episodes running long enough to exercise the reads
                out = env.call(name, args)
                assert find_leaks(out.text, literals) == [], (name, args, out.text)
                assert len(out.text) <= env.config.max_output_chars
                if not out.is_error:
                    body = json.loads(out.text)
                    if name == "get_readings":
                        _times(body["points"], case.spec.window_length_s)
                    flat = json.dumps(body)
                    assert "NaN" not in flat and "Infinity" not in flat
                if env.done:
                    break
            record = json.dumps(env.record.to_dict())
            for literal in (case.instance.raw_path, case.instance.catalog_id):
                assert literal not in record
            assert env.record.max_tool_calls == env.config.max_tool_calls
            assert len(env.record.calls) <= env.config.max_tool_calls


def test_every_output_is_clean_across_tools_ranges_and_caps(cases: list[Case]) -> None:
    for case in cases:
        literals = case.forbidden_literals()
        length = case.spec.window_length_s
        for cap in (1, 5, 50, 500):
            env = case.env(EnvConfig(max_tool_calls=500, max_points=cap, max_output_chars=2000))
            outputs = [env.list_sensors().text]
            for sensor in sorted(set(SENSOR_COLUMNS) - NAN_SENSORS):
                for start, end in ((0, length), (0, 7), (length // 2, length), (3, 4)):
                    outputs.append(env.get_readings(sensor, start, end).text)
                    outputs.append(env.get_summary_stats(sensor, start, end).text)
            for text in outputs:
                assert find_leaks(text, literals) == []
                assert len(text) <= 2000


def test_output_guard_fails_loudly_if_a_tool_ever_leaks(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard is a second layer: a tool that echoed a source field must not reach a model."""
    leak = ToolOutput(f'{{"sensors":["{case.instance.raw_path}"]}}')
    monkeypatch.setattr(environment, "list_sensors", lambda *_args: leak)
    with pytest.raises(LeakageError):
        case.env().list_sensors()


def _frame_with(missing_prefix: int, length: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = rng.normal(100.0, 5.0, size=(length, len(SENSOR_COLUMNS)))
    frame = pd.DataFrame(data, columns=list(SENSOR_COLUMNS))
    frame.loc[:, "P-TPT"] = frame["P-TPT"].astype("float64")
    frame.loc[: missing_prefix - 1, "P-TPT"] = np.nan
    frame.index = pd.Index(np.arange(length, dtype="float64"), name="t_s")
    return frame


def _make_env(frame: pd.DataFrame) -> WellEnv:
    from well_bench.tasks.models import AnswerKey as Key
    from well_bench.tasks.models import TaskSpec as Spec

    spec = Spec("t0", "r0", "real", "dev", 100, 100 + len(frame), 100)

    class Source:
        def load(self, s: TaskSpec) -> TaskData:
            return TaskData(spec=s, sensors=frame)

    return WellEnv(spec, Source(), Key(0, None), StubGrader())
