"""The task prompt `reset()` returns.

It must stay free of anything `leakage.find_leaks` flags: no slashes, no dates, and none of
the identity words.
"""

from __future__ import annotations

from well_bench.env.config import EnvConfig

EVENT_TYPES: tuple[tuple[int, str], ...] = (
    (0, "Normal operation"),
    (1, "Abrupt increase of BSW (basic sediment and water)"),
    (2, "Spurious closure of the DHSV (downhole safety valve)"),
    (3, "Severe slugging"),
    (4, "Flow instability"),
    (5, "Rapid productivity loss"),
    (6, "Quick restriction in the production choke"),
    (7, "Scaling in the production choke"),
    (8, "Hydrate in the production line"),
    (9, "Hydrate in the service line"),
)


def build_prompt(window_length_s: int, config: EnvConfig) -> str:
    events = "\n".join(f"  {code}: {name}" for code, name in EVENT_TYPES)
    return f"""You are diagnosing an offshore oil well from {window_length_s} seconds of sensor \
data sampled once per second.
Decide which single event type the window shows and, if it is an event, the second at which \
it begins.

Time is in seconds from the start of the window, so the window covers 0 to {window_length_s}.
Some readings can be missing; they appear as null.

Event types:
{events}

Tools (read-only):
  list_sensors() - names of the sensors that have data in this window.
  get_readings(sensor, start, end, max_points) - raw readings of one sensor. At most \
{config.max_points} samples come back; for longer ranges they are evenly spaced and the result \
says truncated.
  get_summary_stats(sensor, start, end) - sample counts, min, max, mean, std, median, p10 and p90 \
of one sensor over a range.
  submit(event_type, onset_seconds) - your final answer, allowed once. Use onset_seconds = null \
for normal operation.

You have {config.max_tool_calls} tool calls in total, submit included. If they run out before \
you submit, the episode ends with no answer.
Each tool output is limited to {config.max_output_chars} characters."""
