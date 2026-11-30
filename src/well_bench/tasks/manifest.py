"""Manifest writer and checker.

`tasks.jsonl` holds the model-safe task rows, `answer_keys.jsonl` the keys (kept apart so a
task file can be shared without them), and `tasks.lock.json` records the sha256 and row
count of both plus the inputs that produced them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from well_bench.data.catalog import Catalog
from well_bench.tasks.builder import BuildConfig, BuildResult
from well_bench.tasks.models import AnswerKey, TaskSpec

TASKS_FILE = "tasks.jsonl"
KEYS_FILE = "answer_keys.jsonl"
LOCK_FILE = "tasks.lock.json"
LOCK_FORMAT = 1


class ManifestError(ValueError):
    """The manifest is missing, malformed or does not match its lock."""


def _dumps(row: Mapping[str, object]) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_tasks(result: BuildResult) -> bytes:
    return "".join(_dumps(t.to_dict()) + "\n" for t in result.tasks).encode()


def render_keys(result: BuildResult) -> bytes:
    return "".join(
        _dumps({"task_id": t.task_id, **result.keys[t.task_id].to_dict()}) + "\n"
        for t in result.tasks
    ).encode()


def write_manifest(
    out_dir: Path, result: BuildResult, catalog: Catalog, config: BuildConfig
) -> Path:
    """Write the task, key and lock files into `out_dir`; return the lock path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    blobs = {TASKS_FILE: render_tasks(result), KEYS_FILE: render_keys(result)}
    for name, blob in blobs.items():
        (out_dir / name).write_bytes(blob)
    lock = {
        "format": LOCK_FORMAT,
        "catalog_commit_sha": catalog.commit_sha,
        "seed": config.seed,
        "id_namespace": config.id_namespace,
        "config": config.to_dict(),
        "splits": {name: r.to_dict() for name, r in result.report.items()},
        "warnings": list(result.warnings),
        "files": {
            name: {"sha256": _sha256(blob), "rows": blob.count(b"\n")}
            for name, blob in blobs.items()
        },
    }
    lock_path = out_dir / LOCK_FILE
    lock_path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return lock_path


def _jsonl(blob: bytes, what: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in blob.decode("utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ManifestError(f"{what}: every line must be a JSON object")
        rows.append(cast("dict[str, object]", row))
    return rows


def check_manifest(out_dir: Path) -> tuple[tuple[TaskSpec, ...], dict[str, AnswerKey]]:
    """Verify the lock (hashes, row counts, schema, task/key agreement) and return the rows."""
    lock_path = out_dir / LOCK_FILE
    if not lock_path.is_file():
        raise ManifestError(f"missing {LOCK_FILE} in {out_dir}")
    lock = json.loads(lock_path.read_text("utf-8"))
    if not isinstance(lock, dict) or lock.get("format") != LOCK_FORMAT:
        raise ManifestError("unsupported lock format")
    files = lock.get("files")
    if not isinstance(files, dict) or set(files) != {TASKS_FILE, KEYS_FILE}:
        raise ManifestError("lock must list exactly the tasks and answer key files")
    blobs: dict[str, bytes] = {}
    for name, entry in files.items():
        path = out_dir / name
        if not path.is_file():
            raise ManifestError(f"missing {name}")
        blob = path.read_bytes()
        if _sha256(blob) != entry.get("sha256"):
            raise ManifestError(f"{name}: sha256 differs from the lock")
        if blob.count(b"\n") != entry.get("rows"):
            raise ManifestError(f"{name}: row count differs from the lock")
        blobs[name] = blob
    tasks = tuple(TaskSpec.from_dict(r) for r in _jsonl(blobs[TASKS_FILE], TASKS_FILE))
    keys: dict[str, AnswerKey] = {}
    for row in _jsonl(blobs[KEYS_FILE], KEYS_FILE):
        task_id = row.pop("task_id")
        keys[cast("str", task_id)] = AnswerKey.from_dict(row)
    if {t.task_id for t in tasks} != set(keys) or len(tasks) != len(keys):
        raise ManifestError("tasks and answer keys do not cover the same task IDs")
    return tasks, keys
