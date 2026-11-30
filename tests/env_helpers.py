"""Builders for environment tests: fixture-backed tasks, a stub grader, forbidden literals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tests.tasks_helpers import SMALL, fixture_catalog
from well_bench.data.catalog import Instance
from well_bench.data.download import local_path
from well_bench.data.load import load_instance
from well_bench.env import EnvConfig, WellEnv
from well_bench.tasks.builder import CatalogTaskSource, build_tasks
from well_bench.tasks.ids import instance_ref
from well_bench.tasks.models import Answer, AnswerKey, FieldScores, TaskSpec


class StubGrader:
    """Satisfies the `Grader` interface: full marks for a field only when it matches exactly."""

    def grade(self, answer: Answer, key: AnswerKey) -> FieldScores:
        onset = 1.0 if answer.onset_s == key.onset_s else 0.0
        return FieldScores(float(answer.event_type == key.event_type), onset)


@dataclass(frozen=True, slots=True)
class Case:
    spec: TaskSpec
    key: AnswerKey
    instance: Instance
    path: Path
    source: CatalogTaskSource

    def env(self, config: EnvConfig | None = None) -> WellEnv:
        return WellEnv(self.spec, self.source, self.key, StubGrader(), config)

    def forbidden_literals(self) -> list[str]:
        """Every string that identifies this task's source and must never reach a model."""
        raw = self.instance.raw_path
        stem = Path(raw).stem
        frame = load_instance(self.path)
        first = frame.index[0]
        return [
            self.instance.catalog_id,
            self.instance.sha256,
            raw,
            Path(raw).name,
            self.spec.task_id,
            self.spec.instance_ref,
            str(first),
            first.strftime("%Y-%m-%d"),
            first.strftime("%Y%m%d%H%M%S"),
            first.isoformat(),
            "dataset",
            "parquet",
            *([stem] if len(stem) >= 6 else []),
            *([self.instance.well_id] if self.instance.well_id else []),
        ]


def make_cases(root: Path) -> list[Case]:
    catalog, load = fixture_catalog(root)
    result = build_tasks(catalog, load, SMALL)
    source = CatalogTaskSource(catalog, load, SMALL.id_namespace)
    by_ref = {instance_ref(SMALL.id_namespace, i.catalog_id): i for i in catalog}
    return [
        Case(
            spec=spec,
            key=result.keys[spec.task_id],
            instance=by_ref[spec.instance_ref],
            path=local_path(by_ref[spec.instance_ref], root),
            source=source,
        )
        for spec in result.tasks
    ]
