"""Well-grouped, seeded splits.

Real instances are split by well, so no well contributes to two of dev, test and pool.
Simulated and hand-drawn instances have no well and form their own tiers.
Each split is an ordered candidate list; the builder walks it until it has enough tasks
(some windows are unusable), so candidates are ordered round-robin by class to keep
every class represented early.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from well_bench.data.catalog import Catalog, Instance, Tier
from well_bench.tasks.ids import derive_seed

CANDIDATE_SLACK = 2


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """How many tasks each split wants."""

    dev_tasks: int = 15
    test_tasks: int = 35
    simulated_tasks: int = 35
    drawn_tasks: int = 10


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """Candidate instances per split; `dev`, `test` and `pool` hold disjoint wells."""

    dev: tuple[Instance, ...]
    test: tuple[Instance, ...]
    pool: tuple[Instance, ...]
    simulated: tuple[Instance, ...]
    drawn: tuple[Instance, ...]

    def wells(self, split: str) -> frozenset[str]:
        return frozenset(i.well_id for i in getattr(self, split) if i.well_id is not None)


def _rng(seed: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng(derive_seed("split", seed, *parts))


def round_robin_by_class(
    instances: list[Instance], rng: np.random.Generator
) -> tuple[Instance, ...]:
    """Order instances so classes alternate; within a class the order is seeded."""
    by_class: dict[int, list[Instance]] = defaultdict(list)
    for instance in sorted(instances, key=lambda i: i.catalog_id):
        by_class[instance.class_folder].append(instance)
    queues = [by_class[c] for c in sorted(by_class)]
    for queue in queues:
        queue[:] = [queue[int(n)] for n in rng.permutation(len(queue))]
    ordered: list[Instance] = []
    for rank in range(max((len(q) for q in queues), default=0)):
        ordered.extend(q[rank] for q in queues if rank < len(q))
    return tuple(ordered)


def _pick_wells(wells: dict[str, list[Instance]], need: int, rng: np.random.Generator) -> list[str]:
    """Greedily pick wells (most new classes first, seeded ties) until `need` instances."""
    order = [sorted(wells)[int(n)] for n in rng.permutation(len(wells))]
    chosen: list[str] = []
    covered: set[int] = set()
    count = 0
    remaining = list(order)
    while remaining and count < need:
        best = max(
            remaining,
            key=lambda w: (len({i.class_folder for i in wells[w]} - covered), -order.index(w)),
        )
        remaining.remove(best)
        chosen.append(best)
        covered |= {i.class_folder for i in wells[best]}
        count += len(wells[best])
    return chosen


def plan_splits(catalog: Catalog, seed: int, config: SplitConfig = SplitConfig()) -> SplitPlan:
    """Assign every catalog instance to at most one split, deterministically for `seed`."""
    wells: dict[str, list[Instance]] = defaultdict(list)
    for instance in catalog.by_tier("real"):
        assert instance.well_id is not None
        wells[instance.well_id].append(instance)

    dev_wells = _pick_wells(wells, config.dev_tasks * CANDIDATE_SLACK, _rng(seed, "dev"))
    rest = {w: v for w, v in wells.items() if w not in dev_wells}
    test_wells = _pick_wells(rest, config.test_tasks * CANDIDATE_SLACK, _rng(seed, "test"))
    pool_wells = [w for w in rest if w not in test_wells]

    def gather(chosen: list[str]) -> list[Instance]:
        return [i for w in chosen for i in wells[w]]

    def tier(name: Tier, label: str) -> tuple[Instance, ...]:
        return round_robin_by_class(list(catalog.by_tier(name)), _rng(seed, label))

    return SplitPlan(
        dev=round_robin_by_class(gather(dev_wells), _rng(seed, "dev-order")),
        test=round_robin_by_class(gather(test_wells), _rng(seed, "test-order")),
        pool=tuple(sorted(gather(pool_wells), key=lambda i: i.catalog_id)),
        simulated=tier("simulated", "simulated"),
        drawn=tier("drawn", "drawn"),
    )
