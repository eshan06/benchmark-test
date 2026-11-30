from __future__ import annotations

from tests.tasks_helpers import many_wells_catalog
from well_bench.tasks.splits import SplitConfig, plan_splits


def test_no_well_appears_in_two_real_splits() -> None:
    catalog = many_wells_catalog()
    for seed in range(5):
        plan = plan_splits(catalog, seed, SplitConfig(dev_tasks=4, test_tasks=8))
        dev, test, pool = plan.wells("dev"), plan.wells("test"), plan.wells("pool")
        assert dev and test and pool
        assert not dev & test
        assert not dev & pool
        assert not test & pool


def test_tiers_stay_separate_and_wellless() -> None:
    catalog = many_wells_catalog()
    plan = plan_splits(catalog, 0, SplitConfig(dev_tasks=4, test_tasks=8))
    assert plan.simulated and plan.drawn
    assert {i.tier for i in plan.simulated} == {"simulated"}
    assert {i.tier for i in plan.drawn} == {"drawn"}
    real = [i.catalog_id for s in (plan.dev, plan.test, plan.pool) for i in s]
    assert len(real) == len(set(real))
    assert {i.tier for s in (plan.dev, plan.test, plan.pool) for i in s} == {"real"}


def test_splits_are_deterministic_and_seed_dependent() -> None:
    catalog = many_wells_catalog()
    cfg = SplitConfig(dev_tasks=4, test_tasks=8)
    assert plan_splits(catalog, 3, cfg) == plan_splits(catalog, 3, cfg)
    assert plan_splits(catalog, 3, cfg) != plan_splits(catalog, 4, cfg)


def test_candidates_alternate_classes() -> None:
    plan = plan_splits(many_wells_catalog(), 0, SplitConfig(dev_tasks=6, test_tasks=6))
    head = [i.class_folder for i in plan.dev[:5]]
    assert len(set(head)) >= 3
