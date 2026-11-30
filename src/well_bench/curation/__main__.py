"""Command line for task set v0.

python -m well_bench.curation curate      # download real files, write curation/real_manifest.json
python -m well_bench.curation plots       # label plots per class into plots/ (git-ignored)
python -m well_bench.curation build-dev   # write tasks/v0/dev from the manifest
python -m well_bench.curation build-heldout   # private-seed test set, git-ignored heldout/
python -m well_bench.curation validate    # rebuild dev from pinned data; lock, oracle, baseline
python -m well_bench.curation baseline    # change-point baseline over every curated event
python -m well_bench.curation wording     # print (or --write) the task wording
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd

from well_bench.curation import manifest as cm
from well_bench.curation import sets, wording
from well_bench.curation.params import CurationRules, v0_config
from well_bench.data.catalog import Catalog, Instance, load_catalog
from well_bench.data.download import DEFAULT_RAW_DIR, ensure_instance
from well_bench.data.load import load_instance
from well_bench.tasks.manifest import ManifestError

PLOTS_DIR = Path("plots")
WORDING_DOC = Path("docs/task-wording.md")


def make_loader(catalog: Catalog, raw_dir: Path) -> Callable[[Instance], pd.DataFrame]:
    """Download (hash-verified) and load instances on demand."""

    @lru_cache(maxsize=16)
    def load(catalog_id: str) -> pd.DataFrame:
        return load_instance(ensure_instance(catalog, catalog.get(catalog_id), raw_dir))

    return lambda instance: load(instance.catalog_id)


def _prefetch(catalog: Catalog, raw_dir: Path, workers: int = 8) -> None:
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i: ensure_instance(catalog, i, raw_dir), catalog.by_tier("real")))


def cmd_curate(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    _prefetch(catalog, args.raw_dir)
    load = make_loader(catalog, args.raw_dir)
    manifest = cm.curate(catalog, cm.measure_with(load), CurationRules())
    cm.write(args.out, manifest)
    kept = manifest.entries
    print(f"kept {len(kept)} of {len(catalog.by_tier('real'))} real instances: {args.out}")
    print(f"excluded: {manifest.excluded}")
    per_class: dict[int, set[str]] = {}
    for entry in kept:
        per_class.setdefault(entry.class_folder, set()).add(entry.well_id)
    for c in sorted(per_class):
        n = sum(e.class_folder == c for e in kept)
        print(f"  class {c}: {n} instances, {len(per_class[c])} wells")
    return 0


def cmd_plots(args: argparse.Namespace) -> int:
    from well_bench.curation.plots import plot_class

    catalog = load_catalog()
    load = make_loader(catalog, args.raw_dir)
    for instance_class in range(10):
        path = plot_class(catalog, instance_class, load, args.out)
        print(path if path else f"class {instance_class}: no real instances")
    return 0


def _load_manifest(path: Path, catalog: Catalog) -> cm.RealManifest:
    manifest = cm.read(path)
    cm.check_against_catalog(manifest, catalog)
    return manifest


def cmd_build_dev(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    manifest = _load_manifest(args.manifest, catalog)
    load = make_loader(catalog, args.raw_dir)
    result, restricted, config = sets.build_dev(catalog, manifest, load)
    sets.write_set(args.out, result, restricted, config, args.manifest)
    print(f"wrote {len(result.tasks)} dev tasks to {args.out}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def cmd_build_heldout(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    manifest = _load_manifest(args.manifest, catalog)
    load = make_loader(catalog, args.raw_dir)
    dev, _, _ = sets.build_dev(catalog, manifest, load)
    avoid = sets.dev_wells(dev, catalog)
    seed = args.seed if args.seed is not None else sets.new_private_seed()
    result, usable, config = sets.build_heldout(
        catalog, manifest, load, seed=seed, avoid_wells=avoid
    )
    sets.write_set(args.out, result, usable, config, args.manifest)
    (args.out / sets.SEED_FILE).write_text(f"{seed}\n", encoding="utf-8")
    print(f"wrote {len(result.tasks)} held-out tasks to {args.out} (keep it out of git)")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    manifest = _load_manifest(args.manifest, catalog)
    load = make_loader(catalog, args.raw_dir)
    try:
        report = sets.validate_dev(catalog, manifest, load, args.dev, args.manifest)
    except (sets.ValidationError, ManifestError, cm.CurationError) as error:
        print(f"validation failed: {error}", file=sys.stderr)
        return 1
    print("\n".join(report.lines()))
    print("validation passed")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    manifest = _load_manifest(args.manifest, catalog)
    load = make_loader(catalog, args.raw_dir)
    result = sets.pool_baseline(catalog, manifest, load, v0_config())
    print(f"{result.windows} event windows, median baseline error {result.median_error_s:.0f} s")
    print("tolerance_s  baseline  center-guess  random-guess")
    for t, hits in result.hits.items():
        n = result.windows
        print(
            f"{t:>10.0f}  {hits / n:8.0%}  {result.center_hits[t] / n:12.0%}  "
            f"{result.random_hits[t] / n:12.0%}"
        )
    return 0


def cmd_wording(args: argparse.Namespace) -> int:
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(wording.render_doc(), encoding="utf-8")
        print(f"wrote {args.write}")
    else:
        print(wording.render_prompt(), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m well_bench.curation")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    manifest_default = sets.MANIFEST_PATH

    curate = sub.add_parser("curate", help="curate the real instances into a manifest")
    curate.add_argument("--out", type=Path, default=manifest_default)
    curate.set_defaults(run=cmd_curate)

    plots = sub.add_parser("plots", help="write label plots per class (git-ignored folder)")
    plots.add_argument("--out", type=Path, default=PLOTS_DIR)
    plots.set_defaults(run=cmd_plots)

    dev = sub.add_parser("build-dev", help="build the public dev set")
    dev.add_argument("--manifest", type=Path, default=manifest_default)
    dev.add_argument("--out", type=Path, default=sets.DEV_DIR)
    dev.set_defaults(run=cmd_build_dev)

    held = sub.add_parser("build-heldout", help="build the private held-out test set")
    held.add_argument("--manifest", type=Path, default=manifest_default)
    held.add_argument("--out", type=Path, default=sets.HELDOUT_DIR)
    held.add_argument("--seed", type=int, default=None, help="private seed (default: random)")
    held.set_defaults(run=cmd_build_heldout)

    pool = sub.add_parser("baseline", help="change-point baseline over every curated event")
    pool.add_argument("--manifest", type=Path, default=manifest_default)
    pool.set_defaults(run=cmd_baseline)

    val = sub.add_parser("validate", help="rebuild dev from pinned data and check everything")
    val.add_argument("--manifest", type=Path, default=manifest_default)
    val.add_argument("--dev", type=Path, default=sets.DEV_DIR)
    val.set_defaults(run=cmd_validate)

    word = sub.add_parser("wording", help="print the task wording")
    word.add_argument("--write", type=Path, nargs="?", const=WORDING_DOC, default=None)
    word.set_defaults(run=cmd_wording)

    args = parser.parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
