"""Command line: build the task manifest or check its lock.

python -m well_bench.tasks build --out tasks/ --seed 0
python -m well_bench.tasks check tasks/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from well_bench.data.catalog import Instance, load_catalog
from well_bench.data.download import DEFAULT_RAW_DIR, ensure_instance
from well_bench.data.load import load_instance
from well_bench.tasks.builder import BuildConfig, build_tasks
from well_bench.tasks.manifest import ManifestError, check_manifest, write_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m well_bench.tasks")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build tasks.jsonl, answer_keys.jsonl and the lock")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    build.add_argument("--window-s", type=int, default=BuildConfig().window_s)
    build.add_argument(
        "--pool-windows",
        type=int,
        default=BuildConfig().pool_windows_per_instance,
        help="windows per training-pool instance (0 skips downloading the pool)",
    )
    check = sub.add_parser("check", help="verify a manifest directory against its lock")
    check.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    if args.command == "check":
        try:
            tasks, _ = check_manifest(args.directory)
        except ManifestError as error:
            print(f"lock check failed: {error}", file=sys.stderr)
            return 1
        print(f"ok: {len(tasks)} tasks match {args.directory / 'tasks.lock.json'}")
        return 0

    catalog = load_catalog()
    config = BuildConfig(
        seed=args.seed, window_s=args.window_s, pool_windows_per_instance=args.pool_windows
    )

    def load(instance: Instance) -> pd.DataFrame:
        return load_instance(ensure_instance(catalog, instance, args.raw_dir))

    result = build_tasks(catalog, load, config)
    lock = write_manifest(args.out, result, catalog, config)
    print(f"wrote {len(result.tasks)} tasks ({result.skipped_instances} instances skipped): {lock}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
