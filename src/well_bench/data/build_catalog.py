"""Generate the committed catalog from the GitHub tree API at a pinned 3W commit.

Usage: python -m well_bench.data.build_catalog [--commit SHA] [--workers N] [--cache DIR]

Every file is downloaded once (about 1.9 GB) to compute its sha256, and the result is
written to `catalog.json`.
Re-running with the same commit produces a byte-identical file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from well_bench.data.catalog import (
    CATALOG_FORMAT,
    Catalog,
    Instance,
    parse_catalog,
    tier_of_filename,
    well_id_of_filename,
)
from well_bench.data.download import RAW_URL, fetch_to, sha256_file

REPO = "petrobras/3W"
DEFAULT_COMMIT = "bfa7a6480c16fc14c81e64a5139080a1c6b80980"
TREE_URL = "https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1"
DATASET_PREFIX = "dataset/"
DEFAULT_OUT = Path(__file__).with_name("catalog.json")


def catalog_id_for(raw_path: str) -> str:
    """Opaque, deterministic ID: a salted hash of the raw path reveals nothing about it."""
    return "w" + hashlib.sha256(f"well-bench:{raw_path}".encode()).hexdigest()[:11]


def list_parquet_entries(repo: str, commit: str) -> list[dict[str, Any]]:
    request = urllib.request.Request(
        TREE_URL.format(repo=repo, sha=commit), headers={"User-Agent": "well-bench-catalog"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        tree = json.load(response)
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree listing was truncated")
    entries = [
        e
        for e in tree["tree"]
        if e["type"] == "blob"
        and e["path"].startswith(DATASET_PREFIX)
        and e["path"].endswith(".parquet")
    ]
    return sorted(entries, key=lambda e: str(e["path"]))


def hash_entry(repo: str, commit: str, entry: dict[str, Any], cache: Path | None) -> Instance:
    raw_path = str(entry["path"])
    folder, filename = raw_path[len(DATASET_PREFIX) :].split("/")
    url = RAW_URL.format(repo=repo, sha=commit, path=raw_path)
    target = (cache / f"{catalog_id_for(raw_path)}.parquet") if cache else None
    if target is not None and target.is_file() and target.stat().st_size == entry["size"]:
        digest = sha256_file(target)
    else:
        digest = fetch_to(url, target, expected_sha256=None)
    return Instance(
        catalog_id=catalog_id_for(raw_path),
        tier=tier_of_filename(filename),
        class_folder=int(folder),
        well_id=well_id_of_filename(filename),
        raw_path=raw_path,
        size=int(entry["size"]),
        sha256=digest,
    )


def build(repo: str, commit: str, workers: int, cache: Path | None) -> Catalog:
    entries = list_parquet_entries(repo, commit)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        instances = list(pool.map(lambda e: hash_entry(repo, commit, e, cache), entries))
    return Catalog(repo=repo, commit_sha=commit, instances=tuple(instances))


def dumps(catalog: Catalog) -> str:
    rows = [
        {
            "catalog_id": i.catalog_id,
            "tier": i.tier,
            "class_folder": i.class_folder,
            "well_id": i.well_id,
            "raw_path": i.raw_path,
            "size": i.size,
            "sha256": i.sha256,
        }
        for i in catalog.instances
    ]
    doc = {
        "format": CATALOG_FORMAT,
        "repo": catalog.repo,
        "commit_sha": catalog.commit_sha,
        "instances": rows,
    }
    parse_catalog(doc)
    lines = ",\n".join("    " + json.dumps(r, separators=(", ", ": ")) for r in rows)
    head = json.dumps({k: v for k, v in doc.items() if k != "instances"})[:-1]
    return f'{head}, "instances": [\n{lines}\n]}}\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--commit", default=DEFAULT_COMMIT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=Path, default=None, help="keep downloaded files here")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    catalog = build(args.repo, args.commit, args.workers, args.cache)
    args.out.write_text(dumps(catalog), encoding="utf-8")
    print(f"wrote {len(catalog)} instances to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
