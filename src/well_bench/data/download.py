"""Pinned downloader for 3W raw files.

This is the only module (besides the catalog generator, which reuses it) that touches
the network.
Files are fetched from raw.githubusercontent.com at the catalog's pinned commit, hashed
while streaming, and only moved into place when the sha256 matches the catalog.
A file whose hash does not match is never used.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

from well_bench.data.catalog import Catalog, Instance

# The dataset's official source location; attribution lives in README and NOTICE.
DATASET_SOURCE_REPO = "petrobras/3W"
RAW_URL = "https://raw.githubusercontent.com/" + DATASET_SOURCE_REPO + "/{sha}/{path}"
DEFAULT_RAW_DIR = Path("data/raw")
_CHUNK = 1 << 20
_RETRYABLE_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})

Opener = Callable[[str], Iterator[bytes]]


class HashMismatchError(RuntimeError):
    """A file's sha256 differs from the catalog; it was discarded."""


class DownloadError(RuntimeError):
    """A file could not be fetched after all retries."""


def raw_url(catalog: Catalog, instance: Instance) -> str:
    return RAW_URL.format(sha=catalog.commit_sha, path=instance.raw_path)


def local_path(instance: Instance, raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Where an instance lives locally, keyed by opaque catalog ID (no label leakage)."""
    return raw_dir / f"{instance.catalog_id}.parquet"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def http_stream(url: str, timeout: float = 60.0) -> Iterator[bytes]:
    """Stream the body of `url` in chunks."""
    request = urllib.request.Request(url, headers={"User-Agent": "well-bench-downloader"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        while chunk := response.read(_CHUNK):
            yield chunk


def _retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in _RETRYABLE_HTTP
    return isinstance(error, urllib.error.URLError | TimeoutError | ConnectionError)


def fetch_to(
    url: str,
    dest: Path | None,
    *,
    expected_sha256: str | None,
    retries: int = 4,
    backoff: float = 1.0,
    opener: Opener = http_stream,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Download `url` to `dest` and return its sha256, retrying transient failures.

    With `expected_sha256` set, a mismatch raises `HashMismatchError` and nothing is kept.
    The bytes land in a temporary file first, so `dest` only ever holds verified content.
    Passing `dest=None` hashes the stream without storing it (catalog generation only).
    """
    tmp: Path | None = None
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.part-{os.getpid()}-{threading.get_ident()}")
    last: Exception | None = None
    for attempt in range(retries + 1):
        digest = hashlib.sha256()
        try:
            if tmp is None:
                for chunk in opener(url):
                    digest.update(chunk)
            else:
                with tmp.open("wb") as handle:
                    for chunk in opener(url):
                        digest.update(chunk)
                        handle.write(chunk)
        except Exception as error:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            if not _retryable(error):
                raise
            last = error
        else:
            actual = digest.hexdigest()
            if expected_sha256 is not None and actual != expected_sha256:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                raise HashMismatchError(
                    f"sha256 mismatch for {url}: expected {expected_sha256}, got {actual}"
                )
            if tmp is not None and dest is not None:
                tmp.replace(dest)
            return actual
        if attempt < retries:
            sleep(backoff * 2**attempt)
    raise DownloadError(f"giving up on {url} after {retries + 1} attempts: {last!r}")


def ensure_instance(
    catalog: Catalog,
    instance: Instance,
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    opener: Opener = http_stream,
    sleep: Callable[[float], None] = time.sleep,
    retries: int = 4,
    backoff: float = 1.0,
) -> Path:
    """Return a local, hash-verified path for `instance`, downloading it if needed.

    A cached file with the wrong size or hash is deleted and fetched again.
    """
    dest = local_path(instance, raw_dir)
    if dest.is_file():
        if dest.stat().st_size == instance.size and sha256_file(dest) == instance.sha256:
            return dest
        dest.unlink()
    fetch_to(
        raw_url(catalog, instance),
        dest,
        expected_sha256=instance.sha256,
        opener=opener,
        sleep=sleep,
        retries=retries,
        backoff=backoff,
    )
    return dest
