from __future__ import annotations

import hashlib
import urllib.error
from collections.abc import Iterator
from pathlib import Path

import pytest

from well_bench.data.catalog import Catalog, Instance
from well_bench.data.download import (
    DATASET_SOURCE_REPO,
    DownloadError,
    HashMismatchError,
    ensure_instance,
    fetch_to,
    http_stream,
    local_path,
    raw_url,
)

PAYLOAD = b"not really parquet" * 1000
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
INSTANCE = Instance(
    "wtest0000001", "real", 1, "WELL-1", "dataset/1/WELL-1_x.parquet", len(PAYLOAD), DIGEST
)
CATALOG = Catalog("a" * 40, (INSTANCE,))


class FakeOpener:
    def __init__(self, *outcomes: bytes | Exception) -> None:
        self.outcomes = list(outcomes)
        self.urls: list[str] = []

    def __call__(self, url: str) -> Iterator[bytes]:
        self.urls.append(url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        yield outcome[: len(outcome) // 2]
        yield outcome[len(outcome) // 2 :]


def no_sleep(_seconds: float) -> None:
    return None


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "err", None, None)  # type: ignore[arg-type]


def test_downloads_and_verifies(tmp_path: Path) -> None:
    opener = FakeOpener(PAYLOAD)
    path = ensure_instance(CATALOG, INSTANCE, tmp_path, opener=opener, sleep=no_sleep)
    assert path == local_path(INSTANCE, tmp_path)
    assert path.read_bytes() == PAYLOAD
    assert opener.urls == [
        f"https://raw.githubusercontent.com/{DATASET_SOURCE_REPO}/{'a' * 40}/{INSTANCE.raw_path}"
    ]
    assert raw_url(CATALOG, INSTANCE) == opener.urls[0]
    assert list(tmp_path.glob("*.part*")) == []


def test_local_name_is_only_the_opaque_id(tmp_path: Path) -> None:
    assert local_path(INSTANCE, tmp_path) == tmp_path / "wtest0000001.parquet"


def test_cached_file_is_reused(tmp_path: Path) -> None:
    ensure_instance(CATALOG, INSTANCE, tmp_path, opener=FakeOpener(PAYLOAD), sleep=no_sleep)
    again = FakeOpener()
    ensure_instance(CATALOG, INSTANCE, tmp_path, opener=again, sleep=no_sleep)
    assert again.urls == []


def test_corrupt_cache_is_refetched(tmp_path: Path) -> None:
    dest = local_path(INSTANCE, tmp_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"x" * len(PAYLOAD))
    ensure_instance(CATALOG, INSTANCE, tmp_path, opener=FakeOpener(PAYLOAD), sleep=no_sleep)
    assert dest.read_bytes() == PAYLOAD


def test_hash_mismatch_is_refused_and_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(HashMismatchError):
        ensure_instance(CATALOG, INSTANCE, tmp_path, opener=FakeOpener(b"tampered"), sleep=no_sleep)
    assert list(tmp_path.iterdir()) == []


def test_retries_transient_errors_with_backoff(tmp_path: Path) -> None:
    sleeps: list[float] = []
    opener = FakeOpener(http_error(503), urllib.error.URLError("down"), TimeoutError(), PAYLOAD)
    fetch_to(
        "u", tmp_path / "f", expected_sha256=DIGEST, opener=opener, sleep=sleeps.append, backoff=0.5
    )
    assert sleeps == [0.5, 1.0, 2.0]
    assert (tmp_path / "f").read_bytes() == PAYLOAD


def test_gives_up_after_retries(tmp_path: Path) -> None:
    opener = FakeOpener(*[http_error(500)] * 3)
    with pytest.raises(DownloadError):
        fetch_to(
            "u", tmp_path / "f", expected_sha256=DIGEST, opener=opener, sleep=no_sleep, retries=2
        )
    assert not (tmp_path / "f").exists()


def test_permanent_errors_are_not_retried(tmp_path: Path) -> None:
    opener = FakeOpener(http_error(404), PAYLOAD)
    with pytest.raises(urllib.error.HTTPError):
        fetch_to("u", tmp_path / "f", expected_sha256=DIGEST, opener=opener, sleep=no_sleep)
    assert len(opener.urls) == 1


def test_hash_only_mode_stores_nothing(tmp_path: Path) -> None:
    assert fetch_to("u", None, expected_sha256=None, opener=FakeOpener(PAYLOAD)) == DIGEST
    assert list(tmp_path.iterdir()) == []


def test_tests_cannot_reach_the_network() -> None:
    with pytest.raises(RuntimeError, match="network access is blocked"):
        list(http_stream("https://raw.githubusercontent.com/o/r/x/y", timeout=1))
