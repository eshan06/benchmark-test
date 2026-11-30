"""Opaque identifiers and seed derivation.

IDs are HMAC-SHA256 digests keyed by a namespace string, so they carry no class, well, tier
or file information, and the same inputs always give the same ID.
Seeds come from SHA-256 too, never from Python's salted `hash`.
"""

from __future__ import annotations

import hashlib
import hmac

ID_HEX_CHARS = 16


def keyed_id(namespace: str, kind: str, *parts: object) -> str:
    """Return a stable opaque ID for `parts`, scoped by `namespace` and `kind`."""
    message = "\x1f".join([kind, *map(str, parts)]).encode()
    digest = hmac.new(namespace.encode(), message, hashlib.sha256).hexdigest()
    return digest[:ID_HEX_CHARS]


def instance_ref(namespace: str, catalog_id: str) -> str:
    return keyed_id(namespace, "instance", catalog_id)


def task_id(namespace: str, catalog_id: str, start_s: int, end_s: int, question: str) -> str:
    return keyed_id(namespace, "task", catalog_id, start_s, end_s, question)


def derive_seed(*parts: object) -> int:
    """Derive a 64-bit seed from arbitrary parts, stable across processes and platforms."""
    message = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "big")
