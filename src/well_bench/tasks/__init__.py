"""Task schema and deterministic task builder (M2).

Pipeline: catalog -> well-grouped splits -> seeded window crop with relative time ->
answer keys -> `tasks.jsonl` + `answer_keys.jsonl` + a lock file with their sha256.
"""

from __future__ import annotations
