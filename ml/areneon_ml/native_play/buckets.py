"""Candidate buckets and the replay plan (ADR-032 §2).

Rows are grouped by role and by candidate count into fixed buckets. Each (role, bucket) is one
fixed shape of ``rows`` queries by ``max_candidates`` candidates: a replay of that shape is the
unit of work, unused rows are padding and candidates past a row's own count are masked padding.
Bucket widths and row counts are part of the inference identity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

# ADR-032 erratum A1 (E4, #1602): 1024 covers a doubles request above 384 candidates (450 seen;
# at most 26 choices per slot, 676 joint). The widest bucket has 128 rows: a quarter of the others'.
DEFAULT_CANDIDATE_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 384, 1024)
DEFAULT_ROWS = 512
WIDE_ROWS = 128
WIDE_FROM = 1024  # widths from here have WIDE_ROWS rows unless the row count is given
PRECISION = "float32"


class BucketError(ValueError):
    """A bucket set that is not valid, or a query that fits none."""


@dataclass(frozen=True)
class Bucket:
    max_candidates: int
    rows: int

    def as_dict(self) -> dict[str, int]:
        return {"max_candidates": self.max_candidates, "rows": self.rows}


def make_buckets(
    widths: Sequence[int] = DEFAULT_CANDIDATE_BUCKETS, rows: int | None = None
) -> tuple[Bucket, ...]:
    """The bucket set: ascending distinct widths, each with ``rows`` rows.

    Without ``rows`` the defaults apply: 512 rows, and 128 for a width of 1024 or more.
    """
    if not widths or (rows is not None and rows < 1):
        raise BucketError("a bucket set needs at least one width and one row")
    if any(w < 1 for w in widths) or list(widths) != sorted(set(widths)):
        raise BucketError("bucket widths must be positive, ascending and distinct")
    return tuple(
        Bucket(w, rows if rows is not None else WIDE_ROWS if w >= WIDE_FROM else DEFAULT_ROWS)
        for w in widths
    )


def bucket_index(count: int, buckets: Sequence[Bucket]) -> int:
    """The smallest bucket that holds ``count`` candidates."""
    for index, bucket in enumerate(buckets):
        if count <= bucket.max_candidates:
            return index
    raise BucketError(f"{count} candidates fit no bucket (largest {buckets[-1].max_candidates})")


@dataclass(frozen=True)
class Replay:
    """One fixed-shape replay: the queries (by input position) of one (role, bucket)."""

    role: str
    bucket: int
    members: tuple[int, ...]


def plan_replays(items: Sequence[tuple[str, int]], buckets: Sequence[Bucket]) -> list[Replay]:
    """Group ``(role, candidate count)`` items into replays, in a fixed order.

    Replays are ordered by role then bucket; inside one, queries keep their input order and a
    group longer than the bucket's rows is cut into consecutive replays. A pure function of the
    items, so the plan never depends on timing.
    """
    groups: dict[tuple[str, int], list[int]] = {}
    for position, (role, count) in enumerate(items):
        groups.setdefault((role, bucket_index(count, buckets)), []).append(position)
    plan: list[Replay] = []
    for (role, index), members in sorted(groups.items()):
        rows = buckets[index].rows
        for start in range(0, len(members), rows):
            plan.append(Replay(role, index, tuple(members[start : start + rows])))
    return plan


def graph_config(
    buckets: Sequence[Bucket],
    token_rows: int,
    models: Mapping[str, Mapping[str, Any]],
    temperature_ppm: int,
) -> dict[str, Any]:
    """The graph configuration the fingerprint hashes (everything that fixes a captured shape)."""
    return {
        "buckets": [b.as_dict() for b in buckets],
        "token_rows": token_rows,
        "models": {role: dict(models[role]) for role in sorted(models)},
        "temperature_ppm": temperature_ppm,
        "precision": PRECISION,
        "tf32": False,
    }


def graph_config_hash(config: Mapping[str, Any]) -> str:
    return sha256_hex(jcs(dict(config)))
