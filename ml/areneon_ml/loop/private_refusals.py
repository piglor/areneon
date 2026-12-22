"""Closed-sheet refusals by the class of the opponent's team (counts only).

A closed-sheet game of a run whose team pool has a private component carries ``sheet_by_opponent``
in its ``generation.json`` row: the opponent sheet block counts of the reading seats, split into
``private`` (the seat faced one of the owner's private teams) and ``synthetic``. This module reads
that object and sums a generation's rows into one statistic: the games per class, the games with
at least one refusal, the blocks and refusals, and the refusals by code.

A run statistic only, never a model input. Nothing here names a team, a hash, an index, a species
or a set: the inputs are integers and the model's fixed refusal codes, and every error states a
rule, not a value (invariant 3). A generation with no private game reports zero, which is a
checked zero: the rows say the seat faced only synthetic teams.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from areneon_ml.loop.sheet_counts import SheetCounts, SheetCountsError, read_sheet_counts

CLASSES = ("private", "synthetic")


class PrivateRefusalsError(ValueError):
    """A ``sheet_by_opponent`` object breaks its rules (the message names a rule, never a value)."""


@dataclass(frozen=True)
class ClassStat:
    """One class of opponent team over a generation's closed-sheet games."""

    games: int
    refused_games: int
    blocks: int
    refused_blocks: int
    refusals: tuple[tuple[str, int], ...]  # sorted by code, unique

    def as_dict(self) -> dict[str, Any]:
        return {
            "games": self.games,
            "refused_games": self.refused_games,
            "blocks": self.blocks,
            "refused_blocks": self.refused_blocks,
            "refusals": [{"code": code, "count": count} for code, count in self.refusals],
        }


@dataclass(frozen=True)
class ByOpponentClass:
    private: ClassStat
    synthetic: ClassStat

    def as_dict(self) -> dict[str, Any]:
        return {"private": self.private.as_dict(), "synthetic": self.synthetic.as_dict()}


def read_by_opponent(raw: object, what: str) -> dict[str, SheetCounts]:
    """A closed ``{private?, synthetic?}`` object of sheet counts, at least one class."""
    if not isinstance(raw, Mapping):
        raise PrivateRefusalsError(f"{what}: sheet_by_opponent is not an object")
    if not set(raw) <= set(CLASSES):
        raise PrivateRefusalsError(f"{what}: sheet_by_opponent holds only private and synthetic")
    if not raw:
        raise PrivateRefusalsError(f"{what}: sheet_by_opponent holds at least one class")
    found: dict[str, SheetCounts] = {}
    for key in CLASSES:
        if key in raw:
            try:
                found[key] = read_sheet_counts(raw[key], f"{what} sheet_by_opponent {key}")
            except SheetCountsError as exc:
                raise PrivateRefusalsError(str(exc)) from exc
    return found


def _stat(rows: Iterable[SheetCounts]) -> ClassStat:
    by_code: dict[str, int] = {}
    games = refused_games = blocks = refused_blocks = 0
    for counts in rows:
        games += 1
        refused_games += 1 if counts.refused > 0 else 0
        blocks += counts.requests
        refused_blocks += counts.refused
        for code, count in counts.refusals:
            by_code[code] = by_code.get(code, 0) + count
    return ClassStat(games, refused_games, blocks, refused_blocks, tuple(sorted(by_code.items())))


def by_opponent_class(games: Iterable[Mapping[str, SheetCounts]]) -> ByOpponentClass:
    """The generation's rows (each from :func:`read_by_opponent`) summed per class."""
    rows = list(games)
    return ByOpponentClass(
        _stat(r["private"] for r in rows if "private" in r),
        _stat(r["synthetic"] for r in rows if "synthetic" in r),
    )
