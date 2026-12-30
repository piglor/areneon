"""The damage rows of a run's games and those without a number, by cause.

A feature set that prices each Pokemon as it is now (``probe-damage/4``, ``probe-damage-sheet/1``)
leaves some rows ``unsupported`` for a cause it names: the state of a Pokemon, or a sheet without a
set. The games count both; this module reads the closed ``feature_state`` object of a game row
(``generation.json``) and sums it. Counts only: no Pokemon, team or battle is named.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from areneon_ml.model.options import FEATURE_SETS, SHEET_ROWS
from areneon_ml.regulation import ACTIVE_FORMAT

#: The damage rows that read the terrain in play. Every other set still declares a terrain that
#: another one replaced, which its stored rows were made with.
CURRENT_SETS = ("probe-damage/4", SHEET_ROWS)
OLDER_SETS = tuple(name for name in FEATURE_SETS if name not in CURRENT_SETS)

#: Why a damage row has no number (``shown-state.ts``): the state, or a sheet without a set.
UNPRICED_CAUSES = (
    "transformed",
    "changed_types",
    "no_sheet_entry",
    "no_legal_set",
    "status_blocked",
)


class StateRowsError(ValueError):
    """A ``feature_state`` object breaks its rules (the message names a rule, never a value)."""


@dataclass(frozen=True)
class StateRows:
    rows: int
    unpriced: tuple[tuple[str, int], ...]  # in the order of UNPRICED_CAUSES, each cause once

    @property
    def without_number(self) -> int:
        return sum(count for _, count in self.unpriced)


def _count(value: object, what: str) -> int:
    if type(value) is not int or value < 0:
        raise StateRowsError(f"{what} is not a non-negative integer")
    return value


def read_state_rows(raw: object, what: str = "feature_state") -> StateRows:
    """A closed ``{rows, unpriced: {cause: count}}`` object, at most ``rows`` in all."""
    if not isinstance(raw, Mapping) or set(raw) != {"rows", "unpriced"}:
        raise StateRowsError(f"{what} must hold exactly rows and unpriced")
    rows, unpriced = _count(raw["rows"], f"{what} rows"), raw["unpriced"]
    if not isinstance(unpriced, Mapping) or not set(unpriced) <= set(UNPRICED_CAUSES):
        raise StateRowsError(f"{what} unpriced is not an object of known causes")
    found = StateRows(
        rows,
        tuple((c, _count(unpriced[c], f"{what} {c}")) for c in UNPRICED_CAUSES if c in unpriced),
    )
    if found.without_number > rows:
        raise StateRowsError(f"{what} has more rows without a number than rows")
    return found


def total(items: Iterable[StateRows]) -> StateRows:
    """The rows and each cause's count summed."""
    found = list(items)
    by_cause: dict[str, int] = {}
    for one in found:
        for cause, count in one.unpriced:
            by_cause[cause] = by_cause.get(cause, 0) + count
    return StateRows(
        sum(one.rows for one in found),
        tuple((cause, by_cause[cause]) for cause in UNPRICED_CAUSES if cause in by_cause),
    )


def older_set_words(config: Mapping[str, Any]) -> str | None:
    """What a run of the active format on an older damage feature set is told, or ``None``."""
    options = config["model"]["encoder"].get("options", {})
    named = options.get("candidate_features", {}).get("feature_set")
    if config["format_id"] != ACTIVE_FORMAT or named not in OLDER_SETS:
        return None
    return (
        f"the damage rows of {named} are wrong after one terrain replaces another: they still "
        "count the first one. A new run names probe-damage/4 or, with the opponent_sheet option, "
        f"{SHEET_ROWS}."
    )
