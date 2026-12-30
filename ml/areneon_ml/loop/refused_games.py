"""How often the native engine offered a wrong list, counted over a run.

A generation keeps a record of every game in which the native engine offered a list that is not the
pinned enumerator's, or refused a choice from its own list (``refused-games/`` in its directory;
``docs/architecture/native-loop.md``). The records are committed with the generation and are never
pruned, so the count is read from the run directory and is the same on another machine; a run
rebuilt without its games has the counts in the list beside it (``left_out``). A record may stem
from an earlier try of its generation: a game counts once.

Only the games with a wrong list have a limit over the run
(``config/run-host/refused-games-limit.json``): Showdown plays them, so nothing wrong reaches the
training, but more than a rare one means that the engine's rules are not the ones it was admitted
with. The refused choices are only reported; each generation holds them to a cap of its own.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.loop.layout import MANIFEST, REFUSED_GAMES
from areneon_ml.loop.left_out import left_out

LIMIT = REPO / "config/run-host/refused-games-limit.json"
WRONG_LIST = "candidate_list"
REFUSED_CHOICE = "refused_choice"
MICRO = 1_000_000


@dataclass(frozen=True)
class Counted:
    """Games, each once."""

    wrong_list: int = 0
    refused_choice: int = 0

    def __bool__(self) -> bool:
        return self.wrong_list + self.refused_choice > 0


class MissingRecordsError(ValueError):
    """Records that a generation's manifest names are not here, or nobody can tell because the
    manifest cannot be read. ``counted`` has the records that are here."""

    def __init__(self, counted: Counted) -> None:
        super().__init__("records of refused games are missing")
        self.counted = counted


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return value


def count(generation_dir: Path) -> Counted:
    """The games of one committed generation that have a record, or had one before the run was
    rebuilt without its games. MissingRecordsError: one that its manifest names is not here."""
    absent = left_out(generation_dir.parent.parent, int(generation_dir.name[1:]))
    if absent.files:
        return Counted(absent.wrong_list, absent.refused_choice)
    games: dict[str, set[int]] = {}
    for path in (generation_dir / REFUSED_GAMES).glob("*.json"):
        record = _object(path)
        games.setdefault(record["cause"], set()).add(int(record["game"]))
    found = Counted(len(games.get(WRONG_LIST, ())), len(games.get(REFUSED_CHOICE, ())))
    try:
        named = list(_object(generation_dir / MANIFEST)["files"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MissingRecordsError(found) from exc
    records = [generation_dir / name for name in named if name.startswith(f"{REFUSED_GAMES}/")]
    if not all(path.is_file() for path in records):
        raise MissingRecordsError(found)
    return found


def alerts(generation_dir: Path, generation: int) -> list[str]:
    """One line for each place in the records of a generation: the cause and where it was. The play
    process says the same, but what it says is only kept when it fails."""
    records = [(_object(p), p.name) for p in (generation_dir / REFUSED_GAMES).glob("*.json")]
    records.sort(key=lambda one: (one[0]["attempt"], one[0]["game"], one[1]))
    return [
        f"ALERT native play: {record['cause']} in generation {generation}, attempt "
        f"{record['attempt']}, game {record['game']}, {at['player']}, turn {at['turn']}, request "
        f"{at['request_seq']}: kept as {REFUSED_GAMES}/{name}"
        for record, name in records
        for at in record["at"]
    ]


def total(counts: Iterable[Counted]) -> Counted:
    found = list(counts)
    return Counted(sum(c.wrong_list for c in found), sum(c.refused_choice for c in found))


def native_games(generation_dir: Path) -> int:
    """The games of one committed generation that the native engine played."""
    native = _object(generation_dir / "league-run.json").get("native")
    return 0 if native is None else int(native["native_games"])


def over_limit(wrong_list: int, generation_dirs: Iterable[Path], limit: Path = LIMIT) -> bool:
    """Whether so many games with a wrong list are too many for these generations."""
    allowed = _object(limit)
    if wrong_list < allowed["games"]:
        return False
    given = wrong_list + sum(native_games(path) for path in generation_dirs)
    return bool(wrong_list * MICRO > allowed["ppm"] * given)
