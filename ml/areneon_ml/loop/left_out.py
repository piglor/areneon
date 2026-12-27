"""What a rebuilt run lacks on purpose: the games of its earlier generations.

A copy of a run made to go on with it can be made without its games (``run-archive.ts push
--without-games``). The command that rebuilds the run then writes ``<run-dir>.left-out.json``
beside it. It names every file that is missing, with the hash its generation's manifest states,
and says how many refused games the missing records stand for. A missing file is accepted only when
it is named there and is one that holds games (:func:`holds_games`); every other one, such as the
learner's state, is still refused.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "run-left-out/1"
#: The same rule as ``holdsGames`` in ``run-archive-index.ts``.
_GAMES = re.compile(r"(?:stream\.jsonl|episodes/.+|refused-games/.+)")
_HASH = re.compile(r"[0-9a-f]{64}")


class LeftOutError(ValueError):
    """The list of missing files cannot be read."""


@dataclass(frozen=True)
class LeftOut:
    """What one generation lacks: its files by hash, and the refused games among them."""

    files: dict[str, str] = field(default_factory=dict)
    wrong_list: int = 0
    refused_choice: int = 0


NOTHING = LeftOut()


def holds_games(name: str) -> bool:
    """Whether a generation's file (its path relative to the generation) holds games."""
    return _GAMES.fullmatch(name) is not None


def left_out_file(run_dir: Path) -> Path:
    own = Path(os.path.abspath(run_dir))  # ``.`` has no name
    return own.with_name(f"{own.name}.left-out.json")


def left_out(run_dir: Path, generation: int) -> LeftOut:
    """What this generation lacks on purpose; nothing for a run that is whole."""
    path = left_out_file(run_dir)
    if not path.exists():
        return NOTHING
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value["format"] != FORMAT:
            raise ValueError("another format")
        entry = value["generations"].get(str(generation))
        if entry is None:
            return NOTHING
        files, games = entry["files"], entry["refused_games"]
        found = LeftOut(dict(files), games["wrong_list"], games["refused_choice"])
        sound = all(holds_games(k) and _HASH.fullmatch(v) for k, v in found.files.items()) and all(
            type(n) is int and n >= 0 for n in (found.wrong_list, found.refused_choice)
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LeftOutError(f"{path.name} cannot be read") from exc
    if not sound:
        raise LeftOutError(f"{path.name} names a file that holds no games, or is no such list")
    return found
