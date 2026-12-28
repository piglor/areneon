"""What the comparison of the two engines found before a run on the owner's teams, and whether it is
the one its start needs (``python -m scripts.compare_engines``).

The record lies in the run directory and holds numbers and hashes only. It counts for the run
config, the training teams file, the ledger and the commit it was made with: with any other of
them the battles are to be compared again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from areneon_contracts.contracts import jcs, sha256_hex

FORMAT: Final = "engine-comparison/1"
FILE: Final = "engine-comparison.json"
#: The least battles that say enough.
BATTLES: Final = 10_000


def facts(
    raw: Mapping[str, Any], teams_sha256: str | None, commit: str, ledger: str | None
) -> dict[str, Any]:
    """What a comparison is of."""
    return {
        "format": FORMAT,
        "run_config_hash": sha256_hex(jcs(raw)),
        "training_teams_sha256": teams_sha256,
        "commit": commit,
        "ledger_hash": ledger,
    }


def record(of: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    """``report`` is what the comparison printed. Only its numbers are kept."""
    numbers = {
        "battles": report["battles"],
        "steps": report["steps"],
        "differing_battles": report["differing_battles"],
        "teams_compared": report["teams"]["compared"],
        "teams_not_admitted": report["teams"]["not_admitted"],
    }
    if any(type(value) is not int for value in numbers.values()):
        raise ValueError("the comparison did not print whole numbers")
    return {**of, **numbers}


def passed(run_dir: Path, of: Mapping[str, Any]) -> bool:
    """Whether the run directory has a comparison of exactly this, long enough and without a
    difference."""
    try:
        found = json.loads((run_dir / FILE).read_text(encoding="utf-8"))
        return (
            all(found[name] == value for name, value in of.items())
            and type(found["battles"]) is int
            and found["battles"] >= BATTLES
            and found["differing_battles"] == 0
            and type(found["differing_battles"]) is int
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False
