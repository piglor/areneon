"""The training teams file of a run on real teams (docs/public-teams.md): which one a run plays.

The simulator side reads the file in place of the snapshots of teams when it is there. The driver
holds it to one file: the first generation that finds it writes the file's SHA-256 into
``training-teams.json``, committed with the generation, and each later one, on any machine, plays
only with that file. A run that never had one reads the snapshots, and holds no such record.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.learner.config import RunConfig
from areneon_ml.loop import layout

RECORD = "training-teams.json"
DIRECTORY = "training-teams"


class TrainingTeamsError(Exception):
    """The training teams are not the ones the run has played with."""


def pool_key(raw: Mapping[str, Any]) -> str:
    """The settings of a run config that decide its teams, as one hash: ``poolKey`` of
    ``packages/team-dataset/src/training-teams-file.ts``."""
    dataset, public = raw.get("team_dataset"), raw.get("public_teams") or {}
    named = {
        "format_id": raw["format_id"],
        "dataset_hash": None if dataset is None else dataset["dataset_hash"],
        "excluded_abilities": raw["generation"]["excluded_abilities"],
        "public_teams": {field: value for field, value in public.items() if field != "path"},
        "private_pool": raw.get("private_pool"),
    }
    return sha256_hex(jcs(named))


def file_path(config: RunConfig, run_dir: Path) -> Path | None:
    """Where the simulator side looks for the file; None for a run without real teams."""
    if config.raw.get("private_pool") is not None:
        parts = run_dir.resolve().parts
        if "private-data" not in parts:
            raise TrainingTeamsError("the run directory is not below private-data")
        root = Path(*parts[: len(parts) - parts[::-1].index("private-data")])
    elif config.raw.get("public_teams") is not None:
        root = Path(config.raw["public_teams"]["path"])
    else:
        return None
    return root / DIRECTORY / f"{pool_key(config.raw)}.json"


def recorded(directory: Path) -> str | None:
    """The hash of the file the generation in ``directory`` was played with; None without one."""
    path = directory / RECORD
    if not path.exists():
        return None
    raw = layout.read_json(path)
    if not isinstance(raw, dict) or set(raw) != {"sha256"} or not isinstance(raw["sha256"], str):
        raise TrainingTeamsError(f"{RECORD} of the last generation does not name one file")
    return raw["sha256"]


def same_file(config: RunConfig, run_dir: Path, last: Path) -> str | None:
    """The hash of the file the next generation plays with, None when it reads the snapshots.

    Refused when ``last``, the newest committed generation, was played with another one."""
    path = file_path(config, run_dir)
    if path is None:
        return None
    found = layout.sha256_file(path) if path.is_file() else None
    before = recorded(last)
    if before is not None and found is None:
        raise TrainingTeamsError(
            "the training teams file this run has played with is not there: put it back"
        )
    if before is not None and found != before:
        raise TrainingTeamsError(
            "the training teams file is not the one this run has played with: put that one back"
        )
    return found


def record(work: Path, sha256: str | None) -> None:
    """Name the file in the generation that was played with it."""
    if sha256 is not None:
        layout.write_json(work / RECORD, {"sha256": sha256})
