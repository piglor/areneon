"""What a run on the owner's teams is doing, in numbers and fixed words only (standard library only; it changes nothing).

  .venv/bin/python -m scripts.private_status --run-dir private-data/runs/RUN

Such a run's logs, records and error words can name a team, so they stay below `private-data/`. This prints one JSON object
that cannot: every value is a whole number, true, false, null or a word of the lists in this file. What is not one of them in
the run's files is left out. It is the only output of such a run that may be shown, kept or sent elsewhere.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts import run_status

#: Why a watchdog ends a run (`ml/areneon_ml/loop/watchdog.py`); another word is `other`.
CAUSES = frozenset(
    {
        *("max_hours", "disk", "backlog", "superseded", "clip_fraction", "approx_kl"),
        *("non_finite_loss", "forfeits", "calibration", "calibration_unchecked", "collapse"),
        *("collapse_unchecked", "plateau", "plateau_unchecked", "unreadable_generation"),
        *("no_progress", "run_refused", "wrong_lists", "trap_contradiction"),
    }
)
#: The parts of a generation whose time is measured.
PHASES = ("play", "write", "load", "train", "seal")
#: What the opponent sheet cost a generation: a count of blocks, milliseconds summed over all threads, and counts of Episodes.
SHEET_COST = (
    "blocks",
    "play_ms",
    "writer_ms",
    "load_ms",
    "total_ms",
    "episodes",
    "rebuilt_episodes",
)
#: The status file of the fast training loop, in its run directory. It counts updates, and has no generations.
FAST_STATUS, FAST_FORMAT = "status.json", "fast-status/1"
FAST_STATES = ("starting", "running", "stopping", "stopped", "halted", "finished")
FAST_LEVELS = ("ok", "wait", "halt")
FAST_ALARMS = (
    *("fault", "finite", "difference", "check_failed", "check_silent", "check_behind"),
    *("strength", "kl", "loop_silent", "disk", "disk_c", "memory"),
)
#: Shown as whole numbers.
FAST_COUNTS = (
    *("update", "games", "games_s", "turns", "matches", "checked_games", "listed_games"),
    *("check_update", "lanes", "disk_gb", "disk_c_gb", "memory_gb", "rare_few", "rare_all"),
    *("restarts", "session", "hours"),
)
#: Shown in millionths, with `_ppm` after the name.
FAST_PARTS = ("explained", "entropy", "kl", "against_before", "against_random")
#: How many of the last generations are shown.
LAST = 5


def number(value: object) -> int | None:
    """The whole number of a value; None when it is none."""
    if type(value) is int:
        return value
    return int(value) if type(value) is float and abs(value) < float("inf") else None


def part(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def standing(found: str) -> str:
    """The first words of the public status: what follows them there quotes the run's own records."""
    words = ("RUNNING", "NOT SURE", "STOPPED", "FINISHED", "NOT RUNNING")
    return next(word for word in words if found.startswith(word))


def generation(run: Path, index: int) -> dict[str, Any]:
    folder = run / "generations" / f"g{index:06d}"
    summary = run_status.read(folder / "generation.json")
    metrics = run_status.read(run / "metrics" / f"g{index:06d}.json")
    times, cost = part(metrics.get("phase_ms")), part(metrics.get("sheet_cost"))
    games = summary.get("games")
    return {
        "generation": index,
        "games": len(games) if isinstance(games, list) else None,
        "forfeits": number(summary.get("forfeits")),
        "phase_ms": {name: number(times.get(name)) for name in PHASES},
        # Left out when it was not measured, or the networks read no sheet.
        **({"sheet_cost": {name: number(cost.get(name)) for name in SHEET_COST}} if "sheet_cost" in metrics else {}),
    }  # fmt: skip


def known(value: object, words: Sequence[str]) -> str:
    return next((word for word in words if value == word), "other")


def fast_report(run: Path, now: float) -> dict[str, Any] | None:
    """The fast loop's own status, word by word; None when this is no run of it."""
    path = run / FAST_STATUS
    said = run_status.read(path)
    if said.get("format") != FAST_FORMAT:
        return None
    alarms = said.get("alarms")
    parts = {name: float(said[name]) if type(said.get(name)) in (int, float) else float("nan") for name in FAST_PARTS}  # fmt: skip
    return {
        "state": known(said.get("state"), FAST_STATES),
        "level": known(said.get("level"), FAST_LEVELS),
        "alarms": [known(part(one).get("alarm"), FAST_ALARMS) for one in (alarms if isinstance(alarms, list) else [])],
        "silent_seconds": number(now - path.stat().st_mtime),
        **{name: number(said.get(name)) for name in FAST_COUNTS},
        **{f"{name}_ppm": number(value * 1e6) for name, value in parts.items()},
    }  # fmt: skip


def report(run: Path, now: float, alive: Callable[[object], bool]) -> dict[str, Any]:
    folder = run.with_name(f"{run.name}.watch")
    state = run_status.read(folder / "watch.json")
    stop = run_status.read(folder / "stop.json")
    fault = part(state.get("last_fault"))
    refused = part(state.get("refused_games"))
    results = part(state.get("plateau")).get("results")
    newest = run_status.newest(run)
    cause = stop.get("cause")
    return {
        "standing": standing(run_status.standing(run, state, now, alive)),
        "generation": newest,
        "used_seconds": number(state.get("used_seconds")),
        "silent_seconds": number(now - (number(state.get("heartbeat_unix")) or 0)),
        "stops": number(state.get("stops")),
        "stop_cause": None if not stop else cause if cause in CAUSES else "other",
        "tries": number(part(state.get("tries")).get("count")),
        "last_fault": {
            name: number(fault.get(name)) for name in ("generation", "code", "try", "unix")
        },
        "refused_games": {
            name: number(refused.get(name)) for name in ("wrong_list", "refused_choice")
        },
        "strength": [
            [number(value) for value in one]
            for one in (results if isinstance(results, list) else [])
            if isinstance(one, list)
        ],
        "last_generations": [generation(run, g) for g in range(max(1, newest - LAST + 1), newest + 1)],
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.private_status", allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run, now = args.run_dir.resolve(), time.time()
    found = fast_report(run, now) or report(run, now, run_status.watching)
    print(json.dumps(found, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
