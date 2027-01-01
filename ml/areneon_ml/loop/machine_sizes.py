"""How many threads and processes a run uses, worked out from the machine it starts on.

Only sizes that change how fast a run is and nothing it computes: the game workers, the engine's
threads and the writers of ``--native-profile``, ``--early-load-workers``, ``--check-processes`` and
``--rows-check-threads``, each only where it says ``auto``. What is part of how a run computes (the
rows and slots of the inference service, the learner's part size) and what is checked are never
worked out.

The sizes are worked out once. ``<run>/native/sizes.json`` holds them with the machine they came
from, outside every hash, and a run that goes on uses them, also on another machine, unless
``--work-out-sizes-again`` asks for new ones.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.learner.early import DEFAULT_LIMIT_MB
from areneon_ml.loop import layout, memory_guard

AUTO = "auto"
RECORD = "sizes.json"
FORMAT = "machine-sizes/1"


@dataclass(frozen=True)
class _Rule:
    #: One for this many processors, and never more than ``most``.
    processors: int
    most: int


#: The parts are not all busy at the same time and the loading gives way to the games, so their sum
#: may be more than the processors. For 12 and 48 processors these are the sizes that were chosen by
#: hand for such machines, except for the early load workers on 12 (4 by hand). 12 writers are as
#: many as the play script's own thread budget holds beside its other parts. 24 engine threads, not
#: the 12 of the hand-made file for 48 processors: there a wave of games took 10.8 s with 24 and
#: 13.3 s with 12, and had the same bytes. More than 4 threads for the damage rows were no faster on
#: 48 processors, and the stream beside them took longer.
RULES = {
    "native_workers": _Rule(4, 6),
    "native_threads": _Rule(2, 24),
    "writers": _Rule(2, 12),
    "early_load_workers": _Rule(2, 24),
    "check_processes": _Rule(4, 6),
    "rows_check_threads": _Rule(3, 4),
}
NAMES = tuple(RULES)
#: What is made smaller first when the memory is short: what costs the least time.
_GIVE_UP = (
    "early_load_workers",
    "writers",
    "rows_check_threads",
    "check_processes",
    "native_workers",
)


class SizesError(ValueError):
    """The record of a run's sizes cannot be used."""


@dataclass(frozen=True)
class Found:
    """The machine as a start finds it: what this process may use of it."""

    processors: int
    available_memory_mb: int | None
    gpu_name: str | None


@dataclass(frozen=True)
class Needs:
    """What else decides how much memory the sizes take."""

    sheet: bool = False
    writer_threads: bool = False
    damage_rows: bool = False
    policy_workers: int = 1
    #: They hold the network on a GPU, which takes more main memory each.
    gpu_policy_workers: bool = False
    early_load_mb: int = DEFAULT_LIMIT_MB
    all_games: bool = False
    calls_ahead: bool = False
    #: How many rounds run at once: 2 with ``--next-round-early``.
    rounds: int = 1
    #: The sizes that are numbers already.
    given: Mapping[str, int] = field(default_factory=dict)


def _groups(own: Path, root: Path, older: str) -> list[Path]:
    """The directories of this process's control groups, its own first and then those above it."""
    try:
        lines = own.read_text(encoding="ascii").splitlines()
    except (OSError, ValueError):
        return []
    out = []
    for line in lines:
        _, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if controllers == "":
            top = root
        elif older in controllers.split(","):
            top = root / older
        else:
            continue
        place = top / path.lstrip("/")
        while place != top:
            out.append(place)
            place = place.parent
        out.append(top)  # what a container sees as its own
    return out


def _words(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="ascii").split()
    except (OSError, ValueError):
        return []


_SELF = Path("/proc/self/cgroup")
_GROUPS = Path("/sys/fs/cgroup")


def allowed_processors(
    own: Path = _SELF, groups: Path = _GROUPS, affinity: int | None = None
) -> int:
    """The processors this process may use: those it may run on, or fewer where its container has a
    limit on processor time."""
    found = len(os.sched_getaffinity(0)) if affinity is None else affinity
    for place in _groups(own, groups, "cpu"):
        limit = _words(place / "cpu.max") or [
            *_words(place / "cpu.cfs_quota_us"),
            *_words(place / "cpu.cfs_period_us"),
        ]
        time, period, *_ = [*limit, "", ""]
        if time.isdigit() and period.isdigit() and int(period) > 0:  # not "max" and not -1
            found = min(found, int(time) // int(period))
    return max(1, found)


def allowed_memory_mb(
    own: Path = _SELF, groups: Path = _GROUPS, meminfo: Path = memory_guard.MEMINFO
) -> int | None:
    """The free memory of the machine in MB, or less where its container has a limit; None where
    neither can be read. Files the system may drop from memory count as free."""
    free = memory_guard.available_bytes(meminfo)
    for place in _groups(own, groups, "memory"):
        limit, used, dropped = (
            _words(place / "memory.max"),
            _words(place / "memory.current"),
            "inactive_file",
        )
        if not limit:  # the older kind; its "no limit" is a number larger than any memory
            limit, used, dropped = (
                _words(place / "memory.limit_in_bytes"),
                _words(place / "memory.usage_in_bytes"),
                "total_inactive_file",
            )
        if not (limit and used and limit[0].isdigit() and used[0].isdigit()):
            continue
        stat = _words(place / "memory.stat")
        files = dict(zip(stat[::2], stat[1::2], strict=False)).get(dropped, "0")
        left = max(0, int(limit[0]) - int(used[0]) + int(files))
        free = left if free is None else min(free, left)
    return None if free is None else free >> 20


#: What later rounds need beyond the memory guard's count for a first one: the session, the learner
#: and the load keep memory between rounds. Two runs on a machine with 48 processors needed 3.2 and
#: 4.5 GB more at their lowest point, the guard's reserve included.
KEPT_BETWEEN_ROUNDS_MB = 5 * 1024


def _memory_mb(sizes: Mapping[str, int], needs: Needs) -> int:
    """What the memory guard will count for a first generation with these sizes, and what later
    ones need beyond it."""
    writers = sizes["writers"]
    # A run that names no number of these threads uses as many as the parts of each check.
    rows = sizes["rows_check_threads"] or sizes["check_processes"]
    play = memory_guard.NativePlay(
        service_workers=sizes["native_workers"],
        sheet_threads=writers if needs.sheet else 0,
        audit_processes=writers,
        early_load_workers=sizes["early_load_workers"],
        early_load_mb=needs.early_load_mb,
        check_processes=sizes["check_processes"],
        rows_threads=rows if needs.damage_rows else 0,
        writer_threads=writers if needs.writer_threads else 0,
        all_games=needs.all_games,
        calls_ahead=needs.calls_ahead,
        rounds=needs.rounds,
        unit_policy_workers=needs.policy_workers,
    )
    process = memory_guard.DEFAULT_GAME_PROCESS_BYTES
    process += needs.policy_workers * (
        memory_guard.DEFAULT_GPU_POLICY_WORKER_BYTES
        if needs.gpu_policy_workers
        else memory_guard.DEFAULT_POLICY_WORKER_BYTES
    )
    first = sum(play.parts.values()) + process + memory_guard.DRIVER_RESERVE_BYTES
    return (first >> 20) + KEPT_BETWEEN_ROUNDS_MB


def work_out(found: Found, names: Sequence[str], needs: Needs) -> dict[str, int]:
    """The sizes ``names`` for this machine, beside those that are numbers already. Rounds that run
    at once share the processors: each size is that of a machine with as many as one of them has.
    What does not fit the memory even with one of each is for the memory guard to refuse."""
    sizes = {
        name: max(1, min(found.processors // needs.rounds // rule.processors, rule.most))
        for name, rule in RULES.items()
    }
    sizes |= needs.given
    memory = found.available_memory_mb
    for name in _GIVE_UP:
        while (
            memory is not None
            and name in names
            and sizes[name] > 1
            and _memory_mb(sizes, needs) >= memory
        ):
            sizes[name] -= 1
    return {name: sizes[name] for name in names}


@dataclass(frozen=True)
class Settled:
    """The sizes a start uses, and what it worked out itself (empty: all were written down)."""

    sizes: dict[str, int]
    fresh: dict[str, int]
    found: Found
    #: What to say about them, or None.
    said: str | None


def _is_entry(entry: Any) -> bool:
    return (
        set(entry) == {"from_generation", "machine", "sizes"}
        and type(entry["from_generation"]) is int
        and entry["from_generation"] >= 1
        and set(entry["machine"]) == {"processors", "available_memory_mb", "gpu_name"}
        and set(entry["sizes"]) <= set(NAMES)
        and all(type(size) is int and size >= 1 for size in entry["sizes"].values())
    )


def _written(directory: Path) -> list[dict[str, Any]]:
    path = directory / RECORD
    if not path.exists():
        return []
    try:
        raw = layout.read_json(path)
        entries: list[dict[str, Any]] = raw["worked_out"]
        valid = raw["format"] == FORMAT and all(_is_entry(entry) for entry in entries)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SizesError(f"native/{RECORD} cannot be read") from error
    if not valid:
        raise SizesError(f"native/{RECORD} is not a {FORMAT} record")
    return entries


def _machine_words(machine: Mapping[str, Any]) -> str:
    return f"{machine['processors']} processors and {machine['gpu_name'] or 'no visible GPU'}"


def settle(
    directory: Path,
    names: Sequence[str],
    needs: Needs,
    found: Found,
    *,
    again: bool,
) -> Settled:
    """The sizes ``names`` of a run (``directory``: its ``native/``): those written down, and the
    others worked out here. Writes nothing."""
    entries = [] if again else _written(directory)
    kept: dict[str, int] = {}
    elsewhere: Mapping[str, Any] | None = None
    here = asdict(found)
    for entry in entries:
        used = {name: size for name, size in entry["sizes"].items() if name in names}
        kept |= used
        if used and any(entry["machine"][key] != here[key] for key in ("processors", "gpu_name")):
            elsewhere = entry["machine"]
    missing = [name for name in names if name not in kept]
    beside = replace(needs, given={**needs.given, **kept})
    fresh = work_out(found, missing, beside) if missing else {}
    words = []
    if fresh:
        listed = ", ".join(f"{name} {size}" for name, size in fresh.items())
        words.append(f"sizes worked out for {_machine_words(here)}: {listed}")
    if elsewhere is not None:
        words.append(
            f"WARNING: this run keeps the sizes worked out for {_machine_words(elsewhere)}, and "
            f"this machine has {_machine_words(here)}. --work-out-sizes-again makes new ones"
        )
    sizes = {name: (kept | fresh)[name] for name in names}
    return Settled(sizes, fresh, found, "; ".join(words) or None)


def bind_sizes(directory: Path, settled: Settled, last_committed: int) -> None:
    """Write down what this start worked out. Needs the run lock."""
    if not settled.fresh:
        return
    entry = {
        "from_generation": last_committed + 1,
        "machine": asdict(settled.found),
        "sizes": settled.fresh,
    }
    record = {"format": FORMAT, "worked_out": [*_written(directory), entry]}
    directory.mkdir(exist_ok=True)
    layout.write_atomic(directory / RECORD, jcs(record) + b"\n")
