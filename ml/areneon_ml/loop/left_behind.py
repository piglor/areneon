"""Which processes an earlier start of a watched run left behind.

A number alone says nothing: after a reboot, or once the process numbers have gone round, it can
belong to anything, such as somebody's own ``loop report --run-dir X``. So a start of the run is
known by three things kept in ``watch.json``: the boot it was made in, the tether's number with the
time that process started, and a mark in the environment everything it starts inherits. A process
is that start's only when the boot is the same, the tether's number was not given away since, and
the process carries the mark.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_ml.loop.tether import marked

PROC = Path("/proc")
#: The fields after the command name of ``/proc/<pid>/stat``.
_STATE, _GROUP, _STARTED = 0, 2, 19


def boot_id() -> str:
    return (PROC / "sys/kernel/random/boot_id").read_text().strip()


def _stat(pid: int) -> list[str] | None:
    """The fields of a live process, None for one that has ended."""
    try:
        fields = (PROC / str(pid) / "stat").read_text().rpartition(")")[2].split()
    except OSError:
        return None
    return None if fields[_STATE] == "Z" else fields


@dataclass(frozen=True)
class Started:
    """One start of the run."""

    boot: str
    #: The tether: the leader of the run's process group.
    pid: int
    #: When it started, in clock ticks since the boot.
    ticks: int
    mark: str

    @classmethod
    def of(cls, pid: int, mark: str) -> Started:
        fields = _stat(pid)
        return cls(boot_id(), pid, -1 if fields is None else int(fields[_STARTED]), mark)

    @classmethod
    def read(cls, state: Mapping[str, Any]) -> Started:
        found = state["started"]
        return cls(str(found["boot"]), int(found["pid"]), int(found["ticks"]), str(found["mark"]))

    def as_dict(self) -> dict[str, str | int]:
        return {"boot": self.boot, "pid": self.pid, "ticks": self.ticks, "mark": self.mark}

    def _tether(self) -> bool | None:
        """Whether the tether lives; None when its number is another process's by now."""
        fields = _stat(self.pid)
        if fields is None:
            return False
        return True if int(fields[_STARTED]) == self.ticks else None

    @property
    def tethered(self) -> bool:
        return self.boot == boot_id() and self._tether() is True

    def unmarked(self) -> list[str]:
        """What lives in the run's group, marked or not, as ``<number> (<program>)``.

        A play worker is started with an empty environment, so it has no mark. A group number is
        not given away while the group has a member, but it could have been empty in between: not
        sure enough to end anything, and enough not to start beside it.
        """
        if self.boot != boot_id() or self._tether() is None:
            return []
        return [_name(entry) for entry in _members(self.pid)]

    def groups(self) -> set[int]:
        """The process groups with a live process of this start."""
        if self.boot != boot_id() or self._tether() is None:
            return set()
        pids = [*marked(self.mark, PROC), *marked(match_mark(self.mark), PROC)]
        fields = map(_stat, pids)
        return {int(found[_GROUP]) for found in fields if found is not None}


def match_mark(mark: str) -> str:
    """The mark of the plateau matches played beside a start.

    Another one than the run's: a tether ends everything with its own mark, and the match's is done
    long before the run's, which may still be cleaning up.
    """
    return f"{mark}-match"


def _members(group: int) -> Iterator[Path]:
    """The other live processes of a group number, by their directory."""
    for entry in PROC.iterdir():
        if not entry.name.isdigit() or entry.name == str(os.getpid()):
            continue
        fields = _stat(int(entry.name))
        if fields is not None and int(fields[_GROUP]) == group:
            yield entry


def _name(entry: Path) -> str:
    """A process by its number and program: never its arguments."""
    try:
        return f"{entry.name} ({(entry / 'comm').read_text().strip()})"
    except OSError:
        return entry.name


def named(group: int, run_dir: Path) -> list[str]:
    """The other live processes of this group number that name the run on their command line."""
    found = []
    for entry in _members(group):
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if os.fsencode(run_dir) in words:
            found.append(_name(entry))
    return found
