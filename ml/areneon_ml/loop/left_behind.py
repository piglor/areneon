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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MARK = "ARENEON_WATCHED_RUN"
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

    def groups(self) -> set[int]:
        """The process groups with a live process of this start."""
        if self.boot != boot_id() or self._tether() is None:
            return set()
        wanted = f"{MARK}={self.mark}".encode()
        found = set()
        for entry in PROC.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                marked = wanted in (entry / "environ").read_bytes().split(b"\0")
            except OSError:
                continue  # it ended, or it is another user's
            fields = _stat(int(entry.name)) if marked else None
            if fields is not None:
                found.add(int(fields[_GROUP]))
        return found


def named(group: int, run_dir: Path) -> bool:
    """Whether another live process of this group number names the run on its command line."""
    for entry in PROC.iterdir():
        if entry.name == str(os.getpid()):
            continue
        fields = _stat(int(entry.name)) if entry.name.isdigit() else None
        if fields is None or int(fields[_GROUP]) != group:
            continue
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if os.fsencode(run_dir) in words:
            return True
    return False
