"""``python -m areneon_ml.loop.tether PARENT COMMAND...``: a command that ends with its starter.

The watchdog starts the run through this, so that a run never goes on unwatched: whatever ends the
watchdog (SIGKILL, the OOM killer), this process sees within a second that it has another parent
and ends the command, with SIGTERM first and, after ``GRACE`` at the latest, SIGKILL to the whole
process group and to every process that carries its mark (a service may have left the group).

It leads the process group the command and everything it starts live in, writes nothing and takes
no decision. Its exit code is the command's (128 plus the signal for a command a signal ended).
Standard library only.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

#: The variable everything the command starts inherits, with what this start is known by.
MARK = "ARENEON_WATCHED_RUN"
GRACE = 120.0
LOOK_SECONDS = 1.0


def marked(mark: str, proc: Path = Path("/proc")) -> list[int]:
    """The processes that carry a mark, those that have ended but are not reaped included.

    One look at ``/proc``. A process in the middle of ``exec`` (the moments after the kernel has
    built its new memory and before it has set up its arguments and environment, which is after
    its starter's ``Popen`` has returned) shows an empty environment and is missed by that look;
    the next look sees it. So a caller that must find a process it has just started looks again
    until a deadline, and a check that nothing is left is as sure as one look can be: it can miss a
    process in that moment, and a loop that repeats it finds that process at its next turn.
    """
    if not mark:
        return []
    wanted = f"{MARK}={mark}".encode()
    found = []
    for entry in proc.iterdir():
        if entry.name.isdigit():
            with contextlib.suppress(OSError):  # it ended, or it is another user's
                if wanted in (entry / "environ").read_bytes().split(b"\0"):
                    found.append(int(entry.name))
    return found


def _ended(child: subprocess.Popen[bytes], seconds: float) -> bool:
    try:
        child.wait(seconds)
    except subprocess.TimeoutExpired:
        return False
    return True


def _end_strays() -> None:
    """End what carries this start's mark and has left its process group."""
    with contextlib.suppress(OSError):
        for pid in marked(os.environ.get(MARK, "")):
            if pid != os.getpid():
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)


def run(parent: int, command: Sequence[str], grace: float = GRACE) -> int:
    """Run ``command`` while ``parent`` is this process's parent."""
    if os.getppid() != parent:
        return 128 + signal.SIGTERM  # it ended before this process looked
    # A SIGTERM goes to the whole group, so the command has it too: wait for it, do not go first.
    signal.signal(signal.SIGTERM, lambda *_: None)
    child = subprocess.Popen(list(command))
    while not _ended(child, LOOK_SECONDS):
        if os.getppid() == parent:
            continue
        try:
            child.terminate()
            _ended(child, grace)
            _end_strays()
        finally:  # what is left of the group, this process too
            os.killpg(os.getpgid(0), signal.SIGKILL)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


def main(argv: Sequence[str]) -> int:
    return run(int(argv[0]), argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
