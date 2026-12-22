"""``python -m areneon_ml.loop.tether PARENT COMMAND...``: a command that ends with its starter.

The watchdog starts the run through this, so that a run never goes on unwatched: whatever ends the
watchdog (SIGKILL, the OOM killer), this process sees within a second that it has another parent
and ends the command, with SIGTERM first and SIGKILL to the whole process group after ``GRACE``.

It leads the process group the command and everything it starts live in, writes nothing and takes
no decision. Its exit code is the command's (128 plus the signal for a command a signal ended).
Standard library only.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Sequence

GRACE = 120.0
LOOK_SECONDS = 1.0


def _ended(child: subprocess.Popen[bytes], seconds: float) -> bool:
    try:
        child.wait(seconds)
    except subprocess.TimeoutExpired:
        return False
    return True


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
        child.terminate()
        _ended(child, grace)
        os.killpg(os.getpgid(0), signal.SIGKILL)  # what is left of the group, this process too
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


def main(argv: Sequence[str]) -> int:
    return run(int(argv[0]), argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
