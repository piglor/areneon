"""The owner's recorded permission for AI agents, Python twin of ``agent-permission.ts``.

``private-data/agent-permission.json`` of this checkout names what the owner has allowed, one word
each. A guard that is asked with one of these words lets an agent's session pass; every other one
refuses it as before. Only ``allow_agents.py`` writes the file: in the owner's own terminal, or for
an agent that the owner has told to. The owner deletes it to take the permission back.

The file counts only as a private one of the invoking user (mode 0600, in a directory of mode 0700,
no link) and in exactly the form that is written. Anything else is no permission. Later words may
stand beside ``own_teams``. It records the owner's yes and prevents accidents; a program that writes
the file itself gets past it. ``fixtures/private-guard/agent-permission.json`` holds the cases that
both languages are tested on.
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Final

NAME: Final = "agent-permission.json"
#: Read the owner's own teams and start commands and runs on them, on this computer.
OWN_TEAMS: Final = "own_teams"
#: Start a rented session of a run on them, each run within the limits of its own yes
#: (``session_limits.py``). Only the Python side asks for it.
RENTED_SESSION: Final = "rented_session"
WRITTEN: Final = b'{"allows":["own_teams","rented_session"],"format":"agent-permission/1"}\n'
#: Set by the tests, for every process they start: the checkout's own file then counts for nothing.
#: It can only take a permission away.
IGNORE: Final = "ARENEON_IGNORE_AGENT_PERMISSION"
PLACE: Path = Path(__file__).resolve().parents[3] / "private-data"

_FORM: Final = re.compile(
    rb'\{"allows":\[("[a-z_]+"(?:,"[a-z_]+")*)\],"format":"agent-permission/1"\}\n'
)
_MOST: Final = 1024


def _me() -> int:
    return os.getuid()


def _private(info: os.stat_result) -> bool:
    return info.st_uid == _me() and not info.st_mode & 0o077


def permits(word: str, directory: Path | None = None) -> bool:
    """Whether the owner's permission is there and names ``word``."""
    if directory is None and os.environ.get(IGNORE):
        return False
    place = PLACE if directory is None else directory
    try:
        about = os.lstat(place)
        if not stat.S_ISDIR(about.st_mode) or not _private(about):
            return False
        fd = os.open(place / NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not _private(info):
                return False
            text = file.read(_MOST + 1)
            found = _FORM.fullmatch(text) if len(text) <= _MOST else None
    except OSError:
        return False
    return found is not None and f'"{word}"'.encode() in found[1].split(b",")
