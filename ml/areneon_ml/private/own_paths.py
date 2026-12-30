"""Keeps a read-only command that takes a run directory away from what is the owner's alone.

A command that prints numbers only may be asked about a private run in the owner's own session. In
an agent's session (``areneon_ml.private.owner_session``) it must not open anything below a
``private-data`` directory. Call :func:`assert_own_path` before the first read. Accident
prevention, not a boundary.
"""

from __future__ import annotations

import errno
import os
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Final

from areneon_ml.private.owner_session import agent_refusal_code

PRIVATE_DATA: Final = "private-data"


class OwnPathError(Exception):
    """A path an agent's session may not read. The message names the option, never the path."""


def assert_own_path(option: str, path: Path, env: Mapping[str, str]) -> None:
    """Refuse ``path`` in an agent's session if it is written, or leads, below ``private-data``.

    ``realpath`` follows a link before the ``..`` after it, as the system does when it opens the
    path; ``abspath`` takes the path as it is written. The path need not exist.
    """
    if agent_refusal_code(env) is None:
        return
    try:
        os.path.realpath(path, strict=True)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise OwnPathError(f"{option} is a link that cannot be followed") from None
    for place in (os.path.abspath(path), os.path.realpath(path)):
        if PRIVATE_DATA in PurePath(place.lower()).parts:  # some drives ignore case
            raise OwnPathError(
                f"{option} leads into {PRIVATE_DATA}/, which is for the owner's own terminal only"
            )
