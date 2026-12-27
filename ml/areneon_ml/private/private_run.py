"""The start of a training run on the owner's own teams (``private_pool`` in its run config).

Only the owner starts one, in their own terminal, and everything it writes stays below their
``private-data/``: the run directory must be a private root and the scratch files of its
processes go to ``private-data/tmp``. An error's own words can quote a team, so they go to a file
in the run directory and the terminal shows fixed words only.
"""

from __future__ import annotations

import os
import tempfile
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from areneon_ml.private.owner_session import OwnerSession, assert_owner_session
from areneon_ml.private.private_root import assert_private_root

#: The loop script of such a run, which alone reads the owner's teams: one file, in the package that
#: no other code names.
SCRIPT_GLOB: Final = "packages/*/scripts/private-play-generation.ts"
ERROR_FILE: Final = "last-error.txt"


class PrivateRunError(Exception):
    """The run stopped; the reason is in the run directory, for the owner only."""

    def __init__(self, cause: Exception) -> None:
        super().__init__(
            "the run on your own teams stopped. The reason can quote a team, so it is not shown "
            f"here: read {ERROR_FILE} in the run directory, and do not paste it anywhere"
        )
        self.cause = cause


def is_private_run(raw: Mapping[str, Any]) -> bool:
    return raw.get("private_pool") is not None


def play_script(repo: Path) -> str:
    """The path of the loop script below ``repo``."""
    (found,) = repo.glob(SCRIPT_GLOB)
    return str(found.relative_to(repo))


def guarded_run[T](
    raw: Mapping[str, Any],
    run_dir: Path,
    body: Callable[[], T],
    *,
    session: OwnerSession | None = None,
) -> T:
    """``body()``; for a run on the owner's teams after the checks, with its errors kept back."""
    if not is_private_run(raw):
        return body()
    assert_owner_session(session)
    root = assert_private_root(run_dir.absolute())
    scratch = _scratch(root)
    before = os.umask(0o077), tempfile.tempdir, os.environ.get("TMPDIR")
    tempfile.tempdir = os.environ["TMPDIR"] = str(scratch)
    try:
        return body()
    except Exception as error:
        _keep(root / ERROR_FILE, "".join(traceback.format_exception(error)))
        raise PrivateRunError(error) from None
    finally:
        os.umask(before[0])
        tempfile.tempdir = before[1]
        if before[2] is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = before[2]


def _scratch(root: Path) -> Path:
    """``private-data/tmp`` (0700): scratch files hold teams, so they never go to ``/tmp``."""
    parts = root.parts
    data = len(parts) - 1 - parts[::-1].index("private-data")
    scratch = Path(*parts[: data + 1]) / "tmp"
    scratch.mkdir(mode=0o700, exist_ok=True)
    return assert_private_root(scratch)


def _keep(path: Path, text: str) -> None:
    """The last error, mode 0600, in place of an earlier one; a link there is not followed."""
    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        out.write(text)
