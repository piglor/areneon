"""Delete the owner's teams, and all that a run with them made, from the machine that played it.

  .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/RUN --list > HOME.json    (at home)
  .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/RUN --home HOME.json
  .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/RUN --home HOME.json --time-is-up

First it ends the run: the watchdog, or what a watchdog that died left of it, and waits until their processes are gone. Then it
deletes the whole `private-data` of this machine, but only after every file there is home, and looks again whether something was
written since. `HOME.json` says what is home: the computer there writes it with `--list` from the files it has received, those of
the run's directory and of the ones beside it that begin with its name, with their paths below `private-data`.

  {"format": "home-files/1", "files": {"runs/RUN/run-config.json": [<bytes>, "<sha256>"]}}

While one is missing nothing is deleted. With `--time-is-up`, for the end of a session that cannot wait, everything is deleted
all the same, the teams first, and the rounds that are not home are named. Another program that has a file there open is never
ended: nothing is deleted then, and with `--time-is-up` the exit code is 3. It prints whole numbers only, one JSON object. It
refuses a machine without the start permit for it, and one that holds a team snapshot or held-out teams, so never the owner's own.

Exit codes: 0 all home and deleted, 1 not all is home and nothing was deleted, 2 a wrong request or a program still uses the
files, 3 something is left or can still be written, 4 deleted, but not all was home.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from hashlib import file_digest
from pathlib import Path
from typing import Any, Final

from areneon_ml.loop import watchdog
from areneon_ml.loop.run_limits import PreflightError
from areneon_ml.private import start_permit
from areneon_ml.private.owner_session import OwnerSessionError, assert_guarded_child
from areneon_ml.private.private_root import PrivateRootError

from scripts import run_status, start_run

FORMAT: Final = "home-files/1"
#: What came from home, or is of no use there. The permit goes last: without it a second try would be refused.
NOT_WANTED: Final = ("training-teams", "tmp", start_permit.NAME)
#: A watchdog that is ended gives its run `GRACE_SECONDS` to clean up; it gets this much more, and is killed then.
MORE_SECONDS, LOOK_SECONDS = 30.0, 0.5
#: How long after the end it looks whether something was written again, and how often it deletes that.
SETTLE_SECONDS, TRIES = 2.0, 3
ROUND: Final = re.compile(r"(?:^|/)generations/g([0-9]{6})/")


def files_of(root: Path) -> Iterator[Path]:
    """Every file and link below `root`; no link is followed."""
    for folder, folders, names in os.walk(root):
        here = Path(folder)
        yield from (here / name for name in names)
        yield from (here / name for name in folders if (here / name).is_symlink())


def at_home(run_dir: Path) -> dict[str, Any]:
    """The list of this run's files here, for the machine that made them."""
    root = start_permit.private_data(run_dir)
    files = {}
    for beside in sorted(run_dir.parent.iterdir()):
        if beside.name != run_dir.name and not beside.name.startswith(f"{run_dir.name}."):
            continue
        # A strength check keeps its looks in a file beside its directory.
        for path in sorted(files_of(beside)) if beside.is_dir() else [beside]:
            name = path.relative_to(root)
            if path.is_symlink() or any(part.startswith(".") for part in name.parts):
                continue
            with path.open("rb") as file:
                files[name.as_posix()] = [
                    path.stat().st_size,
                    file_digest(file, "sha256").hexdigest(),
                ]
    return {"format": FORMAT, "files": files}


def stop_run(run_dir: Path, alive: Callable[[object], bool]) -> None:
    """End the run and wait until its processes are gone. PreflightError: something that is not surely the run's goes on."""
    last = watchdog.last_start(run_dir)
    watch = watchdog.watch_dir(run_dir)
    pid = run_status.read(watch / watchdog.WATCH).get("pid")
    for number in (signal.SIGTERM, signal.SIGKILL):
        # The number can be another run's watchdog by now: this run's own holds the lock.
        if type(pid) is not int or not alive(pid) or not watchdog.held(watch / watchdog.LOCK):
            break
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, number)
        until = time.monotonic() + watchdog.GRACE_SECONDS + MORE_SECONDS
        while alive(pid) and time.monotonic() < until:
            time.sleep(LOOK_SECONDS)
    watchdog.end_the_last(run_dir, last)


def in_use(root: Path) -> int:
    """How many other processes have a file below `root` open, a deleted one too. Those of another user cannot be seen."""
    below = f"{root}{os.sep}"
    found = 0
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or process.name == str(os.getpid()):
            continue
        with contextlib.suppress(OSError):  # it ended, or is another user's
            found += any(_target(link).startswith(below) for link in (process / "fd").iterdir())
    return found


def _target(link: Path) -> str:
    try:
        return str(link.readlink())
    except OSError:  # closed since
        return ""


def read_home(path: Path) -> dict[str, Any]:
    home = start_run.read(path, "the list of the files at home")
    files = home.get("files")
    if home.get("format") != FORMAT or not isinstance(files, dict):
        raise start_run.Refused(f"--home is no {FORMAT} file")
    return files


def missing(root: Path, home: dict[str, Any], *, hashed: bool) -> list[str]:
    """The files that are not at home as they are here. A hidden name is a round being played, or a lock. Without `hashed`
    a file counts by its size, for an end that has no time to read them all."""
    found = []
    for path in files_of(root):
        name = path.relative_to(root)
        if name.parts[0] in NOT_WANTED or any(part.startswith(".") for part in name.parts):
            continue
        at_home = home.get(name.as_posix())
        if (
            path.is_symlink()
            or not isinstance(at_home, list)
            or at_home[:1] != [path.stat().st_size]
        ):
            found.append(name.as_posix())
        elif hashed:
            with path.open("rb") as file:
                if at_home[1:] != [file_digest(file, "sha256").hexdigest()]:
                    found.append(name.as_posix())
    return found


def delete(root: Path) -> None:
    """All below `root`, the teams first and the permit last. What cannot be deleted stays, and is counted by the caller."""
    first = [root / name for name in NOT_WANTED[:-1]]
    rest = [path for path in root.iterdir() if path not in first and path.name != start_permit.NAME]
    for path in [*first, *rest]:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue  # counted as left
    if [path.name for path in root.iterdir()] == [start_permit.NAME]:
        shutil.rmtree(root, ignore_errors=True)


def end(
    run_dir: Path, home_file: Path, *, time_is_up: bool, alive: Callable[[object], bool]
) -> tuple[int, dict[str, Any]]:
    # An earlier try may have deleted the run's directory, and not everything.
    there = next(path for path in (run_dir, *run_dir.parents) if path.exists())
    root = start_permit.private_data(there)
    if start_permit.read(root)["machine"] != start_permit.this_machine():
        raise start_permit.PermitError("other_machine")
    if start_permit.held_out_here(root):
        raise start_permit.PermitError("held_out_here")
    try:
        home = read_home(home_file)
    except start_run.Refused:
        if not time_is_up:
            raise
        home = {}  # nothing is known to be home, and the teams go all the same
    ended = True
    try:
        stop_run(run_dir, alive)
    except PreflightError:
        if not time_is_up:
            raise
        ended = False
    if not time_is_up and in_use(root):
        raise start_run.Refused("a program still has a file of private-data open: end it first")
    before = sum(1 for _ in files_of(root))
    if time_is_up:
        shutil.rmtree(root / NOT_WANTED[0], ignore_errors=True)
    absent = missing(root, home, hashed=not time_is_up)
    rounds = sorted({int(found[1]) for name in absent if (found := ROUND.search(name))})
    numbers = {"missing_files": len(absent), "missing_rounds": rounds}
    if absent and not time_is_up:
        return 1, {**numbers, "deleted": 0, "left": before}
    delete(root)
    # What still runs could write again, also a file that is deleted already.
    for _ in range(TRIES):
        time.sleep(SETTLE_SECONDS)
        if not root.exists():
            break
        delete(root)
    left = sum(1 for _ in files_of(root))
    code = 3 if root.exists() or not ended or in_use(root) else 4 if absent else 0
    return code, {**numbers, "deleted": before - left, "left": left}


def main(
    argv: Sequence[str] | None = None, *, alive: Callable[[object], bool] = run_status.watching
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.end_private_session", allow_abbrev=False
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--home", type=Path, help="which files are home")
    what.add_argument("--list", action="store_true", help="at home: print that list")
    parser.add_argument("--time-is-up", action="store_true", help="delete also what is not home")
    args = parser.parse_args(argv)
    try:
        assert_guarded_child(os.environ)
        if args.list:
            print(json.dumps(at_home(args.run_dir.absolute()), sort_keys=True))
            return 0
        code, numbers = end(
            args.run_dir.absolute(), args.home, time_is_up=args.time_is_up, alive=alive
        )
    except (start_run.Refused, OwnerSessionError, PreflightError, PrivateRootError) as error:
        print(f"end-private-session: {error}", file=sys.stderr)
        return 2
    print(json.dumps(numbers, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
