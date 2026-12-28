"""Delete the owner's teams, and all that a run with them made, from the machine that played it.

  .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/RUN --home HOME.json
  .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/RUN --home HOME.json --time-is-up

It deletes the whole `private-data` of this machine, but only after every file there is home. `HOME.json` says which are: the
computer at home writes it from the files it has received and checked, with their paths below `private-data`.

  {"format": "home-files/1", "files": {"runs/RUN/run-config.json": [<bytes>, "<sha256>"]}}

While one is missing nothing is deleted. With `--time-is-up`, for the end of a session that cannot wait, everything is deleted
all the same, the teams first, and the rounds that are not home are named. It prints whole numbers only, one JSON object. It
refuses a machine without the start permit for it, and one that holds a team snapshot or held-out teams, so never the owner's own.

Exit codes: 0 all home and deleted, 1 not all is home and nothing was deleted, 2 a wrong request, 3 something could not be
deleted, 4 deleted, but not all was home.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator, Sequence
from hashlib import file_digest
from pathlib import Path
from typing import Any, Final

from areneon_ml.private import start_permit
from areneon_ml.private.owner_session import OwnerSessionError, assert_guarded_child
from areneon_ml.private.private_root import PrivateRootError

from scripts import run_status, start_run

FORMAT: Final = "home-files/1"
#: What came from home, or is of no use there. The permit goes last: without it a second try would be refused.
NOT_WANTED: Final = ("training-teams", "tmp", start_permit.NAME)
ROUND: Final = re.compile(r"(?:^|/)generations/g([0-9]{6})/")


def files_of(root: Path) -> Iterator[Path]:
    """Every file and link below `root`; no link is followed."""
    for folder, folders, names in os.walk(root):
        here = Path(folder)
        yield from (here / name for name in names)
        yield from (here / name for name in folders if (here / name).is_symlink())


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
    watch = run_status.read(run_dir.with_name(f"{run_dir.name}.watch") / "watch.json")
    if not time_is_up and alive(watch.get("pid")):
        raise start_run.Refused("the run still plays: stop it first")
    try:
        home = read_home(home_file)
    except start_run.Refused:
        if not time_is_up:
            raise
        home = {}  # nothing is known to be home, and the teams go all the same
    before = sum(1 for _ in files_of(root))
    if time_is_up:
        shutil.rmtree(root / NOT_WANTED[0], ignore_errors=True)
    absent = missing(root, home, hashed=not time_is_up)
    rounds = sorted({int(found[1]) for name in absent if (found := ROUND.search(name))})
    numbers = {"missing_files": len(absent), "missing_rounds": rounds}
    if absent and not time_is_up:
        return 1, {**numbers, "deleted": 0, "left": before}
    delete(root)
    left = sum(1 for _ in files_of(root))
    code = 3 if left or root.exists() else 4 if absent else 0
    return code, {**numbers, "deleted": before - left, "left": left}


def main(
    argv: Sequence[str] | None = None, *, alive: Callable[[object], bool] = run_status.watching
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.end_private_session", allow_abbrev=False
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--home", type=Path, required=True, help="which files are home")
    parser.add_argument("--time-is-up", action="store_true", help="delete also what is not home")
    args = parser.parse_args(argv)
    try:
        assert_guarded_child(os.environ)
        code, numbers = end(
            args.run_dir.absolute(), args.home, time_is_up=args.time_is_up, alive=alive
        )
    except (start_run.Refused, OwnerSessionError, PrivateRootError) as error:
        print(f"end-private-session: {error}", file=sys.stderr)
        return 2
    print(json.dumps(numbers, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
