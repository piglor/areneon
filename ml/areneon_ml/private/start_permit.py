"""The owner's yes to one session of a run with their teams, on a machine without their terminal.

``python -m areneon_ml.private.start_permit`` asks for the owner's own terminal, like every command
of that kind (``owner_session.py``), and writes a small file. An agent may write one only with the
owner's permission for rented sessions, and only within the limits of their yes to this run
(``session_limits.py``). It names one run by its key and its
config's hash, the training teams file by its hash, one start of one machine, and the time it ends,
``MAX_HOURS`` later at most. On that machine the file lies in ``private-data/start-permit.json``;
there :func:`assert_owner_start` takes it in place of a terminal. For an agent that works on that
machine itself it counts for nothing: an agent starts a run only with the owner's own permission
for agents (``agent_permission.py``).

The permit counts for a production run alone: one whose key and share of real teams a declaration in
``config/production/`` states. And it counts only where no held-out team can be: not beside a team
snapshot, the owner's or a public one. The owner's own terminal at home needs no permit, so neither
rule touches it.

After a stop on a limit a run goes on only when the owner has accepted that stop: a permit may name
one stop by its number. Accident prevention, as the session guard is: a program that writes the file
itself gets past it. The file holds hashes and numbers, no team.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.private import agent_permission, session_limits
from areneon_ml.private.agent_permission import OWN_TEAMS, RENTED_SESSION
from areneon_ml.private.owner_session import (
    OwnerSession,
    OwnerSessionError,
    agent_refusal_code,
    assert_guarded_child,
    assert_owner_session,
)
from areneon_ml.private.private_root import (
    PrivateRootError,
    assert_private_root,
    write_private_file,
)

FORMAT: Final = "start-permit/1"
NAME: Final = "start-permit.json"
MAX_HOURS: Final = 14
#: The watchdog's record of a stop, in ``<run>.watch`` (``areneon_ml.loop.watchdog``).
STOP: Final = "stop.json"
REPO: Final = Path(__file__).resolve().parents[3]
#: The declarations of production runs (``scripts/production_run.py``).
PRODUCTION: Final = REPO / "config" / "production"
#: Another value after every start of a machine, and on every machine.
BOOT_ID: Final = Path("/proc/sys/kernel/random/boot_id")

REFUSALS: Final[dict[str, str]] = {
    "missing": "no terminal of the owner, and no start permit",
    "unreadable": "the start permit is not a private file of the form this version writes",
    "no_production": "a start permit is for a declared production run with real teams only",
    "held_out_here": "team files that hold held-out teams are on this machine",
    "other_run": "the start permit is for another run or another run config",
    "other_teams": "the start permit is for another training teams file",
    "other_machine": "the start permit is for another machine, or this one was started again",
    "other_card": "the start permit is for another kind of card",
    "past_the_last_round": "the owner's yes ends at an earlier round",
    "expired": "the start permit has ended",
    "stop_not_named": "the start permit does not accept this stop",
}
_KEYS: Final = {
    *("format", "run_key", "run_config_hash", "training_teams_sha256", "machine"),
    *("ends_unix", "accepts_stop"),
}
#: Only in one that was asked for with the limits of the owner's yes.
_LIMITS: Final = "limits"
_MACHINE: Final = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


class PermitError(OwnerSessionError):
    """A refusal with a fixed code and fixed words."""

    def __init__(self, code: str) -> None:
        Exception.__init__(self, f"refusing: {REFUSALS[code]}")
        self.code = code


def private_data(directory: Path) -> Path:
    """The ``private-data`` directory that ``directory`` lies in."""
    parts = assert_private_root(directory).parts
    return Path(*parts[: len(parts) - parts[::-1].index("private-data")])


def this_machine(boot_id: Path = BOOT_ID) -> str:
    return boot_id.read_text(encoding="ascii").strip()


def is_production(raw: Mapping[str, Any]) -> bool:
    """Whether a committed declaration names this run and its share of real teams."""
    share = 0
    for name in ("private_pool", "public_teams"):
        part = raw.get(name)
        share += part.get("share_permille", 0) if isinstance(part, dict) else 0
    for path in sorted(PRODUCTION.glob("*.json")):
        declared = json.loads(path.read_text(encoding="utf-8"))
        teams = declared.get("teams")
        if declared.get("run_key") == raw["seeds"]["run_key"] and isinstance(teams, dict):
            return bool(teams.get("real_permille") == share)
    return False


def held_out_here(root: Path, raw: Mapping[str, Any] | None = None) -> bool:
    """Whether what holds held-out teams is here: the owner's team files, a snapshot of theirs or
    the salt that belongs to one, or the public snapshot. ``root`` is the ``private-data``."""
    known = [root / name for name in ("snapshots", "teams", "work", "pool-salt")]
    public = None if raw is None else raw.get("public_teams")
    if isinstance(public, dict):
        known.append(REPO / str(public["path"]))
    if any(path.is_file() or (path.is_dir() and any(path.iterdir())) for path in known):
        return True
    # Under another name too. A run's own games are many, and are no snapshot.
    for _, folders, files in os.walk(root):
        folders[:] = [name for name in folders if name != "generations"]
        if any(name == "teams.jsonl" or name.endswith(".parquet") for name in files):
            return True
    return False


def _named(raw: Mapping[str, Any]) -> dict[str, str]:
    return {"run_key": str(raw["seeds"]["run_key"]), "run_config_hash": sha256_hex(jcs(raw))}


def make(  # noqa: PLR0913
    raw: Mapping[str, Any],
    teams: Path,
    machine: str,
    *,
    hours: int = MAX_HOURS,
    accepts_stop: int | None = None,
    limits: session_limits.Limits | None = None,
    now: float,
) -> dict[str, Any]:
    """The permit's content. ``teams`` is hashed and not read as teams."""
    if _MACHINE.fullmatch(machine) is None:
        raise ValueError("--machine is the text of the machine's boot_id")
    if not 0 < hours <= MAX_HOURS:
        raise ValueError(f"--hours is from 1 to {MAX_HOURS}")
    if accepts_stop is not None and accepts_stop < 1:
        raise ValueError("--accept-stop is a stop's number, from 1")
    if raw.get("private_pool") is None:
        raise ValueError("the run config names none of your own teams: it needs no permit")
    if not is_production(raw):
        raise ValueError(REFUSALS["no_production"])
    return {
        "format": FORMAT,
        **_named(raw),
        "training_teams_sha256": sha256_hex(teams.read_bytes()),
        "machine": machine,
        "ends_unix": int(now) + hours * 3600,
        "accepts_stop": accepts_stop,
        **({} if limits is None else {_LIMITS: session_limits.carried(limits)}),
    }


def _me() -> int:
    return os.getuid()


def read(root: Path) -> dict[str, Any]:
    """The permit below ``root``, of whichever run and machine."""
    path = root / NAME
    if not os.path.lexists(path):
        raise PermitError("missing")
    try:
        # Not through a link, and nobody else's: another user could have left it there.
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
            about = os.fstat(file.fileno())
            permit = json.loads(file.read())
    except (OSError, ValueError):
        raise PermitError("unreadable") from None
    if (
        about.st_uid != _me()
        or about.st_mode & 0o077
        or not isinstance(permit, dict)
        or set(permit) - {_LIMITS} != _KEYS
        or (_LIMITS in permit and not session_limits.is_carried(permit[_LIMITS]))
        or permit["format"] != FORMAT
        or type(permit["ends_unix"]) is not int
        or type(permit["accepts_stop"]) not in (int, type(None))
    ):
        raise PermitError("unreadable")
    return permit


def check(
    raw: Mapping[str, Any],
    run_dir: Path,
    *,
    stop: int | None = None,
    last_round: int | None = None,
    now: float | None = None,
) -> None:
    """Raise :class:`PermitError` unless the permit is for this run, the training teams file that
    is here, this machine and now, for ``stop`` when a stop is to be accepted, and as
    far as ``last_round`` when rounds are to be played."""
    root = private_data(run_dir)
    permit = read(root)
    if held_out_here(root, raw):
        raise PermitError("held_out_here")
    left = permit["ends_unix"] - (time.time() if now is None else now)
    if any(permit[name] != value for name, value in _named(raw).items()):
        raise PermitError("other_run")
    if not is_production(raw):
        raise PermitError("no_production")
    teams = teams_sha256(raw, run_dir)
    if teams is None or permit["training_teams_sha256"] != teams:
        raise PermitError("other_teams")
    if permit["machine"] != this_machine():
        raise PermitError("other_machine")
    if _LIMITS in permit and not session_limits.right_card(permit[_LIMITS]["gpu"]):
        raise PermitError("other_card")
    limits = permit.get(_LIMITS)
    if limits is not None and last_round is not None and last_round > limits["last_round"]:
        raise PermitError("past_the_last_round")
    # One that would last longer than any the command writes was not written by it.
    if not 0 < left <= MAX_HOURS * 3600:
        raise PermitError("expired")
    if stop is not None and permit["accepts_stop"] != stop:
        raise PermitError("stop_not_named")


def stopped(run_dir: Path) -> bool:
    """Whether the watchdog has stopped the run and the owner has not accepted that stop yet."""
    places = {run_dir, Path(os.path.realpath(run_dir))}
    return any(os.path.lexists(p.with_name(f"{p.name}.watch") / STOP) for p in places)


def assert_owner_start(
    raw: Mapping[str, Any],
    run_dir: Path,
    session: OwnerSession | None = None,
    *,
    stop: int | None = None,
    last_round: int | None = None,
) -> None:
    """The owner's own terminal, their permit, or an agent they have allowed it. To go on after a
    safety stop is never an agent's decision: while one is open, an agent starts nothing there."""
    owner_only = stop is not None or stopped(run_dir)
    try:
        assert_owner_session(session, accepts=None if owner_only else OWN_TEAMS)
    except OwnerSessionError as error:
        if error.code == "agent_session":
            raise
        try:
            check(raw, run_dir, stop=stop, last_round=last_round)
        except PermitError as refused:
            if refused.code == "missing":
                raise error from None  # nobody meant to use one: say what the guard says
            raise


def assert_permitted(
    raw: Mapping[str, Any], run_dir: Path, env: Mapping[str, str], *, last_round: int
) -> None:
    """The permit alone. A watchdog's run has no terminal, wherever the watchdog was started."""
    assert_guarded_child(env)
    check(raw, run_dir, last_round=last_round)


def teams_sha256(raw: Mapping[str, Any], run_dir: Path) -> str | None:
    """The hash of the training teams file this run would play with; None when there is none."""
    # Here: the loop's package imports this module.
    from areneon_ml.loop.training_teams import DIRECTORY, pool_key  # noqa: PLC0415

    path = private_data(run_dir) / DIRECTORY / f"{pool_key(raw)}.json"
    return sha256_hex(path.read_bytes()) if path.is_file() else None


def main(argv: Sequence[str] | None = None, *, session: OwnerSession | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m areneon_ml.private.start_permit",
        description="Allow one session of a run with your own teams on one machine.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, required=True, help="the run config")
    parser.add_argument("--teams", type=Path, required=True, help="the training teams file")
    parser.add_argument("--machine", required=True, help="the machine's boot_id")
    parser.add_argument("--hours", type=int, default=MAX_HOURS)
    parser.add_argument("--accept-stop", type=int, help="the number of the stop you accept")
    parser.add_argument(
        "--out", type=Path, required=True, help="a new file in a directory below private-data"
    )
    session_limits.add_arguments(parser)
    args = parser.parse_args(argv)
    here, now = session if session is not None else OwnerSession(), time.time()
    try:
        # To go on after a safety stop is the owner's word alone, wherever the run's files lie.
        owner_only = args.accept_stop is not None or stopped(args.config.absolute().parent)
        assert_owner_session(here, accepts=None if owner_only else RENTED_SESSION)
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        root = private_data(args.out.parent.absolute())
        want = session_limits.asked(args, now)
        if agent_refusal_code(here.env) is not None:
            places = (root, agent_permission.PLACE)
            if any(stopped(at / "runs" / str(raw["seeds"]["run_key"])) for at in places):
                raise OwnerSessionError("agent_session")
            if want is None:
                raise ValueError("an agent has to give the limits of the owner's yes (--help)")
        permit = make(
            raw,
            args.teams,
            args.machine,
            hours=args.hours,
            accepts_stop=args.accept_stop,
            limits=None if want is None else want.limits,
            now=now,
        )
        if want is not None:
            if os.path.lexists(args.out):
                raise PrivateRootError("exists")
            # Beside the permission, wherever the permit goes: another --out begins no new count.
            session_limits.count(agent_permission.PLACE, permit, want, now=now)
        write_private_file(args.out.parent.absolute(), args.out.name, jcs(permit) + b"\n")
    except (OwnerSessionError, PrivateRootError) as error:
        return _refused(str(error))
    except (OSError, KeyError, TypeError, AttributeError, UnicodeDecodeError, json.JSONDecodeError):
        return _refused("the run config or the teams file cannot be read")
    except ValueError as error:
        return _refused(str(error))
    print(f"start-permit: this run may start on that machine for {args.hours} hours")
    return 0


def _refused(why: str) -> int:
    print(f"start-permit: {why}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
