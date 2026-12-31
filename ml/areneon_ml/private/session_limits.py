"""What the owner has said yes to when an agent starts the rented sessions of a run.

An agent may write a start permit (``start_permit.py``) only with the word ``rented_session`` in the
owner's permission, and only with all of these limits: the kind of card, the last round, the number
of sessions, a latest end and the most units for all of them together. The first permit records them
in ``private-data/agent-sessions/RUN.json`` of this checkout, wherever the permit is written. Every
later one has to name the same limits, and counts against them: its session, its end and the most
its session may cost.

One session at a time, and a fault ends the row: a further permit is asked for with
``--last-ended-well``, which says that the last session ended well and its team files are deleted on
that machine. After anything else the owner has to look. Their next yes begins new limits with
``--new-yes``; the old ones stay in the record. Limits that are recorded already are no new yes:
they would only set the counts back.

The permit carries the card and the last round to the machine. There it counts only on such a card,
and neither the watchdog's start nor the loop takes a later round.

A record of what an agent was told, and accident prevention: no program can see the owner's yes, or
that a machine is gone.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import stat
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final

from areneon_contracts.contracts import jcs

from areneon_ml.private.private_root import assert_private_root, write_private_file

FORMAT: Final = "agent-sessions/1"
FOLDER: Final = "agent-sessions"
#: The kinds of card a session may be allowed for, by a pattern for the name the driver gives.
CARDS: Final[dict[str, str]] = {"L4": r"\bL4\b", "G4": r"\bRTX PRO 6000\b"}
MOST_SESSIONS: Final = 10
MOST_DAYS: Final = 7
#: Units are kept as thousandths.
MILLI: Final = 1000
_OPTIONS: Final = ("gpu", "last_round", "sessions", "latest", "most_units", "session_units")
_RUN_KEY: Final = re.compile(r"[a-z0-9][a-z0-9.-]*")


class LimitsError(ValueError):
    """What is wrong with the limits, or what they do not allow any more. It names no team."""


@dataclass(frozen=True)
class Limits:
    gpu: str
    last_round: int
    sessions: int
    latest_unix: int
    most_units_milli: int


@dataclass(frozen=True)
class Asked:
    """The limits a permit is asked for with, and what is said of this session and the last one."""

    limits: Limits
    session_units_milli: int
    new_yes: bool
    last_ended_well: bool


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(
        "the limits of the owner's yes", "an agent has to give the first six; the owner need not"
    )
    group.add_argument("--gpu", choices=sorted(CARDS), help="the kind of card")
    group.add_argument("--last-round", type=int, help="the last round that is played")
    group.add_argument("--sessions", type=int, help="how many sessions, all together")
    group.add_argument("--latest", help='the latest end, as "YYYY-MM-DD HH:MM" of this computer')
    group.add_argument("--most-units", help="the most units for all sessions together")
    group.add_argument("--session-units", help="the most units for this session")
    group.add_argument(
        "--last-ended-well",
        action="store_true",
        help="the last session ended well, and its team files are deleted on that machine",
    )
    group.add_argument(
        "--new-yes", action="store_true", help="the owner said yes again, to these new limits"
    )


def _milli(text: str, name: str) -> int:
    try:
        value = Decimal(text) * MILLI
        whole = int(value)
    except (InvalidOperation, ValueError, OverflowError):
        raise LimitsError(f"{name} is a number of units") from None
    if whole < 1 or whole != value:
        raise LimitsError(f"{name} is above 0, with at most three decimals")
    return whole


def asked(args: argparse.Namespace, now: float) -> Asked | None:
    """The limits on the command line; None when none is there. Some of them are not enough."""
    missing = [f"--{name.replace('_', '-')}" for name in _OPTIONS if getattr(args, name) is None]
    if len(missing) == len(_OPTIONS) and not (args.new_yes or args.last_ended_well):
        return None
    if missing:
        raise LimitsError(f"the limits of the owner's yes are not complete: {', '.join(missing)}")
    if args.last_round < 1:
        raise LimitsError("--last-round is a round, from 1")
    if not 1 <= args.sessions <= MOST_SESSIONS:
        raise LimitsError(f"--sessions is from 1 to {MOST_SESSIONS}")
    try:
        latest = int(datetime.strptime(args.latest, "%Y-%m-%d %H:%M").timestamp())
    except ValueError:
        raise LimitsError('--latest is a day and a time, as "2027-01-31 18:00"') from None
    if not now < latest <= now + MOST_DAYS * 86400:
        raise LimitsError(f"--latest is in the next {MOST_DAYS} days")
    most = _milli(args.most_units, "--most-units")
    limits = Limits(args.gpu, args.last_round, args.sessions, latest, most)
    this = _milli(args.session_units, "--session-units")
    return Asked(limits, this, args.new_yes, args.last_ended_well)


@contextmanager
def _alone(folder: Path) -> Iterator[None]:
    """One permit at a time: two at once would both see room for the last session."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _read(path: Path, run_key: str) -> dict[str, Any]:
    if not os.path.lexists(path):
        return {"format": FORMAT, "run_key": run_key, "yes": []}
    try:
        # Not through a link, and not waiting for a writer.
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
            mode = os.fstat(file.fileno()).st_mode
            record = json.loads(file.read())
        good = stat.S_ISREG(mode) and not mode & 0o077
        good = good and record["format"] == FORMAT and record["run_key"] == run_key
        for yes in record["yes"]:
            Limits(**yes["limits"])
            sum(one["units_milli"] for one in yes["sessions"])
    except (OSError, ValueError, KeyError, TypeError):
        good = False
    if not good:
        raise LimitsError("the record of the sessions agents started cannot be read")
    return dict(record)


def count(root: Path, permit: Mapping[str, Any], want: Asked, *, now: float) -> None:
    """Record the session of this permit under ``root`` (the checkout's ``private-data``), or raise
    `LimitsError`."""
    run_key = str(permit["run_key"])
    if _RUN_KEY.fullmatch(run_key) is None:
        raise LimitsError("the run's key is no plain name")
    folder = root / FOLDER
    folder.mkdir(mode=0o700, exist_ok=True)
    assert_private_root(folder)
    limits = asdict(want.limits)
    with _alone(folder):
        path = folder / f"{run_key}.json"
        record = _read(path, run_key)
        if want.new_yes and any(yes["limits"] == limits for yes in record["yes"]):
            raise LimitsError(
                "these limits are recorded already: only after a new yes of the owner give"
                " --new-yes, with the limits of that yes"
            )
        if want.new_yes or not record["yes"]:
            record["yes"].append({"given_unix": int(now), "limits": limits, "sessions": []})
        yes = record["yes"][-1]
        if yes["limits"] != limits:
            raise LimitsError(
                "these are not the limits the owner said yes to before; after another yes of"
                " theirs give --new-yes"
            )
        if yes["sessions"] and not want.last_ended_well:
            raise LimitsError(
                "a further session needs --last-ended-well; after anything else the owner has to"
                " look and say yes again"
            )
        if len(yes["sessions"]) >= want.limits.sessions:
            raise LimitsError("all sessions of the owner's yes were started")
        if permit["ends_unix"] > want.limits.latest_unix:
            raise LimitsError("the permit would end after --latest: give fewer --hours")
        units = sum(one["units_milli"] for one in yes["sessions"]) + want.session_units_milli
        if units > want.limits.most_units_milli:
            raise LimitsError("this session could cost more than is left of --most-units")
        yes["sessions"].append(
            {
                "machine": permit["machine"],
                "made_unix": int(now),
                "ends_unix": permit["ends_unix"],
                "units_milli": want.session_units_milli,
                "last_ended_well": want.last_ended_well,
            }
        )
        new = f".{run_key}.new"
        (folder / new).unlink(missing_ok=True)
        write_private_file(folder, new, jcs(record) + b"\n").replace(path)


def carried(limits: Limits) -> dict[str, Any]:
    """What of them the permit takes to the machine."""
    return {"gpu": limits.gpu, "last_round": limits.last_round}


def is_carried(value: object) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"gpu", "last_round"}
        and isinstance(value["gpu"], str)
        and value["gpu"] in CARDS
        and type(value["last_round"]) is int
    )


def card_names() -> list[str]:
    """The names of this machine's cards; none when the driver does not answer."""
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    try:
        done = subprocess.run(query, capture_output=True, text=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    return done.stdout.splitlines()


def right_card(gpu: str) -> bool:
    names = card_names()
    return bool(names) and all(re.search(CARDS[gpu], name) for name in names)
