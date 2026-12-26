"""Stop a run that `scripts/continue_run.py` started, for good (standard library only).

  .venv/bin/python -m scripts.stop_run --run-key KEY

It ends the run and its results push and stores every finished generation that is not in the bucket yet. Nothing starts
again by itself after that, also not after a restart of the machine. The generation being played is lost. To go on later,
give the one command again. The machine goes on costing money until its owner destroys it.

Exit code 0: stopped, and everything finished is in the bucket, or another machine has the run and nothing here is needed; 1: something failed, the message says whether the run has
stopped; 2: refused.
"""

# ruff: noqa: E501  (messages read better unwrapped)
from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path

from scripts import continue_run as cr
from scripts import run_status

#: The push's exit code on a machine that was replaced.
SUPERSEDED = "3"
RENT = "THE MACHINE STILL COSTS MONEY until its owner destroys it at the provider"


def say(line: str) -> None:
    print(f"stop-run: {line}", file=sys.stderr, flush=True)


def store_the_rest(last: str, run: cr.Run) -> bool:
    """Whether nothing on this machine is needed any more, as far as its results go."""
    try:
        run(["systemctl", "--user", "start", last])  # waits for its end
    except cr.Failed:
        if ended_with(last, run) == SUPERSEDED:
            say("another machine went on with this run. Nothing on this one is needed: destroy it")
            return True
        say(f"BUT NOT EVERYTHING IS IN THE BUCKET: journalctl --user -u {last} -n 20 says why.")
        say("Give the command again once that is dealt with, and keep the machine until then")
        return False
    say("every finished generation is in the bucket")
    return True


def ended_with(unit: str, run: cr.Run) -> str:
    shown = ["systemctl", "--user", "show", "--property=ExecMainStatus", "--value", unit]
    with contextlib.suppress(cr.Failed):
        return run(shown).strip()
    return ""


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = cr.ROOT,
    home: Path | None = None,
    run: cr.Run = cr.shell,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.stop_run", allow_abbrev=False)
    parser.add_argument("--run-key", required=True)
    key = parser.parse_args(argv).run_key
    folder = (Path.home() if home is None else home) / cr.UNITS
    if not cr.RUN_KEY.fullmatch(key):
        say("refused: this is not a run key")
        return 2
    names = [cr.unit_name(what, key) for what in ("run", "push", "evaluations")]
    if not (folder / names[0]).is_file():
        say(
            "refused: no service of this run is here. One started by hand is ended by `kill` with the `pid` of its watch.json"
        )
        return 2
    try:
        run(["systemctl", "--user", "disable", *names])  # first: also a restart of the machine now
        run(["systemctl", "--user", "stop", *names])  # waits until every process has ended
        shown = run(["systemctl", "--user", "show", "--property=ActiveState", "--value", *names])
        if not set(shown.split()) <= {"inactive", "failed"}:
            raise cr.Failed
    except cr.Failed:
        say(
            "THE RUN MAY STILL PLAY. Give the command again; if that does not help, destroy the machine"
        )
        say(RENT)
        return 1
    pid = run_status.read(root / run_status.RUNS / f"{key}.watch" / "watch.json").get("pid")
    if run_status.watching(pid):  # the services are at rest, so somebody started this one by hand
        say(f"THE RUN STILL PLAYS: it was also started by hand. End it with: kill {pid}")
        say("Then give the command again")
        say(RENT)
        return 1
    say("the run and its push have ended, and nothing starts them again")
    last = cr.unit_name("last-push", key)
    stored = store_the_rest(last, run)
    say(RENT)
    return 0 if stored else 1


if __name__ == "__main__":
    raise SystemExit(main())
