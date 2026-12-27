"""What the runs on this machine are doing (standard library only; it reads and changes nothing).

  .venv/bin/python -m scripts.run_status [--price 0.69 | --price google-g2-standard-12]

From home: `ssh ubuntu@<address> 'cd areneon && .venv/bin/python -m scripts.run_status'`.

For each run under `.tmp/runs/` that a watchdog has started: whether it plays, why it does not, its last generation, its
hours and the last fault. Below them the hours since the machine started (in a container: since this checkout was made),
and the least they cost: the machine may have been rented earlier. A machine with the sheet experiment also shows how much of its budget is used. Exit code 0: a run plays; 1: none does, so the machine costs money for nothing.
"""

# ruff: noqa: E501  (the lines are read by a person)
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUNS = ".tmp/runs"
#: What the machines we looked at cost, each with the day it was read, and which one is meant by default.
PRICES = ROOT / "config/run-host/prices.json"
PRICE_HELP = "of the machine: USD an hour, or a name in config/run-host/prices.json"
#: The watchdog writes its state every 15 seconds; a check beside it may take some minutes.
SILENT_SECONDS = 900


def read(path: Path) -> dict[str, Any]:
    """A JSON object; empty when it is missing or cannot be read."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def watching(pid: object) -> bool:
    """Whether the process is there and a watchdog."""
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return b"areneon_ml.loop.watchdog" in words


def newest(run: Path) -> int:
    """The last committed generation."""
    names = [p.name[1:] for p in (run / "generations").glob("g[0-9]*")]
    return max((int(name) for name in names if name.isdigit()), default=0)


def ago(seconds: float) -> str:
    hours = max(0.0, seconds / 3600)
    return f"{hours:.1f} h" if hours > 1 else f"{int(hours * 60)} min"


def standing(run: Path, state: dict[str, Any], now: float, alive: Callable[[object], bool]) -> str:
    stop = read(run.with_name(f"{run.name}.watch") / "stop.json")
    silent = now - float(state.get("heartbeat_unix", 0))
    if alive(state.get("pid")):
        if silent > SILENT_SECONDS:
            return f"NOT SURE: the watchdog is there, but has been silent for {ago(silent)}"
        return "RUNNING"
    if stop:
        return f"STOPPED: {stop.get('cause')}, {ago(silent)} ago"
    if state.get("exit_code") == 0:
        return f"FINISHED {ago(silent)} ago"
    return f"NOT RUNNING, and no watchdog is there: last seen {ago(silent)} ago"


def boot_time(host: Path = Path("/")) -> float | None:
    """When the machine started; None in a container, which sees the start of its host."""
    systemd = host / "run/systemd"
    if not (systemd / "system").is_dir() or (systemd / "container").exists():
        return None
    lines = (host / "proc/stat").read_text(encoding="utf-8").splitlines()
    return next((float(line.split()[1]) for line in lines if line.startswith("btime ")), None)


@dataclass(frozen=True)
class Machine:
    """Since when this machine costs money, as far as it can tell."""

    #: The time the checkout was made: the same after a reboot, another on another machine.
    id: int
    since: float
    what: str


def machine(root: Path, booted: float | None) -> Machine | None:
    # git writes this file when it makes the checkout, and never again.
    made = root / ".git/description"
    if not made.exists():
        return None
    setup = made.stat().st_mtime
    if booted is not None and booted < setup:
        return Machine(int(setup), booted, "the machine started")
    return Machine(int(setup), setup, "the setup began")


def report(
    root: Path,
    price: float,
    now: float,
    alive: Callable[[object], bool],
    booted: float | None = None,
) -> tuple[list[str], bool]:
    """The lines, and whether a run plays."""
    lines: list[str] = []
    plays = False
    for folder in sorted((root / RUNS).glob("*.watch")):
        run = folder.with_name(folder.name.removesuffix(".watch"))
        state = read(folder / "watch.json")
        found = standing(run, state, now, alive)
        plays = plays or found == "RUNNING"
        hours = float(state.get("used_seconds", 0)) / 3600
        lines.append(f"{run.name}: {found}")
        lines.append(f"  generation {newest(run)}, {hours:.1f} h used")
        if found.startswith("STOPPED: max_hours"):
            lines.append("  it cannot go on: its hours are used up")
        elif found.startswith("STOPPED") and state.get("go_on"):
            lines.append("  to accept the stop and go on, once its cause is dealt with:")
            lines.append(f"  {state['go_on']}")
        tries = state.get("tries", {})
        if found == "RUNNING" and tries.get("count", 0) > 1:
            lines.append(f"  try {tries['count']} of the next generation")
        if fault := state.get("last_fault"):
            when = ago(now - float(fault["unix"]))
            lines.append(
                f"  last fault {when} ago, in generation {fault['generation']}: exit code {fault['code']}: {fault['said']}"
            )
        if refused := state.get("refused_games"):
            lines.append(
                f"  ALERT: games with a wrong list from the native engine: {refused['wrong_list']} in the whole run (Showdown played them), {refused['wrong_list_since_accepted']} of them since the last accepted stop for this; with a refused choice from its own list: {refused['refused_choice']} in the whole run (left out). Their records are in refused-games/ of the generations"
            )
        if why := state.get("push_silent"):
            lines.append(f"  no push takes its results away: {why}")
    if not lines:
        lines.append("no run was started here")
    if (here := machine(root, booted)) is not None:
        hours = (now - here.since) / 3600
        lines.append(
            f"machine: {hours:.1f} h since {here.what}, so at least {hours * price:.2f} USD at {price:g} an hour"
        )
    # Here, and not above: that module reads the runs with this one.
    from scripts import run_budget  # noqa: PLC0415

    lines += run_budget.lines(root, now, booted)
    if not plays:
        lines.append("NOTHING PLAYS HERE. The machine costs money until you destroy it.")
    return lines, plays


def price(text: str) -> float:
    """USD an hour: a number, or the name of a machine in `config/run-host/prices.json`; empty for its default."""
    known = json.loads(PRICES.read_text(encoding="utf-8"))
    machines = known["machines"]
    found = machines.get(text or known["default"])
    try:
        value = float(text if found is None else found["usd_per_hour"])
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"a number above 0, or one of {', '.join(machines)}")
    return value


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.run_status", allow_abbrev=False)
    parser.add_argument("--price", type=price, default="", help=PRICE_HELP)
    args = parser.parse_args(argv)
    lines, plays = report(root, args.price, time.time(), watching, boot_time())
    print("\n".join(lines))
    return 0 if plays else 1


if __name__ == "__main__":
    sys.exit(main())
