"""The money and the hours of a whole experiment: all its runs, and all the hours of its machines (standard library only).

`config/experiments/sheet-experiment-budget.json` holds what the owner set. `scripts.sheet_experiment write` copies it into
the experiment's declaration, and `scripts/start_run.py` asks here before it starts one of the runs:

* The hours count by the clock from the moment this machine was set up, or started, when that was earlier. Setup, pauses,
  matches and hours in which nothing plays count too. The hours of the trial's machine come from the trial's result, those
  of further machines from `scripts.sheet_experiment elsewhere --hours H`.
* A run starts only when the hours it may still take fit into what is left. When the machine is dear, the money is used up
  before the hours: then the money counts.
* The experiment's first run plays alone up to the declared generation.
* While a run has an open stop, no other one starts or goes on.

It sees the runs of this machine only. Two machines at the same time do not know of each other: all runs of the experiment
are played on one machine, or on one after the other.

It can end no rental. Only the owner can, by deleting the machine.
"""

# ruff: noqa: E501, PLR0913, PLR0917  (rule messages read better unwrapped)
from __future__ import annotations

import json
import math
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts import run_status

BUDGET = "config/experiments/sheet-experiment-budget.json"
DECLARATION = ".tmp/sheet-experiment/declaration.json"
#: The hours of all machines before this one, written by hand: nothing here can know them.
ELSEWHERE = ".tmp/sheet-experiment/hours-elsewhere.json"
#: What the watchdog reads, to say when the budget is nearly used.
ENV = "ARENEON_BUDGET"


class OverBudget(Exception):
    """Why a run of the experiment may not start now; the message states the rule."""


@dataclass(frozen=True)
class Standing:
    """The budget and what is used of it."""

    allowed: float
    before: float
    since: float
    price: float
    warn_permille: int

    def used(self, now: float) -> float:
        return self.before + (now - self.since) / 3600

    def text(self, now: float) -> str:
        used = self.used(now)
        share = int(used * 100 / self.allowed)
        said = f"budget: {used:.1f} of {self.allowed:.1f} h used ({share}%), about {used * self.price:.0f} USD"
        return f"WARNING: {said}" if used * 1000 >= self.allowed * self.warn_permille else said


def read_budget(root: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((root / BUDGET).read_text(encoding="utf-8"))
    return found


def write_elsewhere(root: Path, hours: float) -> None:
    (root / ELSEWHERE).parent.mkdir(parents=True, exist_ok=True)
    (root / ELSEWHERE).write_text(json.dumps({"hours": hours}) + "\n", encoding="utf-8")


def _elsewhere(root: Path) -> float | None:
    """The hours written down for the other machines; None when nobody wrote any."""
    path = root / ELSEWHERE
    if not path.exists():
        return None
    try:
        hours = float(run_status.read(path)["hours"])
    except (KeyError, TypeError, ValueError):
        hours = math.nan
    if not 0 <= hours < math.inf:
        raise OverBudget(f"the hours of the other machines cannot be read ({ELSEWHERE})")
    return hours


def standing(root: Path, declared: Mapping[str, Any], booted: float | None) -> Standing:
    """What the experiment may use, and what it used on other machines and since when it uses this one."""
    budget = declared.get("budget")
    if not isinstance(budget, dict):
        raise OverBudget("the declaration names no budget: write the experiment's files again")
    here = run_status.machine(root, booted)
    if here is None:
        raise OverBudget("nothing says since when this machine is rented: set it up again")
    trial = budget["trial_machine"]
    before = _elsewhere(root)
    if before is None:
        before = 0.0 if trial["id"] == here.id else float(trial["hours"])
    price = budget["price"]
    # What the trial's machine cost more for each hour (or less) than this one does.
    more = float(trial["hours"]) * (float(trial.get("price", price)) - price)
    allowed = min(float(budget["hours"]), (budget["usd"] - more) / price)
    return Standing(allowed, before, here.since, price, budget["warn_permille"])


def _came_from_elsewhere(root: Path, declared: Mapping[str, Any]) -> str | None:
    """A run that was pulled from the bucket and has not been started here yet."""
    for key in declared["run_config_hashes"]:
        state = root / run_status.RUNS / f"{key}.watch/watch.json"
        if state.exists() and "started" not in run_status.read(state):
            return str(key)
    return None


def _alone(declared: Mapping[str, Any], key: str, runs: Path) -> None:
    for other in declared["run_config_hashes"]:
        watch = runs / f"{other}.watch"
        if other != key and (watch / "stop.json").exists():
            number = len(list(watch.glob("accepted-stop-*.json"))) + 1
            raise OverBudget(
                f"{other} has an open stop. Read its cause, and deal with it before another run plays. This accepts it and starts nothing: "
                f".venv/bin/python -m scripts.start_run --accept-stop {number} --run-dir {shlex.quote(str(runs / other))}"
            )
    first, alone = declared["order"]["first"], declared["order"]["alone_up_to"]
    # A run with generations began when the first allowed it, perhaps on another machine.
    if key == first or run_status.newest(runs / key) > 0:
        return
    if run_status.newest(runs / first) < alone:
        raise OverBudget(
            f"{first} plays alone up to generation {alone}: start no other run before. If it was played on another machine, pull it here first"
        )


def check_start(
    root: Path,
    declared: Mapping[str, Any],
    key: str,
    limits: Path,
    run_dir: Path,
    now: float,
    booted: float | None,
) -> tuple[str, str]:
    """What to print at this start, and what the watchdog is given; a start that does not fit is refused."""
    stand = standing(root, declared, booted)
    if (other := _came_from_elsewhere(root, declared)) and _elsewhere(root) is None:
        raise OverBudget(
            f"{other} came from another machine: write down the hours of all machines before this one, the trial's too, with `.venv/bin/python -m scripts.sheet_experiment elsewhere --hours H`"
        )
    _alone(declared, key, run_dir.parent)
    most = declared["max_hours"][key]
    if run_status.read(limits) != declared["limits"][key]:
        raise OverBudget("--limits is not the limits file that was written with the declaration")
    state = run_status.read(run_dir.with_name(f"{run_dir.name}.watch") / "watch.json")
    needs = max(0.0, most - float(state.get("used_seconds", 0)) / 3600)
    if run_status.newest(run_dir) >= declared["generations"]:
        needs = 0.0
    left = stand.allowed - stand.used(now)
    # A finished run plays nothing; a service may ask for it at every start of the machine.
    if needs > 0 and needs > left + 1e-6:
        raise OverBudget(
            f"the run may take {needs:.1f} h more, and {max(0.0, left):.1f} of {stand.allowed:.1f} h are left for the whole experiment. Ask the owner: more is a new decision"
        )
    words = {
        "before_hours": stand.before,
        "hours": stand.allowed,
        "price": stand.price,
        "since_unix": int(stand.since),
        "warn_permille": stand.warn_permille,
    }
    said = f"{stand.text(now)}. This run may take at most {needs:.1f} h more; {max(0.0, left - needs):.1f} h are then left for everything else"
    return said, json.dumps(words, sort_keys=True)


def lines(root: Path, now: float, booted: float | None) -> list[str]:
    """For `scripts/run_status.py`: what is used, when this machine has an experiment with a budget."""
    if not (root / DECLARATION).exists():
        return []
    try:
        return [standing(root, run_status.read(root / DECLARATION), booted).text(now)]
    except OverBudget as exc:
        return [f"budget: not known: {exc}"]
