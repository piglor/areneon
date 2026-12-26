"""The money and the hours of a whole experiment: all its runs, and all the hours of its machines (standard library only).

What the owner set is private and stands in no file of the repository. It is read from `.tmp/ops/e1-budget.json`, which git
ignores and which is copied to a rented machine by hand. Without a sound one nothing is judged and no run of the experiment
starts. Its fields: `format` (`experiment-budget/1`), `usd` and `hours` (the most for everything), `ask_above_usd` (above it the owner is asked
again), `warn_permille`, `games`, `generations` and `seeds` (the declared size), and a `note` with a random text of 32
characters or more: without it the amounts could be guessed from the file's hash.
Records hold that hash, and messages say which share is used, never an amount. Hours beside shares still allow an estimate:
do not publish the watchdog's log or what a start and `scripts/run_status.py` print.

`scripts.sheet_experiment write` puts the hash into the experiment's declaration, and `scripts/start_run.py` asks here before
it starts one of the runs:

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

import hashlib
import json
import math
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts import run_status

BUDGET = ".tmp/ops/e1-budget.json"
FORMAT = "experiment-budget/1"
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
    warn_permille: int

    def used(self, now: float) -> float:
        return self.before + (now - self.since) / 3600

    def text(self, now: float) -> str:
        used = self.used(now)
        said = f"budget: {int(used * 100 / self.allowed)}% used"
        return f"WARNING: {said}" if used * 1000 >= self.allowed * self.warn_permille else said


@dataclass(frozen=True)
class Budget:
    """The owner's limits for the whole experiment, and the hash of the file they are from."""

    usd: float
    hours: float
    ask_above_usd: float
    warn_permille: int
    games: int
    generations: int
    seeds: int
    hash: str


AMOUNTS = ("usd", "hours", "ask_above_usd")
#: The least characters of the note.
NOTE = 32
COUNTS = ("warn_permille", "games", "generations", "seeds")


def read_budget(root: Path) -> Budget:
    """The owner's limits; a refusal states the rule and never a value."""
    path = root / BUDGET
    if not path.is_file():
        raise OverBudget(
            f"{BUDGET} is not here. The experiment's limits are a private file of the owner: copy it to this machine by hand"
        )
    wrong = OverBudget(f"{BUDGET} is not an {FORMAT} file")
    data = path.read_bytes()
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        raise wrong from None
    if not isinstance(value, dict) or value.get("format") != FORMAT:
        raise wrong
    if set(value) != {"format", "note", *AMOUNTS, *COUNTS}:
        raise wrong
    if not isinstance(value["note"], str) or len(value["note"]) < NOTE:
        raise wrong
    kinds = {name: (int, float) for name in AMOUNTS} | {name: (int,) for name in COUNTS}
    for name, kind in kinds.items():
        if type(value[name]) not in kind or not 0 < value[name] < math.inf:
            raise wrong
    if value["ask_above_usd"] > value["usd"] or value["warn_permille"] > 1000:  # noqa: PLR2004
        raise wrong
    return Budget(**{name: value[name] for name in kinds}, hash=hashlib.sha256(data).hexdigest())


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
    limits = read_budget(root)
    if limits.hash != budget.get("limits_hash"):
        raise OverBudget(
            f"{BUDGET} holds other limits, not the ones the declaration was written with"
        )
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
    allowed = min(float(limits.hours), (limits.usd - more) / price)
    return Standing(allowed, before, here.since, limits.warn_permille)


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
            f"the run may take {needs:.1f} h more, which is more than is left of the experiment's budget. Ask the owner: more is a new decision"
        )
    words = {
        "before_hours": stand.before,
        "hours": stand.allowed,
        "since_unix": int(stand.since),
        "warn_permille": stand.warn_permille,
    }
    said = f"{stand.text(now)}. This run may take at most {needs:.1f} h more, and that fits"
    return said, json.dumps(words, sort_keys=True)


def lines(root: Path, now: float, booted: float | None) -> list[str]:
    """For `scripts/run_status.py`: what is used, when this machine has an experiment with a budget."""
    if not (root / DECLARATION).exists():
        return []
    try:
        return [standing(root, run_status.read(root / DECLARATION), booted).text(now)]
    except OverBudget as exc:
        return [f"budget: not known: {exc}"]
