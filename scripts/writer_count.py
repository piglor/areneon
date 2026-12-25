"""How many writers a play unit needs (standard library only).

Finished games are written while the others still play, and each writer has a thread that rebuilds the opponent sheet blocks.
When the writers fall behind, a generation waits for them after its last game. This plays the same games with the numbers of
writers that `config/experiments/writer-count.json` names, and reads the wait and the processor time by the rule in that file,
which was fixed before any run. Last it plays a generation of twice the games with the number that was taken, to see what a
decision costs in a larger generation.

It is played and kept as `scripts/two_units.py` plays and keeps its steps, and has the same names for a notebook to call.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from scripts import speed_test as st
from scripts import two_units as tu

FORMAT = "writer-count-result/1"
DECLARATION = "config/experiments/writer-count.json"
#: The step the others are compared with.
FIRST = "writers-2"
#: The step with twice the games.
LARGER = "larger"
BEGIN, END, WEIGHTS = tu.BEGIN, tu.END, tu.WEIGHTS
smoke, clean = tu.smoke, tu.clean


def declaration(root: Path) -> dict[str, Any]:
    return st.read_json(root / DECLARATION)


class Session(tu.Session):
    def run_all(self) -> None:
        """Every step in its order; one without a result does not stop the others."""
        for step in self.declared["order"]:
            if step == LARGER and self.store.load(FIRST) is None:
                print(f"{step}: left out, there is nothing to compare it with")
                continue
            self.run(step)

    def units(self, step: str) -> list[tu.Unit]:
        """The larger generation plays with the number of writers that was taken, or with the first one."""
        units = super().units(step)
        if step == LARGER:
            found = reading(self)
            taken = f"writers-{found['taken']}" if found and found["taken"] else FIRST
            [asked] = self.declared["steps"][taken]["units"]
            units = [replace(unit, profile=asked["profile"]) for unit in units]
        return units


def numbers(session: tu.Session) -> list[str]:
    """The steps that differ in the number of writers."""
    return [name for name in session.declared["order"] if name != LARGER]


def writers(step: str) -> int:
    return int(step.rsplit("-", 1)[1])


def problems(units: Mapping[str, Mapping[str, Any]], lost_lines: int) -> list[str]:
    """Why nothing may be decided from these runs."""
    out = []
    played = [unit["episodes"] for unit in units.values()]
    whole = all(
        len(found) >= u["games"] for u in units.values() for found in u["episodes"].values()
    )
    if any(games != played[0] for games in played) or not whole:
        out.append("the runs did not leave the same games")
    if not all(unit["check"]["passed"] is True for unit in units.values()):
        out.append("a service's own check did not pass")
    if len({unit["check"]["environment"] for unit in units.values()}) != 1:
        out.append("the services did not run in the same environment")
    waits = [(u["writing_after_the_games"], u["episodes"]) for u in units.values()]
    if lost_lines or any(len(found) != len(generations) for found, generations in waits):
        out.append("lines of the phase log were lost")
    return out


def reading(session: tu.Session) -> dict[str, Any] | None:
    """Each number of writers against the first, and what the rule says; None without the first and one more."""
    rule = session.declared["rule"]
    steps = {
        name: done for name in numbers(session) if (done := session.store.load(name)) is not None
    }
    if FIRST not in steps or len(steps) == 1:
        return None
    units = {name: done["units"][0] for name, done in steps.items()}
    first, rows, helps = units[FIRST], {}, []
    for name in sorted(units, key=writers):
        unit = units[name]
        waits = unit["writing_after_the_games"]
        pairs = zip(first["writing_after_the_games"], waits, strict=False)
        saved = [before - now for before, now in pairs]
        rows[name] = {
            "writers": writers(name),
            "wait_seconds": waits,
            "generation_seconds": round(unit["wall_ms"] / 1000, 1),
            "cpu_seconds": round(unit["cpu_ms"] / 1000, 1),
            "added_cpu_permille": round(1000 * (unit["cpu_ms"] / first["cpu_ms"] - 1)),
        }
        enough = min(saved, default=0) >= rule["least_saved_seconds"]
        if enough and unit["wall_ms"] < first["wall_ms"]:
            helps.append((name, statistics.fmean(waits)))
    wrong = problems(units, sum(done["bad_phase_lines"] for done in steps.values()))
    taken = None
    if helps:
        shortest = min(wait for _, wait in helps)
        # `helps` goes from few writers to many
        taken = next(name for name, wait in helps if wait <= shortest + rule["close_seconds"])
    if wrong:
        taken, answer = None, "Not decided: " + "; ".join(wrong) + "."
    elif taken is None:
        answer = rule["readings"]["none"]
    else:
        dear = rows[taken]["added_cpu_permille"] > rule["most_added_cpu_permille"]
        answer = rule["readings"]["dear" if dear else "cheap"]
    return {
        "settings": rows,
        "taken": writers(taken) if taken else None,
        "reading": answer,
        "not_measured": [writers(n) for n in numbers(session) if n not in steps],
    }


def larger(session: tu.Session) -> dict[str, Any] | None:
    """What each further decision costs from the usual to the larger generation, at the same settings; None without both.

    The checks with a smallest size are taken off both times, as for the seconds that do not shrink."""
    done = session.store.load(LARGER)
    if done is None:
        return None
    [big] = done["units"]
    alike = (session.store.load(name) for name in numbers(session))
    pairs = [
        (step, unit)
        for step in alike
        if step
        for unit in step["units"]
        if unit["settings"] == big["settings"]
    ]
    if not pairs:
        return None
    [(step, usual)] = pairs
    more = big["decisions"] - usual["decisions"]
    noise = session.declared["larger"]["noise_permille"] / 1000
    each = (tu.left_over_seconds(big) - tu.left_over_seconds(usual)) / more
    half = tu.Z95 * noise * math.hypot(big["wall_ms"], usual["wall_ms"]) / 1000 / more
    waits = big["writing_after_the_games"]
    lost = step["bad_phase_lines"] + done["bad_phase_lines"]
    checked = all(unit["check"]["passed"] is True for unit in (usual, big))
    one_environment = usual["check"]["environment"] == big["check"]["environment"]
    whole = all(len(found) >= big["games"] for found in big["episodes"].values())
    sound = (
        checked and one_environment and whole and not lost and len(waits) == len(big["episodes"])
    )
    behind = sound and waits[-1] >= session.declared["larger"]["writers_wait_seconds"]
    return {
        "settings": big["settings"],
        "games": [usual["games"], big["games"]],
        "generation_seconds": [round(unit["wall_ms"] / 1000, 1) for unit in (usual, big)],
        "ms_per_further_decision": [round(1000 * x, 2) for x in (each - half, each, each + half)],
        "wait_seconds": waits,
        "limited_by": ("the writers" if behind else "the games") if sound else None,
    }


def block(session: tu.Session) -> dict[str, Any]:
    """Everything the notebook prints, from what the results directory holds."""
    return tu.kept_steps(session) | {
        "format": FORMAT,
        "writers": reading(session),
        "larger": larger(session),
    }


def headline(result: Mapping[str, Any]) -> str:
    """The answer in plain lines."""
    found, lines = result["writers"], ["WRITERS OF FINISHED GAMES:"]
    if found is None:
        lines.append("   not measured: 2 writers and one more number are needed.")
    else:
        for row in found["settings"].values():
            waits = " and ".join(f"{seconds:g}" for seconds in row["wait_seconds"])
            lines.append(
                f"   {row['writers']} writers: {waits} s of waiting after the last game (cold and warm generation); warm "
                f"generation {row['generation_seconds']:g} s, processor time {row['added_cpu_permille'] / 10:+g}%."
            )
        if found["taken"] is not None:
            lines.append(f"   Taken by the rule: {found['taken']} writers.")
        lines.append(f"   {found['reading']}")
        if found["not_measured"]:
            lines.append(f"   Without a result: {', '.join(map(str, found['not_measured']))}.")
    if (big := result["larger"]) is not None:
        low, each, high = big["ms_per_further_decision"]
        limit = big["limited_by"]
        lines.append(
            f"A GENERATION OF {big['games'][1]} GAMES, settings {big['settings']}: {big['generation_seconds'][1]:g} s, "
            f"{each:g} ms for each decision more than with {big['games'][0]} games ({low:g} to {high:g}, with an assumed noise of 2%)."
        )
        lines.append(
            f"   Its length was set by {limit}." if limit else "   Not sound: do not use it."
        )
    if result["smoke"]:
        lines.append("THIS WAS A SMOKE: its few games say nothing about the number of writers.")
    return "\n".join(lines)
