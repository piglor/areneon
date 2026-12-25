"""How many writers a play unit needs (standard library only).

Finished games are written while the others still play, and each writer has a thread that rebuilds the opponent sheet blocks.
When the writers fall behind, a generation waits for them after its last game. This plays the same games with the numbers of
writers that `config/experiments/writer-count.json` names, and reads the wait and the processor time by the rule in that file,
which was fixed before any run.

It is played and kept as `scripts/two_units.py` plays and keeps its steps, and has the same names for a notebook to call.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts import speed_test as st
from scripts import two_units as tu

FORMAT = "writer-count-result/1"
DECLARATION = "config/experiments/writer-count.json"
#: The step the others are compared with.
FIRST = "writers-2"
BEGIN, END, WEIGHTS = tu.BEGIN, tu.END, tu.WEIGHTS
smoke, clean = tu.smoke, tu.clean


def declaration(root: Path) -> dict[str, Any]:
    return st.read_json(root / DECLARATION)


class Session(tu.Session):
    def run_all(self) -> None:
        """Every step in its order; one without a result does not stop the others."""
        for step in self.declared["order"]:
            self.run(step)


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
        name: done
        for name in session.declared["order"]
        if (done := session.store.load(name)) is not None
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
        "not_measured": [writers(n) for n in session.declared["order"] if n not in steps],
    }


def block(session: tu.Session) -> dict[str, Any]:
    """Everything the notebook prints, from what the results directory holds."""
    return tu.kept_steps(session) | {"format": FORMAT, "writers": reading(session)}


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
    if result["smoke"]:
        lines.append("THIS WAS A SMOKE: its few games say nothing about the number of writers.")
    return "\n".join(lines)
