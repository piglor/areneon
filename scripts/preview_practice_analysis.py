"""The analysis of the Team Preview practice experiment, fixed before any result (docs/preview-practice-plan.md).

Reads the lines `packages/team-dataset/scripts/preview-practice.ts` writes and applies the decision rule. Standard library only and
no random numbers: the same lines give the same result. It shows no score of an incomplete run.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT = "preview-practice/1"
#: The mix: a choice that did this many points better is e times as likely.
MIX_SCALE_POINTS = 5.0
#: The lower bound a pass needs, in points of win rate.
PASS_POINTS = 2.0
#: A pass also needs fewer fallbacks than this share of the decisions.
PASS_FALLBACK_SHARE = 0.01
#: Above either share the run is invalid.
INVALID_FALLBACK_SHARE = 0.05
#: Failed games: forfeits, and games that could not be played to an end.
INVALID_FAILED_SHARE = 0.005
#: The time goal: this share of the timed decisions within this time.
GOAL_MS = 60_000
GOAL_SHARE = 0.95
#: Also reported for a schedule: the planned hard limit, and the time a real game gives.
LATER_LIMITS_S = (75, 90)
REPORTED_ROUNDS = (4, 8, 12)

Row = dict[str, Any]
Rule = Callable[[Sequence[float]], list[float]]


class Incomplete(Exception):
    """Some games are still to be played: no score is shown."""


# ---- one-sided bounds ----


def t_cdf(x: float, df: int) -> float:
    """Student's t distribution function, by Simpson's rule on its density."""
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    steps = 2000
    h = x / steps
    total: float = sum(
        (1 if k in (0, steps) else 4 if k % 2 else 2) * (1 + (k * h) ** 2 / df) ** (-(df + 1) / 2)
        for k in range(steps + 1)
    )
    return 0.5 + scale * total * h / 3


def t_quantile(p: float, df: int) -> float:
    """The point below which a share `p` (above one half) of Student's t distribution lies."""
    low, high = 0.0, 100.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if t_cdf(middle, df) < p else (low, middle)
    return high


def bounds(gains: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """The mean over the matchups, each half weighed by its size, with its error, one-sided 95% lower bound and 95% interval."""
    n = sum(len(values) for values in gains.values())
    mean = sum(sum(values) for values in gains.values()) / n
    variance = sum(
        (len(v) / n) ** 2 * statistics.variance(v) / len(v) for v in gains.values() if len(v) > 1
    )
    error, df = math.sqrt(variance), max(1, n - len(gains))
    wide = t_quantile(0.975, df) * error
    return {
        "points": round(mean, 3),
        "error": round(error, 3),
        "lower_bound": round(mean - t_quantile(0.95, df) * error, 3),
        "interval_low": round(mean - wide, 3),
        "interval_high": round(mean + wide, 3),
    }


# ---- the rules that turn practice results into a choice ----


def mix(points: Sequence[float]) -> list[float]:
    """Probability proportional to exp(average practice result / 5 points)."""
    best = max(points)
    weights = [math.exp((p - best) / MIX_SCALE_POINTS) for p in points]
    return [w / sum(weights) for w in weights]


def top(points: Sequence[float]) -> list[float]:
    """The best practice result, ties shared evenly."""
    best = max(points)
    return [(p == best) / points.count(best) for p in points]


# ---- a schedule that drops weak choices ----


def follow(
    schedule: Sequence[Mapping[str, int]], practice: Sequence[Sequence[int | None]]
) -> list[list[int | None]]:
    """The rounds as a driver that follows the schedule plays them: None for a choice dropped by then. Before each stage after the
    first, the choices with the most points so far stay in, of two equal ones the earlier."""
    out: list[list[int | None]] = []
    left = list(range(len(practice[0])))
    for stage in schedule:
        if out:
            points = {c: sum(row[c] or 0 for row in out) for c in left}
            left = sorted(left, key=lambda c: (-points[c], c))[: stage["choices"]]
        for row in practice[len(out) : len(out) + stage["rounds"]]:
            if any(row[c] is None for c in left):
                raise ValueError(
                    "a choice that was still in has no result: not what the schedule names"
                )
            out.append([score if c in left else None for c, score in enumerate(row)])
    return out


def averages(practice: Sequence[Sequence[int | None]]) -> dict[int, float]:
    """The average result in points of every choice that played to the last round, over all its rounds."""
    columns = [
        [score for score in column if score is not None] for column in zip(*practice, strict=True)
    ]
    return {
        c: 50 * statistics.fmean(columns[c])
        for c, score in enumerate(practice[-1])
        if score is not None
    }


# ---- reading the lines ----


def read_rows(lines: Iterable[str]) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    for line in lines:
        row = json.loads(line)
        if row["id"] in rows and rows[row["id"]] != row:
            raise ValueError(f"{row['id']} is there twice with different results")
        rows[row["id"]] = row
    return rows


def whole_lines(path: Path) -> list[str]:
    """The lines of the driver's file; one cut short at the end is left out. No file is no line."""
    text = path.read_text() if path.is_file() else ""
    return text[: text.rfind("\n") + 1].splitlines()


def read_whole(path: Path) -> dict[str, Row]:
    return read_rows(whole_lines(path))


def missing(design: Mapping[str, Any], rows: Mapping[str, Row]) -> list[str]:
    """The lines a finished run would still add."""
    games = design["games"]
    out = []
    for m in range(len(design["matchups"])):
        needed = [f"decision-{m}", *(f"scoring-{m}-{s}" for s in range(games["scoring"]))]
        decision = rows.get(f"decision-{m}")
        if decision is None or len(decision["decision"]["opponents"]) >= games["rounds"]:
            needed += [f"practice-{m}-{r}" for r in range(games["rounds"])]
        out += [name for name in needed if name not in rows]
    timed = sum("timing" in row for row in rows.values())
    return out + ["a timed decision"] * (design["timed_decisions"] - timed)


def fell_back(design: Mapping[str, Any], rows: Mapping[str, Row], m: int) -> bool:
    """An opponent could not be drawn for every round, or a practice game failed."""
    rounds = design["games"]["rounds"]
    if len(rows[f"decision-{m}"]["decision"]["opponents"]) < rounds:
        return True
    practice = [rows[f"practice-{m}-{r}"] for r in range(rounds)]
    return any(row["forfeits"] or row["incidents"] for row in practice)


def scoring_rounds(design: Mapping[str, Any], rows: Mapping[str, Row], m: int) -> list[Row]:
    """The matchup's scoring lines, without any that holds a game that could not be played to an end. The whole line goes, so
    the choices and the network's own sampling are still compared on the same seeds."""
    lines = [rows[f"scoring-{m}-{s}"] for s in range(design["games"]["scoring"])]
    return [line for line in lines if not line["incidents"]]


def gains(
    design: Mapping[str, Any],
    rows: Mapping[str, Row],
    rounds: int,
    rule: Rule,
    schedule: Sequence[Mapping[str, int]] | None = None,
) -> dict[str, list[float]]:
    """Per half, each matchup's gain in points: the rule's choice minus the network's own sampling, both on the scoring games.

    `schedule` replays one on lines in which every choice played every round. Lines of a design with a schedule of its own must be
    the games that schedule names, chosen by the practice results alone."""
    # The first stage drops nothing, whatever its number of choices.
    everything = [{"rounds": rounds, "choices": 0}]
    own_schedule = design["games"].get("schedule", everything)
    out: dict[str, list[float]] = {}
    for m, matchup in enumerate(design["matchups"]):
        gain = 0.0  # a decision that falls back plays the network's own choice
        scoring = scoring_rounds(design, rows, m)
        if scoring and not fell_back(design, rows, m):
            practice = [rows[f"practice-{m}-{r}"]["scores"] for r in range(rounds)]
            if schedule is not None:
                practice = follow(schedule, practice)
            elif follow(own_schedule, practice) != practice:
                raise ValueError(f"matchup {m} did not play the games its schedule names")
            points = averages(practice)
            weights = dict(zip(points, rule(list(points.values())), strict=True))
            choices = [
                50 * statistics.fmean(c) for c in zip(*(s["scores"] for s in scoring), strict=True)
            ]
            own = 50 * statistics.fmean(game["score"] for s in scoring for game in s["network"])
            gain = sum(w * choices[c] for c, w in weights.items()) - own
        out.setdefault(matchup["half"], []).append(gain)
    return out


# ---- the parts of the result ----


def verdict(gain: Mapping[str, float], fallback_share: float, failed_share: float) -> str:
    if failed_share > INVALID_FAILED_SHARE or fallback_share > INVALID_FALLBACK_SHARE:
        return "invalid"
    if gain["lower_bound"] >= PASS_POINTS and fallback_share < PASS_FALLBACK_SHARE:
        return "pass"
    return "stop" if gain["lower_bound"] <= 0 else "in between"


def speed(rows: Mapping[str, Row], rounds: int, *, scheduled: bool = False) -> list[dict[str, Any]]:
    """Per machine: how many timed decisions had finished 4, 8, 12 and all rounds within the goal, and the largest number that meets it.
    With a schedule only all rounds count, and the later limits are reported too."""
    machines: dict[tuple[str, int], list[Row]] = {}
    for row in rows.values():
        timing = row.get("timing", {})
        if timing.get("round_ms"):
            machines.setdefault((timing["machine"], timing["processes"]), []).append(timing)
    out = []
    for (machine, processes), timed in sorted(machines.items()):
        ends = {
            k: sorted(max(r["round_ms"][:k]) for r in timed)
            for k in (*(k for k in REPORTED_ROUNDS if k < rounds and not scheduled), rounds)
        }
        within = {k: sum(ms <= GOAL_MS for ms in times) for k, times in ends.items()}
        fitting = [k for k, count in within.items() if count >= GOAL_SHARE * len(timed)]
        out.append(
            {
                "machine": machine,
                "processes": processes,
                "timed_decisions": len(timed),
                "within_60_s_by_rounds": {str(k): count for k, count in within.items()},
                "median_ms_by_rounds": {
                    str(k): times[len(times) // 2] for k, times in ends.items()
                },
                "slowest_ms": ends[rounds][-1],
                "largest_rounds_within_goal": max(fitting, default=0),
            }
            | {
                f"within_{limit}_s": sum(ms <= 1000 * limit for ms in ends[rounds])
                for limit in LATER_LIMITS_S
                if scheduled
            }
        )
    return out


def draws(rows: Mapping[str, Row]) -> dict[str, Any]:
    """How many drawn opponents were refused. Refusing them tilts the belief towards teams that are easy to draw."""
    counts = [
        row["decision"]["draws"] for name, row in rows.items() if name.startswith("decision-")
    ]
    refused: Counter[str] = Counter()
    for count in counts:
        refused.update(count["refused"])
    asked, invalid = sum(c["asked"] for c in counts), sum(c["invalid"] for c in counts)
    return {
        "asked": asked,
        "refused_by_belief": dict(sorted(refused.items())),
        "refused_by_validator": invalid,
        "refused_share": round((refused.total() + invalid) / asked, 5),
        "decisions_with_a_refusal": sum(bool(c["refused"]) or c["invalid"] > 0 for c in counts),
    }


def design_hash(design: Mapping[str, Any]) -> str:
    text = json.dumps(design, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def analyse(design: Mapping[str, Any], lines: Iterable[str]) -> dict[str, Any]:
    """The whole result. Raises `Incomplete` when a game is missing."""
    rows = read_rows(lines)
    if rows.get("design", {}).get("design_sha256") != design_hash(design):
        raise ValueError("the lines are of another design")
    if gap := missing(design, rows):
        raise Incomplete(f"{len(gap)} parts of the run are still to be played: no result is shown")
    rounds, matchups = design["games"]["rounds"], len(design["matchups"])
    games = sum(
        sum(score is not None for score in r.get("scores", ())) + len(r.get("network", ()))
        for r in rows.values()
    )
    scheduled = "schedule" in design["games"]
    forfeits = sum(len(r.get("forfeits", ())) for r in rows.values())
    incidents = Counter(kind for r in rows.values() for kind in r.get("incidents", ()))
    failed = forfeits + incidents.total()
    fallbacks = sum(fell_back(design, rows, m) for m in range(matchups))
    main = gains(design, rows, rounds, mix)
    gain = bounds(main)
    shorter = [k for k in REPORTED_ROUNDS if k < rounds and not scheduled]
    checks = Counter(r["hidden_check"] for name, r in rows.items() if name.startswith("decision-"))
    return {
        "format": FORMAT,
        "design_sha256": design_hash(design),
        "verdict": verdict(gain, fallbacks / matchups, failed / games),
        "gain": gain,
        "gain_by_half": {half: bounds({half: values}) for half, values in main.items()},
        "gain_by_rounds": {str(k): bounds(gains(design, rows, k, mix)) for k in shorter},
        "gain_of_the_top_choice": bounds(gains(design, rows, rounds, top)),
        "games": games,
        "forfeits": forfeits,
        "incidents": dict(sorted(incidents.items())),
        "scoring_rounds_left_out": sum(
            design["games"]["scoring"] - len(scoring_rounds(design, rows, m))
            for m in range(matchups)
        ),
        "decisions": matchups,
        "fallbacks": fallbacks,
        "opponent_draws": draws(rows),
        "hidden_set_check": dict(sorted(checks.items())),
        "speed_of_this_machine_only": speed(rows, rounds, scheduled=scheduled),
        **({"schedule": design["games"]["schedule"]} if scheduled else {}),
        "notes": [
            "The guessed sets come from the prior that matches our team generators, so the gain is somewhat optimistic for real opponents.",
            "The times are of the rented machine this ran on, not of the machine a real game would use.",
            "The practice games used the ordinary game function. A real mode still needs the types that keep hypothetical games apart.",
        ],
    }


def compact(result: Mapping[str, Any]) -> str:
    return json.dumps(result, sort_keys=True, separators=(",", ":"))


def sentences(result: Mapping[str, Any]) -> str:
    """The result in plain words."""
    gain = result["gain"]
    meaning = {
        "pass": "PASS: practice games beat the network's own choice by enough.",
        "stop": "STOP: no gain is shown. The network's own choice stays.",
        "in between": "IN BETWEEN: not adopted. The run is not extended; the interval is reported and the owner decides.",
        "invalid": "INVALID: too many decisions fell back or too many games failed. The numbers decide nothing.",
    }[result["verdict"]]
    lines = [
        meaning,
        f"Gain: {gain['points']:+.1f} points (one-sided 95% lower bound {gain['lower_bound']:+.1f}; a pass needs {PASS_POINTS:+.0f}).",
        f"95% interval: {gain['interval_low']:+.1f} to {gain['interval_high']:+.1f}.",
        f"{result['games']} games, {result['forfeits']} forfeits, {sum(result['incidents'].values())} games that could not be finished, {result['fallbacks']} of {result['decisions']} decisions fell back.",
    ]
    for timed in result["speed_of_this_machine_only"]:
        within = timed["within_60_s_by_rounds"]
        full = max(within, key=int)
        lines.append(
            f"This machine finished {within[full]} of {timed['timed_decisions']} timed decisions within 60 seconds."
        )
    return "\n".join(lines)
