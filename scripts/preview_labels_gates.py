"""The gates of the Team Preview label experiment, fixed before any result (docs/preview-labels-plan.md). Standard library only.

* G1, prediction: on the finished test's games, the correlation between predicted and real results for the part that depends on the
  opponent, with the games' noise taken out.
* G2, swap: how far the play probabilities move when the opponent's six are swapped for another matchup's.
* Matches: the first pair's score over pairs of games on the same teams and seed.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from scripts.preview_practice_analysis import t_quantile

G1_FLOOR = 0.15
G2_FLOOR = 0.10
G3_FLOOR = 50.0
#: Forfeits, and games that could not be played to their end.
MOST_FAILED = 0.005
#: Training moved when the error on its own games fell at least this far below BOTH the error before training and that of one constant
#: win chance. An error this much smaller is what knowing win chances that differ by about 5 points around 50% would give.
MOVED_BY = 0.005
RESAMPLES = 4000

CHOICES, OPPONENTS = 8, 4
#: Own team, choice, opponent, repetition.
Games = list[list[list[list[float]]]]


# ---- G1 ----


def finished_test(
    plan: Mapping[str, Any], lines: Iterable[str], repetitions: int = 20
) -> tuple[Games, Games, list[str]]:
    """The finished test's results and its turn-1 values, by own team, choice, opponent and repetition; and each own team's half."""
    owns = plan["owns"]
    results: Games = [
        [[[math.nan] * repetitions for _ in range(OPPONENTS)] for _ in range(CHOICES)] for _ in owns
    ]
    values: Games = json.loads(json.dumps(results))
    for line in lines:
        unit = json.loads(line)
        repetition, own, opponent = map(int, unit["id"].split("-"))
        for choice, game in enumerate(unit["games"]):
            results[own][choice][opponent][repetition] = game["score2"] / 2
            values[own][choice][opponent][repetition] = game["v1_ppm"] / 1e6
    if any(math.isnan(x) for own in results for choice in own for cell in choice for x in cell):
        raise ValueError("the finished test's rows are not complete")
    return results, values, [own["half"] for own in owns]


def opponent_part(team: Sequence[Sequence[Sequence[float]]]) -> list[list[list[float]]]:
    """What is left of one own team's numbers, repetition by repetition, without the averages of the choice and of the opponent."""
    choices, opponents, repetitions = len(team), len(team[0]), len(team[0][0])
    out = [[[0.0] * repetitions for _ in range(opponents)] for _ in range(choices)]
    for r in range(repetitions):
        table = [[team[c][o][r] for o in range(opponents)] for c in range(choices)]
        by_choice = [statistics.fmean(row) for row in table]
        by_opponent = [statistics.fmean(row[o] for row in table) for o in range(opponents)]
        overall = statistics.fmean(by_choice)
        for c in range(choices):
            for o in range(opponents):
                out[c][o][r] = table[c][o] - by_choice[c] - by_opponent[o] + overall
    return out


def unlike_product(a: Sequence[float], b: Sequence[float]) -> float:
    """The average product over pairs of DIFFERENT repetitions: a game is never multiplied with itself, so noise adds nothing."""
    n = len(a)
    return (sum(a) * sum(b) - sum(x * y for x, y in zip(a, b, strict=True))) / (n * (n - 1))


def correlation(sums: Sequence[Sequence[float]]) -> float:
    shared, predicted, real = (math.fsum(column) for column in zip(*sums, strict=True))
    return shared / math.sqrt(predicted * real) if predicted > 0 and real > 0 else 0.0


def opponent_correlation(
    predicted: Games, results: Games, halves: Sequence[str], seed: int = 1
) -> dict[str, float]:
    """The noise-free correlation over the own teams, with a one-sided 95% lower bound from resampling own teams inside each half."""
    sums = []
    for guess, real in zip(predicted, results, strict=True):
        a, b = opponent_part(guess), opponent_part(real)
        cells = [(a[c][o], b[c][o]) for c in range(len(a)) for o in range(len(a[0]))]
        sums.append(
            (
                math.fsum(unlike_product(x, y) for x, y in cells),
                math.fsum(unlike_product(x, x) for x, _ in cells),
                math.fsum(unlike_product(y, y) for _, y in cells),
            )
        )
    groups = [
        [s for s, h in zip(sums, halves, strict=True) if h == half]
        for half in dict.fromkeys(halves)
    ]
    rng = random.Random(seed)
    drawn = sorted(
        correlation([rng.choice(group) for group in groups for _ in group])
        for _ in range(RESAMPLES)
    )
    return {
        "correlation": round(correlation(sums), 4),
        "lower_bound": round(drawn[int(0.05 * RESAMPLES)], 4),
    }


def predictions(wins: Mapping[str, Sequence[float]], owns: int, repetitions: int = 20) -> Games:
    """A network's win chances in the finished test's layout. `wins["g1-<own>-<opponent>-<seat>"]` lists, choice by choice, the chance
    in the preferred and in the swapped lead order; the test played both orders and both seats, so all four are averaged."""
    out: Games = []
    for own in range(owns):
        by_opponent = [
            [wins[f"g1-{own}-{o}-{seat}"] for seat in ("p1", "p2")] for o in range(OPPONENTS)
        ]
        table = [
            [
                statistics.fmean(x for seat in seats for x in seat[2 * c : 2 * c + 2])
                for seats in by_opponent
            ]
            for c in range(CHOICES)
        ]
        out.append([[[value] * repetitions for value in row] for row in table])
    return out


# ---- G2 ----


def moved_probability(before: Sequence[Sequence[float]], after: Sequence[Sequence[float]]) -> float:
    """The mean total variation between two sets of play probabilities: 0 is no change, 1 is a complete one."""
    return statistics.fmean(
        sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2
        for a, b in zip(before, after, strict=True)
    )


# ---- the matches ----


def match_score(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """The first pair's score in percent over pairs of games, its one-sided 95% lower bound, and the share of failed games.
    A pair with a game that could not be played to its end has no score; it is left out whole."""
    by_half: dict[str, list[float]] = {}
    failed = games = 0
    for row in rows:
        games += 2
        failed += row["forfeits"] + row["incidents"]
        if not row["incidents"]:
            by_half.setdefault(row["half"], []).append(25 * sum(row["scores"]))
    n = sum(map(len, by_half.values()))
    mean = math.fsum(x for scores in by_half.values() for x in scores) / n
    error = (
        math.sqrt(
            math.fsum(len(x) * statistics.variance(x) for x in by_half.values() if len(x) > 1)
        )
        / n
    )
    bound = mean - t_quantile(0.95, max(1, n - len(by_half))) * error
    return {
        "score": round(mean, 3),
        "error": round(error, 3),
        "lower_bound": round(bound, 3),
        "pairs": n,
        "failed_share": failed / games,
    }


# ---- the order of the gates and what it means ----

Step = Callable[[], dict[str, Any]]


def moved(report: Mapping[str, Any]) -> bool:
    """Whether training did anything at all. If not, the method failed, which says nothing about the signal."""
    before = min(report["untrained_training_loss"], report["constant_training_loss"])
    return bool(before - report["training_loss"] >= MOVED_BY)


Verdict = tuple[str, str] | None


def after_labels(found: Mapping[str, Any]) -> Verdict:
    if found["failed_share"] > MOST_FAILED:
        return (
            "invalid",
            f"Too many label games failed, seen after {found['label_games']} games. Nothing was trained.",
        )
    return None


def after_training(found: Mapping[str, Any]) -> Verdict:
    if not moved(found):
        return (
            "training did not move",
            "The training error barely fell. The method failed; this is no evidence that the signal cannot be learned.",
        )
    return None


def after_g1(found: Mapping[str, Any]) -> Verdict:
    if found["shuffled"]["lower_bound"] > G1_FLOOR:
        return (
            "invalid",
            "The shuffled control passed G1, so G1 does not measure what it should. Nothing in this run counts.",
        )
    if found["full"]["lower_bound"] <= G1_FLOOR:
        return (
            "stop at G1",
            "The network did not learn how the opponent changes the best choice. No loop change.",
        )
    return None


def after_g2(found: Mapping[str, Any]) -> Verdict:
    if found["moved"] < G2_FLOOR:
        return "stop at G2", "The network hardly reacts to the opponent. No loop change."
    return None


def after_g3(found: Mapping[str, Any]) -> Verdict:
    if found["failed_share"] > MOST_FAILED:
        return "invalid", "Too many games of the strength match failed."
    if found["lower_bound"] <= G3_FLOOR:
        return (
            "stop at G3",
            "The network predicts the opponent's effect but does not win more. No loop change; it may still suggest choices to practice games.",
        )
    return None


def after_blind(found: Mapping[str, Any]) -> Verdict:
    if found["failed_share"] > MOST_FAILED:
        return "invalid", "Too many games against the blind network failed."
    if found["lower_bound"] > G3_FLOOR:
        return "pass", "Seeing the opponent pays. Propose the loop change."
    return (
        "pass, opponent use not shown",
        "A better Preview, but no proof that seeing the opponent is what wins. Propose the loop change only on the total gain.",
    )


#: The declared order. A step is run only when every step before it left the question open.
ORDER: tuple[tuple[str, Callable[[Mapping[str, Any]], Verdict]], ...] = (
    ("labels", after_labels),
    ("training", after_training),
    ("g1", after_g1),
    ("g2", after_g2),
    ("g3", after_g3),
    ("blind", after_blind),
)


def judge(steps: Mapping[str, Step]) -> dict[str, Any]:
    """Runs the steps in the declared order and stops at the first that decides."""
    out: dict[str, Any] = {}
    verdict: Verdict = None
    for name, decide in ORDER:
        if verdict is None:
            out[name] = steps[name]()
            verdict = decide(out[name])
    return out | dict(zip(("verdict", "meaning"), verdict or (), strict=True))
