"""The gates of the label experiment on made-up results with a known effect."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import json
import random
from typing import Any

import pytest

from scripts import preview_labels_gates as gates

Json = dict[str, Any]
HALVES = ["uniform", "role-set"] * 20


def _world(spread: float, seed: int = 1, repetitions: int = 20) -> tuple[gates.Games, gates.Games]:
    """True win chances that depend on the opponent by `spread`, and 20 games of each."""
    rng = random.Random(seed)
    truth, games = [], []
    for _ in HALVES:
        ours = [rng.gauss(0, 0.07) for _ in range(8)]
        table = [
            [min(0.95, max(0.05, 0.45 + ours[c] + rng.gauss(0, spread))) for _ in range(4)]
            for c in range(8)
        ]
        truth.append([[[p] * repetitions for p in row] for row in table])
        games.append(
            [[[float(rng.random() < p) for _ in range(repetitions)] for p in row] for row in table]
        )
    return truth, games


def test_g1_passes_for_a_network_that_knows_the_opponents_effect() -> None:
    truth, games = _world(0.15)
    found = gates.opponent_correlation(truth, games, HALVES)
    assert found["correlation"] > 0.85 and found["lower_bound"] > gates.G1_FLOOR


def test_g1_fails_for_a_network_that_knows_only_our_own_team_or_another_opponent() -> None:
    truth, games = _world(0.15)
    # The same prediction whoever the opponent is: nothing is left of it once the choice's average is taken out.
    ours = [[[[sum(cell[0] for cell in row) / 4] * 20] * 4 for row in team] for team in truth]
    assert gates.opponent_correlation(ours, games, HALVES) == {
        "correlation": 0.0,
        "lower_bound": 0.0,
    }
    other, _ = _world(0.15, seed=2)
    shuffled = gates.opponent_correlation(other, games, HALVES)
    assert abs(shuffled["correlation"]) < 0.15 and shuffled["lower_bound"] <= gates.G1_FLOOR


def test_g1_takes_the_games_noise_out() -> None:
    truth, games = _world(0.15)
    # Other games of the same truth are a perfect prediction but for noise: the correlation stays near 1.
    rng = random.Random(5)
    again = [
        [[[float(rng.random() < cell[0]) for _ in range(20)] for cell in row] for row in team]
        for team in truth
    ]
    assert gates.opponent_correlation(again, games, HALVES)["correlation"] > 0.85
    none = gates.opponent_correlation(*_world(0.0), HALVES)
    assert abs(none["correlation"]) < 0.5 and none["lower_bound"] <= gates.G1_FLOOR


def test_predictions_are_averaged_over_both_lead_orders_and_both_seats() -> None:
    wins = {f"g1-0-{o}-{seat}": [0.1 * o] * 16 for o in range(4) for seat in ("p1", "p2")}
    wins["g1-0-2-p1"] = [0.2, 0.6] + [0.2] * 14
    table = gates.predictions(wins, 1, repetitions=3)
    assert table[0][0][2] == [pytest.approx(0.3)] * 3 and table[0][1][2] == [pytest.approx(0.2)] * 3


def test_the_finished_test_is_read_whole() -> None:
    plan = {"owns": [{"half": "uniform"}]}
    lines = [
        json.dumps(
            {
                "id": f"{r}-0-{o}",
                "games": [{"score2": 2 * (c == o), "v1_ppm": 500_000} for c in range(8)],
            }
        )
        for r in range(2)
        for o in range(4)
    ]
    results, values, halves = gates.finished_test(plan, lines, 2)
    assert results[0][3][3] == [1.0, 1.0] and results[0][3][2] == [0.0, 0.0]
    assert values[0][0][0] == [0.5, 0.5] and halves == ["uniform"]
    with pytest.raises(ValueError, match="not complete"):
        gates.finished_test(plan, lines[1:], 2)


def test_the_swap_measure_is_the_total_variation() -> None:
    assert gates.moved_probability([[1.0, 0.0]], [[0.0, 1.0]]) == 1
    assert gates.moved_probability(
        [[0.5, 0.5], [1.0, 0.0]], [[0.4, 0.6], [1.0, 0.0]]
    ) == pytest.approx(0.05)


def test_a_match_is_scored_by_pairs_and_leaves_unfinished_pairs_out() -> None:
    rows = [
        {"half": h, "scores": [2, s], "forfeits": 0, "incidents": 0}
        for h in ("a", "b")
        for s in (0, 2)
        for _ in range(50)
    ]
    found = gates.match_score(rows)
    assert found["score"] == 75 and found["pairs"] == 200 and found["failed_share"] == 0
    assert found["lower_bound"] == pytest.approx(75 - 1.6526 * found["error"], abs=0.01)
    broken = gates.match_score(
        [*rows, {"half": "a", "scores": [0, 0], "forfeits": 1, "incidents": 1}]
    )
    assert (
        broken["score"] == 75
        and broken["pairs"] == 200
        and broken["failed_share"] == pytest.approx(2 / 402)
    )


GOOD: Json = {
    "labels": {"failed_share": 0.005, "label_games": 48_000},
    "training": {
        "untrained_training_loss": 0.7,
        "constant_training_loss": 0.69,
        "training_loss": 0.65,
    },
    "g1": {"full": {"lower_bound": 0.2}, "shuffled": {"lower_bound": 0.0}},
    "g2": {"moved": 0.3},
    "g3": {"lower_bound": 51.0, "failed_share": 0.0},
    "blind": {"lower_bound": 50.5, "failed_share": 0.0},
}


@pytest.mark.parametrize(
    ("change", "verdict", "played"),
    [
        ({}, "pass", 6),
        ({"blind": {"lower_bound": 50.0, "failed_share": 0.0}}, "pass, opponent use not shown", 6),
        ({"blind": {"lower_bound": 55.0, "failed_share": 0.006}}, "invalid", 6),
        ({"g3": {"lower_bound": 50.0, "failed_share": 0.0}}, "stop at G3", 5),
        ({"g3": {"lower_bound": 60.0, "failed_share": 0.006}}, "invalid", 5),
        ({"g2": {"moved": 0.099}}, "stop at G2", 4),
        (
            {"g1": {"full": {"lower_bound": 0.15}, "shuffled": {"lower_bound": 0.0}}},
            "stop at G1",
            3,
        ),
        ({"g1": {"full": {"lower_bound": 0.9}, "shuffled": {"lower_bound": 0.16}}}, "invalid", 3),
        ({"g1": {"full": {"lower_bound": 0.0}, "shuffled": {"lower_bound": 0.16}}}, "invalid", 3),
        # Below a constant win chance but no better than before training: the copy knew that already.
        (
            {
                "training": {
                    "untrained_training_loss": 0.652,
                    "constant_training_loss": 0.69,
                    "training_loss": 0.65,
                }
            },
            "training did not move",
            2,
        ),
        # Better than before training but no better than a constant win chance.
        (
            {
                "training": {
                    "untrained_training_loss": 0.9,
                    "constant_training_loss": 0.69,
                    "training_loss": 0.686,
                }
            },
            "training did not move",
            2,
        ),
        ({"labels": {"failed_share": 0.0051, "label_games": 12_000}}, "invalid", 1),
    ],
)
def test_the_first_failure_ends_the_experiment_and_later_steps_are_not_played(
    change: Json, verdict: str, played: int
) -> None:
    run: list[str] = []

    def step(name: str) -> gates.Step:
        def make() -> Json:
            run.append(name)
            return dict({**GOOD, **change}[name])

        return make

    result = gates.judge({name: step(name) for name in GOOD})
    assert result["verdict"] == verdict and result["meaning"]
    assert run == list(GOOD)[:played] and [k for k in result if k in GOOD] == run
