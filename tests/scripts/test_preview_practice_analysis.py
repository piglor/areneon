"""The fixed analysis of the Team Preview practice experiment, on made-up lines."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from scripts import preview_practice_analysis as pa

Json = dict[str, Any]


def _design(matchups: int = 8, rounds: int = 16, timed: int = 2) -> Json:
    halves = ["uniform", "role-set"]
    return {
        "games": {"rounds": rounds, "scoring": 8, "network_scoring": 16},
        "timed_decisions": timed,
        "matchups": [{"half": halves[m % 2]} for m in range(matchups)],
    }


def _lines(design: Json, win: Any, seed: int = 1, **change: Any) -> list[str]:
    """Lines whose games are won with probability `win(matchup, choice)`; choice None is the network's own sampling."""
    rng = random.Random(seed)
    games = design["games"]

    def score(m: int, choice: int | None) -> int:
        return 2 if rng.random() < win(m, choice) else 0

    rows: list[Json] = [{"id": "design", "design_sha256": pa.design_hash(design)}]
    for m in range(len(design["matchups"])):
        opponents: list[Json] = [{}] * change.get("opponents", {}).get(m, games["rounds"])
        draws = {"asked": 17, "refused": {"illegal": 1} if m == 0 else {}, "invalid": 0}
        row: Json = {"id": f"decision-{m}", "hidden_check": "same"}
        row["decision"] = {"opponents": opponents, "draws": draws}
        if m < design["timed_decisions"]:
            ends = [change.get("round_ms", 1000) * (r + 1) for r in range(len(opponents))]
            row["timing"] = {"machine": "box", "processes": 12, "decide_ms": 9, "round_ms": ends}
        rows.append(row)
        for r in range(len(opponents) if len(opponents) == games["rounds"] else 0):
            lost = change.get("lost", {}).get(m) == r
            scores = [score(m, c) for c in range(8)]
            rows.append(
                {
                    "id": f"practice-{m}-{r}",
                    "scores": scores,
                    "forfeits": ["own"] * lost,
                    "incidents": [],
                }
            )
        for s in range(games["scoring"]):
            network = [{"score": score(m, None), "order": "1234"} for _ in range(2)]
            forfeits = ["foe"] * change.get("scoring_forfeits", 0)
            scores = [score(m, c) for c in range(8)]
            rows.append(
                {"id": f"scoring-{m}-{s}", "scores": scores, "network": network}
                | {"forfeits": forfeits, "incidents": change.get("broken", {}).get((m, s), [])}
            )
    return [json.dumps(row) for row in rows]


def test_the_t_quantiles_are_the_tabled_ones() -> None:
    for p, df, value in (
        (0.975, 8, 2.306),
        (0.95, 198, 1.6526),
        (0.975, 198, 1.9720),
        (0.95, 1, 6.314),
    ):
        assert pa.t_quantile(p, df) == pytest.approx(value, abs=2e-3)


def test_the_bound_weighs_the_halves_by_size_and_uses_the_spread_inside_each() -> None:
    result = pa.bounds({"a": [1.0, 3.0], "b": [10.0, 14.0]})
    error = math.sqrt(0.25 * 2 / 2 + 0.25 * 8 / 2)
    assert result["points"] == 7 and result["error"] == pytest.approx(error, abs=1e-3)
    assert result["lower_bound"] == pytest.approx(7 - 2.92 * error, abs=5e-3)
    assert pa.bounds({"a": [4.0]})["error"] == 0


def test_the_mix_favours_a_choice_five_points_better_by_e_and_the_top_shares_ties() -> None:
    weights = pa.mix([50.0, 55.0, 0.0])
    assert weights[1] / weights[0] == pytest.approx(math.e) and sum(weights) == pytest.approx(1)
    assert pa.top([1.0, 3.0, 3.0]) == [0, 0.5, 0.5]


@pytest.mark.parametrize(
    ("low", "fallbacks", "forfeits", "expected"),
    [
        (2.0, 0.0, 0.0, "pass"),
        (2.0, 0.01, 0.0, "in between"),
        (1.99, 0.0, 0.0, "in between"),
        (0.0, 0.0, 0.0, "stop"),
        (-3.0, 0.04, 0.0, "stop"),
        (9.0, 0.051, 0.0, "invalid"),
        (9.0, 0.0, 0.0051, "invalid"),
    ],
)
def test_the_decision_rule(low: float, fallbacks: float, forfeits: float, expected: str) -> None:
    assert pa.verdict({"lower_bound": low}, fallbacks, forfeits) == expected


def test_a_large_gain_passes_and_no_gain_stops() -> None:
    design = _design(60)
    good = pa.analyse(design, _lines(design, lambda _m, c: 0.9 if c == 6 else 0.3))
    assert good["verdict"] == "pass" and good["gain"]["points"] > 40
    assert good["games"] == 60 * (8 * 24 + 16) and good["decisions"] == 60
    assert good["gain_of_the_top_choice"]["points"] >= good["gain"]["points"] - 3
    assert set(good["gain_by_rounds"]) == {"4", "8", "12"}
    assert set(good["gain_by_half"]) == {"uniform", "role-set"}
    assert good["hidden_set_check"] == {"same": 60}
    assert good["opponent_draws"]["refused_by_belief"] == {"illegal": 1}
    assert good["opponent_draws"]["decisions_with_a_refusal"] == 1
    assert "PASS" in pa.sentences(good)
    assert json.loads(pa.compact(good)) == json.loads(json.dumps(good))
    # Equal choices: practice results are only noise, and the scoring games are others, so no gain appears.
    none = pa.analyse(design, _lines(design, lambda _m, _c: 0.5))
    assert abs(none["gain"]["points"]) < 4 and none["verdict"] in {"stop", "in between"}
    worse = pa.analyse(design, _lines(design, lambda _m, c: 0.6 if c is None else 0.3))
    assert worse["verdict"] == "stop" and "STOP" in pa.sentences(worse)


def test_a_fallback_counts_as_no_gain_and_too_many_make_the_run_invalid() -> None:
    design = _design(40)

    def win(_m: int, choice: int | None) -> float:
        return 1.0 if choice is not None else 0.0

    one = pa.analyse(design, _lines(design, win, opponents={3: 5}))
    assert one["fallbacks"] == 1 and one["gain"]["points"] == pytest.approx(100 * 39 / 40)
    assert one["verdict"] == "in between"  # 2.5% fell back: no pass, whatever the gain
    lost = pa.analyse(design, _lines(design, win, lost={0: 2, 1: 3, 2: 15}))
    assert lost["fallbacks"] == 3 and lost["verdict"] == "invalid"
    # A fallback after round 4 is a fallback for the shorter versions too: the counts cannot differ by rule.
    assert lost["gain_by_rounds"]["4"]["points"] == lost["gain"]["points"]
    assert pa.analyse(design, _lines(design, win, scoring_forfeits=2))["verdict"] == "invalid"


def test_a_scoring_game_that_cannot_be_finished_takes_its_whole_round_out() -> None:
    design = _design(40)

    def win(_m: int, choice: int | None) -> float:
        return 1.0 if choice is not None else 0.0

    lines = _lines(design, win, broken={(0, 3): ["invalid_team"]})
    # The left-out round's numbers no longer matter: spoil them.
    rows = [json.loads(line) for line in lines]
    for row in rows:
        if row["id"] == "scoring-0-3":
            row["scores"] = [0] * 8
            row["network"] = [{"score": 2, "order": ""}] * 2
    result = pa.analyse(design, [json.dumps(row) for row in rows])
    assert result["gain"]["points"] == 100 and result["scoring_rounds_left_out"] == 1
    assert result["incidents"] == {"invalid_team": 1} and result["fallbacks"] == 0
    everything = {(1, s): ["invalid_team"] for s in range(8)}
    gone = pa.analyse(design, _lines(design, win, broken=everything))
    assert gone["gain"]["points"] == pytest.approx(100 * 39 / 40)
    # They count towards the same limit as forfeits: 0.5% of 8,320 games is 41.
    many = {(m, s): ["engine"] for m in range(6) for s in range(7)}
    assert pa.analyse(design, _lines(design, win, broken=many))["verdict"] == "invalid"


def test_the_speed_is_reported_per_machine_with_the_largest_number_that_fits() -> None:
    design = _design(4, timed=2)
    fast = pa.analyse(design, _lines(design, lambda _m, _c: 0.5, round_ms=3750))
    [speed] = fast["speed_of_this_machine_only"]
    assert speed["within_60_s_by_rounds"] == {"4": 2, "8": 2, "12": 2, "16": 2}
    assert speed["largest_rounds_within_goal"] == 16 and speed["slowest_ms"] == 60_000
    assert "finished 2 of 2 timed decisions within 60 seconds" in pa.sentences(fast)
    slow = pa.analyse(design, _lines(design, lambda _m, _c: 0.5, round_ms=5000))
    assert slow["speed_of_this_machine_only"][0]["largest_rounds_within_goal"] == 12
    none = pa.analyse(design, _lines(design, lambda _m, _c: 0.5, round_ms=60_000))
    assert none["speed_of_this_machine_only"][0]["largest_rounds_within_goal"] == 0


def test_an_incomplete_run_shows_no_score() -> None:
    design = _design(4)
    lines = _lines(design, lambda _m, _c: 0.5)
    assert pa.missing(design, pa.read_rows(lines)) == []
    for cut in ("scoring-3-7", "practice-2-0", "decision-1"):
        with pytest.raises(pa.Incomplete, match="no result is shown"):
            pa.analyse(design, [line for line in lines if f'"{cut}"' not in line])
    assert "a timed decision" in pa.missing(design, {})


def test_lines_of_another_design_or_with_two_answers_are_refused() -> None:
    design = _design(4)
    lines = _lines(design, lambda _m, _c: 0.5)
    with pytest.raises(ValueError, match="another design"):
        pa.analyse(_design(5), lines)
    twice = json.dumps({**json.loads(lines[2]), "forfeits": ["own"]})
    with pytest.raises(ValueError, match="twice with different"):
        pa.analyse(design, [*lines, twice])
    assert pa.analyse(design, [*lines, lines[2]])["games"] == 4 * 208


def test_a_line_cut_short_is_left_out(tmp_path: Path) -> None:
    file = tmp_path / "lines.jsonl"
    assert pa.whole_lines(file) == [] and pa.read_whole(file) == {}
    file.write_text('{"id":"a"}\n{"id":"b"}\n{"id":')
    assert list(pa.read_whole(file)) == ["a", "b"]
