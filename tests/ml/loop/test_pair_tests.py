"""The three tests of a learned pair: how each is measured, each mark, and what is not measured."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from areneon_ml.inspector.checkpoint_health import HealthError
from areneon_ml.loop import pair_tests as module
from areneon_ml.loop.native_check_rule import load_native_check_rule
from areneon_ml.loop.pair_identity import PairIdentityError
from areneon_ml.loop.pair_tests import (
    PairTestsError,
    allowed,
    distance_ppm,
    missed,
    move_use,
    strength,
)
from areneon_ml.progress.stats import bootstrap_stream_key, match_pair_scores, pair_interval
from areneon_ml.reducer.errors import ReducerError

POLICY = "policy:" + "e" * 64
IDENTITY = {
    "policy_id": POLICY,
    "run_config_hash": "c" * 64,
    "generation": 40,
    "checkpoints": {"preview": "d" * 64, "battle": "b" * 64},
}
GOOD: dict[str, Any] = {
    "t1": {"preview_alarm": False, "battle_alarm": False},
    "t2": {"games": 400, "score_lower_bound_ppm": 600_001},
    "t3": {"steps_per_group": 30_000, "distance_ppm": 200_000, "scripted_distance_ppm": 99_999},
}


# ---- the marks ----


def test_every_test_passes_exactly_at_its_mark() -> None:
    assert missed(GOOD, load_native_check_rule()) == []


@pytest.mark.parametrize(
    ("part", "figure", "value", "name"),
    [
        ("t1", "preview_alarm", True, "T1"),
        ("t1", "battle_alarm", True, "T1"),
        ("t2", "games", 399, "T2"),
        ("t2", "score_lower_bound_ppm", 600_000, "T2"),
        ("t3", "steps_per_group", 29_999, "T3"),
        ("t3", "distance_ppm", 199_999, "T3"),
        ("t3", "scripted_distance_ppm", 100_000, "T3"),
    ],
)
def test_one_figure_past_its_mark_fails_its_test_alone(
    part: str, figure: str, value: Any, name: str
) -> None:
    found = {**GOOD, part: {**GOOD[part], figure: value}}
    assert missed(found, load_native_check_rule()) == [name]


def test_what_was_not_measured_is_not_passed() -> None:
    assert missed({}, load_native_check_rule()) == ["T1", "T2", "T3"]


# ---- the exception ----


def _excepted() -> dict[str, Any]:
    one = load_native_check_rule()["pair_exception"]
    return {**GOOD, "policy_id": one["policy_id"], "t3": GOOD["t3"] | {"distance_ppm": 193_164}}


def test_the_one_pair_at_its_measured_figure_misses_t3_and_is_allowed() -> None:
    rule, found = load_native_check_rule(), _excepted()
    assert (missed(found, rule), allowed(found, rule)) == (["T3"], ["T3"])


@pytest.mark.parametrize(
    "change",
    [
        {"policy_id": POLICY},
        {"policy_id": None},
        {"t3": GOOD["t3"] | {"distance_ppm": 193_163}},
        {"t3": GOOD["t3"] | {"distance_ppm": 193_165}},
        {"t3": GOOD["t3"] | {"distance_ppm": 199_999}},
        {"t3": GOOD["t3"] | {"distance_ppm": 193_164, "steps_per_group": 29_999}},
        {"t3": GOOD["t3"] | {"distance_ppm": 193_164, "scripted_distance_ppm": 100_000}},
        {"t3": None},
    ],
)
def test_the_exception_holds_for_nothing_else(change: dict[str, Any]) -> None:
    rule, found = load_native_check_rule(), _excepted() | change
    assert (missed(found, rule), allowed(found, rule)) == (["T3"], [])


def test_the_exception_allows_no_other_test_and_nothing_that_is_passed() -> None:
    rule, found = load_native_check_rule(), _excepted()
    found |= {"t1": GOOD["t1"] | {"battle_alarm": True}, "t2": GOOD["t2"] | {"games": 399}}
    assert (missed(found, rule), allowed(found, rule)) == (["T1", "T2", "T3"], ["T3"])
    assert allowed({**GOOD, "policy_id": found["policy_id"]}, rule) == []


# ---- T2 ----


def _record(**over: Any) -> dict[str, Any]:
    def game(pair: int, seat: int) -> dict[str, Any]:
        # 45 of 50 pairs are won twice, five are split
        winner = "opponent" if pair >= 45 and seat else "candidate"
        return {
            "match_id": module.START_MATCH,
            "outcome": {"kind": "played", "winner": winner, "turns": 5},
        }

    return {
        "run_id": "run",
        "run_config_hash": IDENTITY["run_config_hash"],
        "generation": 40,
        "checkpoints": IDENTITY["checkpoints"],
        "matches": [{"match_id": module.START_MATCH, "policy_id": POLICY, "games": 100}],
        "games": [game(p, s) for p in range(50) for s in range(2)],
        **over,
    }


@pytest.fixture
def record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(module, "read_progress_record", lambda raw: raw)

    def write(**over: Any) -> Path:
        path = tmp_path / "progress.json"
        path.write_text(json.dumps(_record(**over)))
        return path

    return write


def test_the_bound_is_one_sided_and_below_the_score(record: Any) -> None:
    found = strength(record(), IDENTITY)
    assert found["games"] == 100
    assert found["record_sha256"] == hashlib.sha256(record().read_bytes()).hexdigest()
    # the score is 95%; the 5% point lies above the 2.5% point of the two-sided interval
    assert 900_000 < found["score_lower_bound_ppm"] < 950_000
    key = bootstrap_stream_key("run", 40, f"match:{module.START_MATCH}")
    two_sided = pair_interval(match_pair_scores(_record(), module.START_MATCH), key)
    assert two_sided.low_ppm <= found["score_lower_bound_ppm"]


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"run_config_hash": "0" * 64}, "another run, generation or pair"),
        ({"generation": 39}, "another run, generation or pair"),
        ({"checkpoints": {"preview": "0" * 64, "battle": "b" * 64}}, "another run, generation"),
        ({"matches": []}, "has no anchor-g0-sample match"),
        (
            {"matches": [{"match_id": module.START_MATCH, "policy_id": "policy:0", "games": 2}]},
            "has no anchor-g0-sample match",
        ),
    ],
)
def test_an_evaluation_of_anything_else_is_not_taken(
    record: Any, over: dict[str, Any], message: str
) -> None:
    with pytest.raises(PairTestsError, match=message):
        strength(record(**over), IDENTITY)


def test_a_record_that_cannot_be_read_measures_nothing(tmp_path: Path) -> None:
    for path in (tmp_path / "none.json", tmp_path):
        with pytest.raises(PairTestsError, match="cannot be read"):
            strength(path, IDENTITY)
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(PairTestsError, match="cannot be read"):
        strength(tmp_path / "bad.json", IDENTITY)


# ---- T3 ----

RANGE = {"first": 0, "last": 15}
MIXES = ("uniform-all", "random-legal", "pending-first", "pair")
MOVES = {
    "uniform-all": ["move:a", "move:b"],
    "random-legal": ["move:a", "move:b"],
    "pending-first": ["move:a", "move:b"],
    "pair": ["move:a", "move:a"],
}


def _line(index: int, moves: dict[str, list[str]], **over: Any) -> dict[str, Any]:
    group = MIXES[index % 4]
    return {
        "source": {"actor_mix": {"pair": {"policy_id": POLICY}}},
        "index": index,
        "battle_id": f"fresh/{group}/{index}",
        "exercised": [[m, "item:x"] for m in moves[group]],
        "difference": None,
        **over,
    }


def _shards(tmp_path: Path, lines: list[dict[str, Any]]) -> list[Path]:
    paths = [tmp_path / "s0.jsonl", tmp_path / "s1.jsonl"]
    for k, path in enumerate(paths):
        path.write_text("".join(json.dumps(line) + "\n" for line in lines[k::2]) + "\n")
    return paths


def test_the_distance_is_exact_and_rounds_against_the_pair() -> None:
    a, b = Counter({"x": 2, "y": 1}), Counter({"x": 1, "y": 2})
    assert distance_ppm(a, b, up=False) == 333_333
    assert distance_ppm(a, b, up=True) == 333_334
    assert distance_ppm(a, a, up=True) == 0
    with pytest.raises(PairTestsError, match="used no move"):
        distance_ppm(a, Counter(), up=True)


def test_moves_alone_count_and_each_group_gives_as_many_steps(tmp_path: Path) -> None:
    shards = _shards(tmp_path, [_line(i, MOVES) for i in range(16)])
    assert move_use(shards, IDENTITY, 6, RANGE) == {
        "steps_per_group": 6,
        "distance_ppm": 500_000,
        "scripted_distance_ppm": 0,
        "shards_sha256": sorted(hashlib.sha256(s.read_bytes()).hexdigest() for s in shards),
    }
    assert move_use(shards, IDENTITY, 9, RANGE)["steps_per_group"] == 8, (
        "all there is, and it says so"
    )


def test_the_battles_with_the_lowest_indices_are_taken_whatever_the_shards(tmp_path: Path) -> None:
    later = {**MOVES, "pair": ["move:z", "move:z"], "pending-first": ["move:z", "move:z"]}
    lines = [_line(i, MOVES if i < 8 else later) for i in range(16)]
    found = move_use(_shards(tmp_path, lines[::-1]), IDENTITY, 4, RANGE)
    assert (found["distance_ppm"], found["scripted_distance_ppm"]) == (500_000, 0)
    whole = move_use(_shards(tmp_path, lines), IDENTITY, 8, RANGE)
    assert (whole["distance_ppm"], whole["scripted_distance_ppm"]) == (750_000 - 250_000, 500_000)


def test_nothing_after_a_difference_counts_and_an_unplayable_battle_is_passed_over(
    tmp_path: Path,
) -> None:
    lines = [_line(i, MOVES) for i in range(8)]
    lines[3]["difference"] = {"step": 0}
    lines[7] = {"source": lines[7]["source"], "index": 7, "unplayable": {}}
    assert move_use(_shards(tmp_path, lines), IDENTITY, 4, RANGE)["steps_per_group"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda ls: ls[1].update(source={"other": 1}), "not of one campaign with this pair"),
        (
            lambda ls: [
                x.update(source={"actor_mix": {"pair": {"policy_id": "policy:0"}}}) for x in ls
            ],
            "not of one campaign with this pair",
        ),
        (lambda ls: ls[4].update(index=0), "in the shards twice"),
        (lambda ls: ls[4].update(index=16), "not of the range the rule keeps"),
        (lambda ls: [ls.pop(i) for i in (7, 3)], "lack the pair's battles"),
        (lambda ls: [ls.pop(i) for i in (5, 1)], "lack the pair's battles"),
    ],
)
def test_shards_of_anything_else_are_not_taken(tmp_path: Path, change: Any, message: str) -> None:
    lines = [_line(i, MOVES) for i in range(8)]
    change(lines)
    with pytest.raises(PairTestsError, match=message):
        move_use(_shards(tmp_path, lines), IDENTITY, 4, RANGE)


def test_a_shard_that_cannot_be_read_measures_nothing(tmp_path: Path) -> None:
    with pytest.raises(PairTestsError, match="cannot be read"):
        move_use([tmp_path / "none.jsonl"], IDENTITY, 4, RANGE)
    with pytest.raises(PairTestsError, match="lack the pair's battles"):
        move_use([], IDENTITY, 4, RANGE)


# ---- the command ----


def _health(preview: bool = False) -> Any:
    alarms = {"preview": ("alarm",) if preview else (), "battle": ()}
    roles = [SimpleNamespace(role=r, alarms=a) for r, a in alarms.items()]
    words = [{"check": "value_sd", "message": "a text"}]
    report = {r: {"alarms": words if a else []} for r, a in alarms.items()}
    return SimpleNamespace(roles=roles, as_dict=lambda: {"b": [1.5], "roles": report})


@pytest.fixture
def command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: Any) -> Any:
    rule = load_native_check_rule()
    rule["pair_tests"] |= {"t2_games": 100, "t3_steps_per_group": 4}
    rule["battle_ranges"]["pair_tests"] = RANGE
    monkeypatch.setattr(module, "load_native_check_rule", lambda: rule)
    monkeypatch.setattr(module, "pair_identity", lambda *_: IDENTITY)
    monkeypatch.setattr(module, "check_run", lambda *_, **__: _health())
    shards = _shards(tmp_path, [_line(i, MOVES) for i in range(16)])
    out = tmp_path / "tests.json"

    def run(*more: str) -> tuple[int, dict[str, Any]]:
        given = more or ("--progress-record", str(record()), "--shards", *map(str, shards))
        code = module.main(
            ["--run-dir", str(tmp_path), "--generation", "40", "--out", str(out), *given]
        )
        return code, json.loads(out.read_text()) if out.exists() else {}

    return run


def test_the_command_writes_the_figures_and_passes(
    command: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, written = command()
    assert code == 0
    assert set(written) == {"format", "policy_id", "t1", "t2", "t3"}
    assert (written["format"], written["policy_id"]) == ("pair-tests/1", POLICY)
    health = (tmp_path / "tests.health.json").read_bytes()
    assert json.loads(health) == {
        "b": [1.5],
        "roles": {"preview": {"alarms": []}, "battle": {"alarms": []}},
    }
    assert written["t1"]["report_sha256"] == hashlib.sha256(health).hexdigest()
    said = json.loads(capsys.readouterr().out)
    assert said == {**written, "missed": [], "allowed": [], "passed": True}


def _except(monkeypatch: pytest.MonkeyPatch, distance: int) -> None:
    """The rule's exception is this pair, with ``distance`` as its figure and a mark above it."""
    rule = load_native_check_rule()
    rule["pair_tests"] |= {"t2_games": 100, "t3_steps_per_group": 4}
    rule["battle_ranges"]["pair_tests"] = RANGE
    rule["pair_exception"] |= {"policy_id": POLICY, "found_ppm": distance}
    rule["pair_tests"]["t3_min_distance_ppm"] = distance + 1
    monkeypatch.setattr(module, "load_native_check_rule", lambda: rule)


def test_an_allowed_miss_has_an_exit_status_of_its_own_and_is_not_called_passed(
    command: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    distance = command()[1]["t3"]["distance_ppm"]
    capsys.readouterr()
    _except(monkeypatch, distance)
    code, written = command()
    assert code == module.ALLOWED == 3
    assert set(written) == {"format", "policy_id", "t1", "t2", "t3"}, "no verdict in the file"
    said = json.loads(capsys.readouterr().out)
    assert (said["missed"], said["allowed"], said["passed"]) == (["T3"], ["T3"], False)
    # with another test missed too, the pair is not allowed
    monkeypatch.setattr(module, "check_run", lambda *_, **__: _health(preview=True))
    assert command()[0] == 1


def test_an_alarm_fails_the_command(
    command: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "check_run", lambda *_, **__: _health(preview=True))
    code, written = command()
    alarms = (written["t1"]["preview_alarm"], written["t1"]["battle_alarm"])
    assert (code, alarms) == (1, (True, False))
    report = json.loads((tmp_path / "tests.health.json").read_text())
    assert report["roles"]["preview"]["alarms"] == ["value_sd"], "a word, not the text"


@pytest.mark.parametrize("error", [HealthError("no stream"), ReducerError("|showteam|secret")])
def test_what_cannot_be_measured_is_named_left_out_and_not_passed(
    command: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    def broken(*_: Any, **__: Any) -> Any:
        raise error

    monkeypatch.setattr(module, "check_run", broken)
    code, written = command("--member", "m0")
    assert (code, set(written)) == (1, {"format", "policy_id"})
    captured = capsys.readouterr()
    assert json.loads(captured.out)["missed"] == ["T1", "T2", "T3"]
    assert captured.err.count("not measured") == 3
    assert "secret" not in captured.err


def test_a_pair_that_cannot_be_named_is_a_wrong_request(
    command: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unknown(*_: Any) -> Any:
        raise PairIdentityError("no such generation")

    monkeypatch.setattr(module, "pair_identity", unknown)
    assert command() == (2, {})
