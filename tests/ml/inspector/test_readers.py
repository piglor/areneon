"""The strict readers (ADR-017 section 7): closed key sets pinned to a real loop's files."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from areneon_ml.inspector import readers
from areneon_ml.inspector.readers import InspectError
from areneon_ml.loop import layout

from tests.ml.inspector.support import FIXTURE

GEN = FIXTURE / "generations" / "g000001"


def load(name: str) -> Any:
    return layout.read_json(GEN / name)


def test_the_key_sets_are_the_keys_the_loop_wrote() -> None:
    """A change to the loop's writer (a key added, renamed or dropped) fails here, not in a page."""
    plan = load("plan.json")
    assert {frozenset(entry) for entry in plan} == {readers.PLAN_KEYS[0]}
    assert {frozenset(entry["teams"]) for entry in plan} == {frozenset(readers.SEATS)}
    generation = load("generation.json")
    assert frozenset(generation) == readers.GENERATION_KEYS[0]
    assert {frozenset(game) for game in generation["games"]} == {readers.GAME_KEYS[0]}
    assert frozenset(generation["manifest"]) == readers.VERSION_MANIFEST_KEYS[0]
    assert frozenset(load("team-set.json")) == readers.TEAM_SET_KEYS[0]
    baselines = [e["opponent"] for e in plan if e["opponent"] != "self"]
    assert baselines
    assert {frozenset(b) for b in baselines} == {readers.BASELINE_KEYS[0]}


def test_the_fixture_files_are_read() -> None:
    plan = readers.read_plan(load("plan.json"))
    generation = readers.read_generation(load("generation.json"), 1)
    teams = readers.read_team_set(load("team-set.json"))
    assert [p.game for p in plan] == list(range(len(plan))) == [g.game for g in generation.games]
    assert {p.opponent for p in plan} == {"self", "random-legal@v1", "actor-rule@v1"}
    assert sorted(generation.team_hashes) == list(generation.team_hashes)
    assert set(generation.team_hashes) <= set(teams)


def test_an_unknown_or_missing_key_fails_loudly() -> None:
    plan = load("plan.json")
    plan[0]["new_field"] = 1
    with pytest.raises(InspectError, match="keys this inspector does not know: new_field"):
        readers.read_plan(plan)
    plan = load("plan.json")
    del plan[0]["baseline_seed"]
    with pytest.raises(InspectError, match="lacks baseline_seed"):
        readers.read_plan(plan)
    generation = load("generation.json")
    generation["new_field"] = 1
    with pytest.raises(InspectError, match="new_field"):
        readers.read_generation(generation, 1)
    generation = load("generation.json")
    generation["games"][0]["extra"] = 1
    with pytest.raises(InspectError, match="extra"):
        readers.read_generation(generation, 1)
    generation = load("generation.json")
    generation["manifest"]["extra"] = "x"
    with pytest.raises(InspectError, match="extra"):
        readers.read_generation(generation, 1)
    team_set = load("team-set.json")
    team_set["extra"] = 1
    with pytest.raises(InspectError, match="extra"):
        readers.read_team_set(team_set)
    with pytest.raises(InspectError, match="not an object"):
        readers.read_team_set([])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p[0].update(opponent={"actor": "x"}), "lacks policy_id"),
        (lambda p: p[0].update(policy_seat="p3"), "policy_seat"),
        (lambda p: p[0].update(policy_seat="p1"), "only a self-play game"),
        (lambda p: p[0].update(game=5), "is numbered 5"),
        (lambda p: p[0].update(seed="nope"), "not a sodium seed"),
        (lambda p: p[0]["teams"].update(p1=-1), "teams p1"),
        (lambda p: p[0].update(baseline_seed="7"), "baseline_seed"),
        (lambda p: p[1].update(seed=p[0]["seed"]), "repeats a seed"),
        (lambda p: p.append("x"), "not an object"),
    ],
)
def test_the_plan_refuses(change: Any, message: str) -> None:
    plan = load("plan.json")
    change(plan)
    with pytest.raises(InspectError, match=message):
        readers.read_plan(plan)
    with pytest.raises(InspectError, match="not a list"):
        readers.read_plan({})


def block(**change: Any) -> dict[str, Any]:
    found: dict[str, Any] = {
        "search_config_hash": "a" * 64,
        "search_identity_hash": "b" * 64,
        "selected": 2,
        "labelled": 1,
        "refused": [{"reason": "spread_below_min", "count": 1}],
        "recomputed": 0,
    }
    found.update(change)
    return found


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda g: g.update(schema_version=2), "schema 1"),
        (lambda g: g.update(generation=2), "schema 1"),
        (lambda g: g["games"][0].update(outcome="lost"), "outcome"),
        (lambda g: g["games"][0].update(winner="p3"), "winner"),
        (lambda g: g["games"][0].update(game=3), "is numbered 3"),
        (lambda g: g["games"][0].update(turns=-1), "turns"),
        (lambda g: g["games"][0].update(seed=3), "seed"),
        (
            lambda g: g["games"][0].update(forfeit={"loser": "p1", "cause": "x", "request_seq": 1}),
            "but was played",
        ),
        (lambda g: g.update(episode_hashes=["x"]), "SHA-256"),
        (lambda g: g.update(forfeit_causes=[]), "forfeit_causes"),
        (
            lambda g: g.update(search_labels={"search_config_hash": "a" * 64}),
            "keys are not exactly",
        ),
        (lambda g: g.update(search_labels=block(search_identity_hash="x")), "not a SHA-256"),
        (lambda g: g.update(search_labels=block(extra=1)), "keys are not exactly"),
        (lambda g: g.update(search_labels=block(selected=3, labelled=1)), "is not selected"),
        (lambda g: g.update(search_labels=block(recomputed=-1)), "non-negative"),
        (
            lambda g: g.update(
                search_labels=block(
                    selected=3,
                    labelled=1,
                    refused=[{"reason": "b", "count": 1}, {"reason": "a", "count": 1}],
                )
            ),
            "sorted",
        ),
        (lambda g: g.update(examples=True), "examples"),
        (lambda g: g.update(training_set_hash="x"), "training_set_hash"),
    ],
)
def test_the_generation_refuses(change: Any, message: str) -> None:
    generation = load("generation.json")
    change(generation)
    with pytest.raises(InspectError, match=message):
        readers.read_generation(generation, 1)


def test_the_search_labels_block_of_a_labelled_generation_is_read() -> None:
    generation = load("generation.json")
    generation["search_labels"] = block()
    assert readers.read_generation(generation, 1).games


def test_a_forfeit_row_is_read() -> None:
    generation = load("generation.json")
    generation["games"][0].update(
        outcome="forfeit",
        winner="p2",
        forfeit={"loser": "p1", "cause": "latency", "request_seq": 3, "detail": "slow"},
    )
    generation["forfeits"] = 1
    generation["forfeit_causes"] = {"latency": 1}
    read = readers.read_generation(generation, 1)
    forfeit = read.games[0].forfeit
    assert forfeit is not None
    assert (forfeit.loser, forfeit.cause, forfeit.request_seq, forfeit.detail) == (
        "p1",
        "latency",
        3,
        "slow",
    )
    assert read.forfeit_causes == {"latency": 1}
    generation["games"][0]["forfeit"] = {"loser": "p1", "cause": "latency", "request_seq": 3}
    assert readers.read_generation(generation, 1).games[0].forfeit.detail is None  # type: ignore[union-attr]
    generation["games"][0]["forfeit"]["loser"] = "p3"
    with pytest.raises(InspectError, match="loser"):
        readers.read_generation(generation, 1)


def test_the_team_set_must_be_sorted_and_unique() -> None:
    teams = load("team-set.json")
    teams["teams"] = list(reversed(teams["teams"]))
    with pytest.raises(InspectError, match="sorted and unique"):
        readers.read_team_set(teams)
    teams["schema_version"] = 2
    with pytest.raises(InspectError, match="schema 1"):
        readers.read_team_set(teams)


def test_a_belief_pair_game_row_is_read_and_checked() -> None:
    generation = load("generation.json")
    belief: dict[str, Any] = {
        "decisions": 4,
        "worlds_sampled": 32,
        "redraws": 0,
        "contradicted_worlds": 1,
        "fallbacks": {"no_consistent_world": 1},
    }
    generation["games"][0]["feature_belief"] = belief
    assert readers.read_generation(generation, 1).games[0].game == 0
    changes: list[tuple[Callable[[dict[str, Any]], object], str]] = [
        (lambda b: b.update(extra=1), "extra"),
        (lambda b: b.pop("redraws"), "redraws"),
        (lambda b: b.update(decisions=-1), "decisions"),
        (lambda b: b.update(fallbacks=[]), "fallbacks"),
        (lambda b: b.update(fallbacks={"x": -1}), "fallback"),
    ]
    for change, message in changes:
        broken = load("generation.json")
        copy = dict(belief, fallbacks=dict(belief["fallbacks"]))
        change(copy)
        broken["games"][0]["feature_belief"] = copy
        with pytest.raises(InspectError, match=message):
            readers.read_generation(broken, 1)


def test_a_game_rows_damage_rows_without_a_number_are_checked() -> None:
    generation = load("generation.json")
    state: dict[str, Any] = {"rows": 40, "unpriced": {"changed_types": 3, "transformed": 1}}
    generation["games"][0]["feature_state"] = state
    found = readers.read_generation(generation, 1).games[0].state_rows
    assert found is not None
    assert (found.rows, found.without_number) == (40, 4)
    broken_states: list[tuple[dict[str, Any], str]] = [
        ({"rows": 40}, "exactly"),
        (state | {"extra": 1}, "exactly"),
        (state | {"rows": -1}, "rows"),
        (state | {"unpriced": []}, "known causes"),
        (state | {"unpriced": {"other": 1}}, "known causes"),
        (state | {"unpriced": {"transformed": 41}}, "more rows without a number"),
    ]
    for value, message in broken_states:
        broken = load("generation.json")
        broken["games"][0]["feature_state"] = value
        with pytest.raises(InspectError, match=message):
            readers.read_generation(broken, 1)


def test_a_sheet_pair_game_row_is_read_and_checked() -> None:
    generation = load("generation.json")
    sheet: dict[str, Any] = {
        "requests": 40,
        "refused": 3,
        "refusals": [
            {"code": "evidence_has_no_support", "count": 1},
            {"code": "reader_flagged", "count": 2},
        ],
    }
    generation["games"][0]["sheet"] = sheet
    row = readers.read_generation(generation, 1).games[0]
    assert row.sheet is not None
    assert (row.sheet.requests, row.sheet.refused, row.sheet.refused_share_ppm) == (40, 3, 75000)
    assert not row.sheet.valid
    changes: list[tuple[Callable[[dict[str, Any]], object], str]] = [
        (lambda b: b.update(extra=1), "exactly"),
        (lambda b: b.pop("refused"), "exactly"),
        (lambda b: b.update(requests=-1), "requests"),
        (lambda b: b.update(requests=2), "more than it built"),
        (lambda b: b.update(refused=2), "add up"),
        (lambda b: b.update(refusals=[sheet["refusals"][1], sheet["refusals"][0]]), "sorted"),
        (lambda b: b.update(refusals=[{"code": "x"}]), "code and count"),
    ]
    for change, message in changes:
        broken = load("generation.json")
        copy = json.loads(json.dumps(sheet))
        change(copy)
        broken["games"][0]["sheet"] = copy
        with pytest.raises(InspectError, match=message):
            readers.read_generation(broken, 1)


def test_a_game_row_may_split_its_sheet_counts_by_the_class_of_the_opponent_team() -> None:
    generation = load("generation.json")
    row = generation["games"][0]
    row["sheet"] = {
        "requests": 11,
        "refused": 2,
        "refusals": [{"code": "reader_flagged", "count": 2}],
    }
    row["sheet_by_opponent"] = {
        "private": {
            "requests": 6,
            "refused": 2,
            "refusals": [{"code": "reader_flagged", "count": 2}],
        },
        "synthetic": {"requests": 5, "refused": 0, "refusals": []},
    }
    read = readers.read_generation(generation, 1).games[0]
    assert read.sheet_by_opponent is not None
    assert read.sheet_by_opponent["private"].refused == 2
    assert readers.read_generation(load("generation.json"), 1).games[0].sheet_by_opponent is None


def test_a_split_that_breaks_a_rule_is_refused_with_no_value_in_the_message() -> None:
    sheet = {"requests": 11, "refused": 2, "refusals": [{"code": "reader_flagged", "count": 2}]}
    split: dict[str, Any] = {
        "private": {
            "requests": 6,
            "refused": 2,
            "refusals": [{"code": "reader_flagged", "count": 2}],
        },
        "synthetic": {"requests": 5, "refused": 0, "refusals": []},
    }
    changes: list[tuple[Callable[[dict[str, Any], dict[str, Any]], object], str]] = [
        (lambda r, s: r.pop("sheet"), "needs the game's sheet"),
        (lambda r, s: s.update(owner=s["private"]), "only private and synthetic"),
        (lambda r, s: s["private"].update(requests=7), "does not add up to the game's sheet"),
        (lambda r, s: s["private"].update(refused=3), "add up"),
        (lambda r, s: (s.pop("private"), s.pop("synthetic")), "at least one class"),
    ]
    for change, message in changes:
        broken = load("generation.json")
        row = broken["games"][0]
        row["sheet"] = json.loads(json.dumps(sheet))
        copy = json.loads(json.dumps(split))
        row["sheet_by_opponent"] = copy
        change(row, copy)
        with pytest.raises(InspectError, match=message):
            readers.read_generation(broken, 1)


def test_a_game_row_names_the_engine_that_played_it() -> None:
    """ADR-031 section 4: `engine` is showdown or native, and nothing else."""
    assert readers.read_generation(load("generation.json"), 1).games[0].engine is None
    for engine in ("showdown", "native"):
        generation = load("generation.json")
        generation["games"][0]["engine"] = engine
        assert readers.read_generation(generation, 1).games[0].engine == engine
    for bad in ("other", "", 1, None):
        generation = load("generation.json")
        generation["games"][0]["engine"] = bad
        with pytest.raises(InspectError, match="engine"):
            readers.read_generation(generation, 1)


def test_a_skipped_row_names_a_refused_choice_and_nothing_else() -> None:
    skipped = {"outcome": "skipped", "winner": None, "turns": 0, "engine": "native"}
    generation = load("generation.json")
    generation["games"][0].update(skipped)
    assert readers.skip_counts(readers.read_generation(generation, 1).games) == (1, 0)
    generation["games"][0]["skip_cause"] = "refused_choice"
    read = readers.read_generation(generation, 1)
    assert read.games[0].skip_cause == "refused_choice"
    assert readers.skip_counts(read.games) == (0, 1)
    for change in (
        {**skipped, "skip_cause": "reader_capacity"},
        {**skipped, "skip_cause": None},
        {"skip_cause": "refused_choice"},  # a game that was played
    ):
        broken = load("generation.json")
        broken["games"][0].update(change)
        with pytest.raises(InspectError, match="skip_cause"):
            readers.read_generation(broken, 1)


def test_a_skipped_row_is_read_and_holds_no_winner_and_no_turns() -> None:
    """A native game skipped for a reader capacity refusal: neither played nor forfeited."""
    generation = load("generation.json")
    generation["games"][0].update(outcome="skipped", winner=None, turns=0, engine="native")
    assert readers.read_generation(generation, 1).games[0].outcome == "skipped"
    for change in ({"winner": "p1"}, {"turns": 3}):
        broken = load("generation.json")
        broken["games"][0].update(outcome="skipped", winner=None, turns=0, engine="native")
        broken["games"][0].update(change)
        with pytest.raises(InspectError, match="skipped but has a winner or turns"):
            readers.read_generation(broken, 1)
    forfeiting = load("generation.json")
    forfeiting["games"][0].update(outcome="skipped", winner=None, turns=0)
    forfeiting["games"][0]["forfeit"] = {"loser": "p1", "cause": "crash", "request_seq": 1}
    with pytest.raises(InspectError, match="forfeit record"):
        readers.read_generation(forfeiting, 1)
