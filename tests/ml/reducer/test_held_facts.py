"""The held facts of the Python reducer: the cases every implementation shares, and how the reducer
uses them for the opposing side."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.reducer import ChannelReducer, Vocabulary
from areneon_ml.reducer.held_facts import HELD_FACTS_FORMAT, HeldFacts, HeldFactsError

from .support import HEADER, ROOT, TEAM, VOCAB, opp, own, run

FILE: dict[str, Any] = json.loads((ROOT / "fixtures" / "held-facts" / "cases.json").read_text())
MEGA: dict[str, str] = FILE["mega_abilities"]
FORMATS = sorted((ROOT / "fixtures" / "showdown").glob("*/channels/p1.json"))


def _foes(tracker: HeldFacts) -> list[dict[str, Any]]:
    return [facts.to_dict() for facts in tracker.snapshot()]


def test_the_shared_cases_are_of_this_format() -> None:
    assert FILE["format"] == HELD_FACTS_FORMAT
    assert FILE["cases"]


@pytest.mark.parametrize("case", FILE["cases"], ids=lambda case: str(case["id"]))
def test_a_shared_case(case: dict[str, Any]) -> None:
    tracker = HeldFacts(case["player"], MEGA)
    for number, step in enumerate(case["steps"], start=1):
        for line in step["lines"]:
            tracker.feed(line)
        expected = [{**FILE["absent"], **foe} for foe in step["foes"]]
        assert _foes(tracker) == expected, f"{case['says']} (step {number})"


def test_an_unknown_player_and_the_other_players_half_are_refused() -> None:
    with pytest.raises(HeldFactsError):
        HeldFacts("p3", MEGA)
    with pytest.raises(HeldFactsError):
        HeldFacts("p1", MEGA).feed("|split|p2")


def test_lines_that_place_no_opposing_pokemon_say_nothing() -> None:
    tracker = HeldFacts("p1", MEGA)
    for line in (
        "",
        "|",
        "|-ability",
        "|swap|p1a: Persian|1",
        "|swap|p2: Snorlax|1",
        "|switch|p2: Snorlax|Snorlax|100/100",
        "|replace|p2a: Zoroark|Zoroark",
        "|request|{}",
        "|-message|item: x",
    ):
        tracker.feed(line)
    assert _foes(tracker) == []
    tracker.feed("|switch|p2a: Snorlax|Snorlax, L50|100/100")
    tracker.feed("|swap|p2a: Snorlax|1")
    assert [(one["name"], one["position"]) for one in _foes(tracker)] == [("Snorlax", "b")]


# -- the reducer ----------------------------------------------------------------------------------


def _held(state: Any, name: str) -> tuple[Any, ...]:
    mon = opp(state, name)
    return mon.item, mon.item_known, mon.item_lost, mon.ability


def test_the_effect_line_of_an_eaten_berry_does_not_bring_it_back() -> None:
    eaten = (
        "|-enditem|{}a: Venusaur|Sitrus Berry|[eat]",
        "|-heal|{}a: Venusaur|90/100|[from] item: Sitrus Berry",
    )
    state = run(*(line.format("p2") for line in eaten))
    assert _held(state, "Venusaur") == (None, True, True, None)


def test_the_own_side_is_read_as_before() -> None:
    state = run("|-activate|p2a: Venusaur|move: Skill Swap|[of] p1a: Venusaur")
    assert own(state, "Venusaur").ability is None  # the next request states it
    assert own(state, "Venusaur").item == run().own.roster[0].item


def test_a_mega_evolution_puts_the_ability_of_the_form_in_force() -> None:
    state = run(
        "|-ability|p2a: Venusaur|Overgrow",
        "|detailschange|p2a: Venusaur|Venusaur-Mega, L50, M",
        "|-mega|p2a: Venusaur|Venusaur|Venusaurite",
    )
    assert _held(state, "Venusaur") == ("venusaurite", True, False, "thickfat")


def test_an_ability_handed_over_ends_when_the_pokemon_leaves() -> None:
    lines = [
        "|-ability|p2a: Venusaur|Overgrow",
        "|-ability|p2a: Venusaur|Insomnia|Overgrow|[from] move: Worry Seed|[of] p1a: Venusaur",
    ]
    assert _held(run(*lines), "Venusaur")[3] == "insomnia"
    left = run(*lines, "|switch|p2a: Snorlax|Snorlax, L50, M|100/100")
    assert _held(left, "Venusaur")[3] == "overgrow"


def test_a_handed_over_item_leaves_the_one_that_had_it() -> None:
    state = run(
        "|-item|p2b: Charizard|Leftovers",
        "|-item|p1a: Venusaur|Leftovers|[from] move: Thief|[of] p2b: Charizard",
    )
    assert _held(state, "Charizard") == (None, True, True, None)
    assert own(state, "Venusaur").item == "leftovers"


def test_a_line_that_changes_no_other_state_still_shows_an_ability() -> None:
    state = run("|-immune|p2a: Venusaur|[from] ability: Levitate")
    assert _held(state, "Venusaur")[3] == "levitate"


def test_the_mega_forms_come_from_the_engine_data() -> None:
    assert VOCAB.form_abilities["venusaurmega"] == "thickfat"
    assert "venusaur" not in VOCAB.form_abilities  # a base species has the ability of its set


def _channels() -> Iterator[Any]:
    for path in FORMATS:
        home = path.parent.parent
        vocab = Vocabulary.from_engine_data(json.loads((home / "engine-data.json").read_text()))
        team = json.loads((home / "synthetic-team.json").read_text())
        for player in ("p1", "p2"):
            log = json.loads((path.parent / f"{player}.json").read_text())["channel"]
            yield pytest.param(player, log["lines"], team, vocab, id=f"{home.name}/{player}")


@pytest.mark.parametrize(("player", "lines", "team", "vocab"), list(_channels()))
def test_the_reducer_shows_the_held_facts_after_every_line(
    player: str, lines: list[str], team: list[dict[str, Any]], vocab: Vocabulary
) -> None:
    """The opposing roster against a tracker of its own, by position and then by name."""
    reducer, tracker = ChannelReducer(player, team, vocab), HeldFacts(player, vocab.form_abilities)
    seen = 0
    for line in lines:
        reducer.feed(line)
        tracker.feed(line)
        facts = {one.name: one for one in tracker.snapshot() if not one.phantom}
        for mon in reducer.state.opponent.roster:
            if mon.name is None:
                assert (mon.item, mon.item_known, mon.ability) == (None, False, None)
                continue
            one = facts[mon.name]
            if not mon.fainted:  # a fainted Pokemon has left the reducer's positions
                assert mon.active_slot == one.position
            assert (mon.item, mon.item_known, mon.item_lost, mon.ability) == (
                one.item,
                one.item_known,
                one.item_lost,
                one.ability,
            )
            seen += 1
    assert seen


def test_the_module_imports_nothing_of_this_repository() -> None:
    text = (Path(ROOT) / "ml" / "areneon_ml" / "reducer" / "held_facts.py").read_text()
    assert "areneon" not in text
    assert "from ." not in text


def test_the_header_names_the_two_opposing_pokemon_in_play() -> None:
    reducer = ChannelReducer("p1", TEAM, VOCAB)
    for line in HEADER:
        reducer.feed(line)
    assert [mon.name for mon in reducer.state.opponent.roster if mon.name] == [
        "Venusaur",
        "Charizard",
    ]
