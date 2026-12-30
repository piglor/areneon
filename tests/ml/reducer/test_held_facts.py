"""The held facts of the Python reducer: the cases every implementation shares, and how the reducer
uses them for the opposing side."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.reducer import ChannelReducer, ReducerError, Vocabulary
from areneon_ml.reducer.held_facts import (
    HELD_FACTS_CORRECTED,
    HELD_FACTS_FORMAT,
    HeldFact,
    HeldFacts,
    HeldFactsError,
)

from .support import HEADER, ROOT, TEAM, VOCAB, opp, own, run

FILE: dict[str, Any] = json.loads((ROOT / "fixtures" / "held-facts" / "cases.json").read_text())
MEGA: dict[str, str] = FILE["mega_abilities"]
FORMATS = sorted((ROOT / "fixtures" / "showdown").glob("*/channels/p1.json"))


# The facts of the shared cases that the tracker does not give, by name. The reducer has the moves
# of the set already (`moves_revealed`, and `moves_base` while a copy lasts), so the cases hold
# it to them (`test_the_reducer_on_a_shared_case`).
NOT_IN_THE_TRACKER = {"own_moves"}
# The cases whose lines the reducer refuses, and why: it checks every name against the vocabulary of
# the format and the lines of a stalling move, which the tracker does not.
REFUSED_BY_THE_REDUCER = {
    "called-then-chosen": "unknown move 'Tackle'",
    "clear-amulet": "unknown item 'clearamulet'",
    "mega-of-an-unlisted-form": "unknown species 'Gengar-Mega-Q'",
    "moves-used": "a stalling move with no -singleturn or -fail",
}
# The cases the reducer does not follow under `held-facts/2`, by the tracker's facts of that format.
WRONG_BEFORE_THE_CORRECTION = {
    # The Illusion user misses a move that the Pokemon it was shown as had used before.
    "illusion-uses-a-move-of-the-one-shown",
    # The tracker keeps the real one as an added entry, which the reducer has settled already.
    "illusion-beside-the-one-shown",
    "illusion-beside-one-that-came-back",
    "illusion-beside-one-that-trades-a-received-item",
    "illusion-beside-one-that-trades-its-own-item",
}
# The reducer gives a revival to the disguise that is out under the name, in both formats: the real
# one starts over when it returns, without the moves it had used.
WRONG_AFTER_A_REVIVAL = {
    "illusion-beside-one-that-is-revived",
    "illusion-beside-one-that-is-revived-at-once",
}
FORMS = (HELD_FACTS_FORMAT, HELD_FACTS_CORRECTED)
BOTH = pytest.mark.parametrize("form", FORMS)
CASES = pytest.mark.parametrize("case", FILE["cases"], ids=lambda case: str(case["id"]))


def _expected(step: dict[str, Any], form: str) -> list[dict[str, Any]]:
    foes = step.get("foes_3", step["foes"]) if form == HELD_FACTS_CORRECTED else step["foes"]
    return [{**FILE["absent"], **foe} for foe in foes]


def _foes(tracker: HeldFacts) -> list[dict[str, Any]]:
    return [facts.to_dict() for facts in tracker.snapshot()]


def test_the_shared_cases_are_of_these_formats() -> None:
    assert (FILE["format"], FILE["corrected_format"]) == (HELD_FACTS_FORMAT, HELD_FACTS_CORRECTED)
    assert FILE["cases"]


def test_every_fact_of_the_shared_cases_is_given_or_named_here() -> None:
    given = {one.name for one in fields(HeldFact)}
    assert not given & NOT_IN_THE_TRACKER
    named = set(FILE["absent"]) | {
        key
        for c in FILE["cases"]
        for s in c["steps"]
        for f in s["foes"] + s.get("foes_3", [])
        for key in f
    }
    assert given | NOT_IN_THE_TRACKER == named


@BOTH
@CASES
def test_a_shared_case(case: dict[str, Any], form: str) -> None:
    tracker = HeldFacts(case["player"], MEGA, form)
    for number, step in enumerate(case["steps"], start=1):
        for line in step["lines"]:
            tracker.feed(line)
        expected = [
            {key: value for key, value in foe.items() if key not in NOT_IN_THE_TRACKER}
            for foe in _expected(step, form)
        ]
        assert _foes(tracker) == expected, f"{case['says']} (step {number})"


def _reducer(case: dict[str, Any], form: str) -> ChannelReducer:
    """A reducer that knows the own Pokemon of the case, and the preview of the opposing ones."""
    shown: dict[str, dict[str, str]] = {"p1": {}, "p2": {}}
    for line in (line for step in case["steps"] for line in step["lines"]):
        found = re.match(r"\|(?:switch|drag|replace)\|(p[12])[ab]: ([^|]*)\|([^,|]*)", line)
        if found is not None:
            shown[found[1]].setdefault(found[2], found[3])
    player = case["player"]
    team = [{**TEAM[0], "name": name, "species": s} for name, s in shown.pop(player).items()]
    ((foe, theirs),) = shown.items()
    reducer = ChannelReducer(player, team, VOCAB, form)
    for line in ("|gametype|doubles", *(f"|poke|{foe}|{s}, L50|" for s in theirs.values())):
        reducer.feed(line)
    return reducer


def _feed(reducer: ChannelReducer, lines: list[str]) -> None:
    for line in lines:
        reducer.feed(line)


def _read(reducer: ChannelReducer, foe: dict[str, Any]) -> dict[str, Any]:
    """The facts of ``foe`` as the reducer's roster has them."""
    found = [
        one
        for one in reducer.state.opponent.roster
        if (one.name, one.phantom) == (foe["name"], foe["phantom"])
    ]
    if not found:  # shown only as a disguise: the reducer takes its name off again
        return {**FILE["absent"], "name": foe["name"]}
    (mon,) = found
    moves = mon.moves_revealed if mon.moves_base is None else mon.moves_base
    given = {key: getattr(mon, key) for key in ("item", "item_known", "item_lost", "ability")}
    # Struggle is a revealed move to the reducer; no set holds it.
    return {**foe, **given, "own_moves": [move for move in moves if move != "struggle"]}


@BOTH
@CASES
def test_the_reducer_on_a_shared_case(case: dict[str, Any], form: str) -> None:
    reducer = _reducer(case, form)
    refusal = REFUSED_BY_THE_REDUCER.get(case["id"])
    if refusal is not None:
        with pytest.raises(ReducerError, match=re.escape(refusal)):
            _feed(reducer, [line for step in case["steps"] for line in step["lines"]])
        return
    wrong = []
    for step in case["steps"]:
        _feed(reducer, step["lines"])
        for foe in _expected(step, form):
            given = _read(reducer, foe)
            if given != foe:
                wrong.append((given, foe))
    if case["id"] in WRONG_AFTER_A_REVIVAL:
        assert wrong
        assert all({**given, "own_moves": foe["own_moves"]} == foe for given, foe in wrong)
    elif form == HELD_FACTS_FORMAT and case["id"] in WRONG_BEFORE_THE_CORRECTION:
        assert wrong
    else:
        assert not wrong, case["says"]


def test_an_unknown_player_or_format_and_the_other_players_half_are_refused() -> None:
    with pytest.raises(HeldFactsError):
        HeldFacts("p1", MEGA, "held-facts/1")
    with pytest.raises(HeldFactsError):
        HeldFacts("p3", MEGA)
    with pytest.raises(HeldFactsError):
        HeldFacts("p1", MEGA).feed("|split|p2")


def test_an_entry_on_two_positions_is_given_at_the_first_by_letter() -> None:
    # No battle prints these lines; the order is still the same in every implementation.
    tracker = HeldFacts("p1", MEGA)
    for line in (
        "|switch|p2a: Snorlax|Snorlax, L50|100/100",
        "|switch|p2b: Zoroark|Zoroark, L50|100/100",
        "|switch|p2a: Snorlax|Snorlax, L50|100/100",
        "|replace|p2a: Zoroark|Zoroark, L50",
    ):
        tracker.feed(line)
    zoroark = tracker.named("Zoroark")
    assert zoroark is not None
    assert zoroark.position == "a"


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


CALLED = ("|move|{0}|Copycat|{0}", "|move|{0}|Dig||[from] move: Copycat|[still]")
GOES_ON = ("|turn|2", "|move|{0}|Dig||[still]", "|-fail|{0}")


def _moves(state: Any, name: str) -> list[str]:
    return list(opp(state, name).moves_revealed)


def test_a_called_move_that_goes_on_is_no_own_move_of_a_foe() -> None:
    foe = [line.format("p2a: Venusaur") for line in (*CALLED, *GOES_ON)]
    assert _moves(run(*foe), "Venusaur") == ["copycat"]
    # Another call in between (Magic Bounce) does not end it.
    bounced = "|move|p2a: Venusaur|Screech|p1a: Venusaur|[from] ability: Magic Bounce"
    assert _moves(run(*foe[:2], bounced, *foe[2:]), "Venusaur") == ["copycat"]
    # With an animation it is chosen; and Struggle in between does not end what was called.
    chosen = "|move|p2a: Venusaur|Dig|p1a: Venusaur"
    assert _moves(run(*foe, chosen), "Venusaur") == ["copycat", "dig"]
    struggle = "|move|p2a: Venusaur|Struggle|p1a: Venusaur"
    assert _moves(run(*foe[:2], struggle, *foe[2:]), "Venusaur") == ["copycat", "struggle"]


def test_a_called_move_of_an_own_pokemon_is_read_as_before() -> None:
    lines = [line.format("p1a: Venusaur") for line in (*CALLED, *GOES_ON)]
    assert own(run(*lines), "Venusaur").moves_revealed == ["copycat", "dig"]


def test_a_called_move_goes_to_the_illusion_user() -> None:
    lines = [line.format("p2a: Venusaur") for line in CALLED]
    shown = "|replace|p2a: Gengar|Gengar, L50, M"
    after = [line.format("p2a: Gengar") for line in GOES_ON]
    state = run(*lines, shown, *after)
    assert _moves(state, "Gengar") == ["copycat"]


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


def _battles() -> Iterator[Any]:
    """Every committed random battle of the formats, from both seats, and those with an Illusion."""
    for path in FORMATS:
        home = path.parent.parent
        table = home / "engine-data-2.json"
        table = table if table.exists() else home / "engine-data.json"
        vocab = Vocabulary.from_engine_data(json.loads(table.read_text()))
        for file in sorted((*home.glob("random/b*.json"), *home.glob("search-fidelity/b50.json"))):
            battle = json.loads(file.read_text())
            for player in ("p1", "p2"):
                yield player, battle["channels"][player]["lines"], battle["teams"][player], vocab


def test_the_formats_give_one_state_where_no_disguise_ends() -> None:
    quiet, other = 0, 0
    for player, lines, team, vocab in _battles():
        pair = [ChannelReducer(player, team, vocab, form) for form in FORMS]
        same = True
        for line in lines:
            for reducer in pair:
                reducer.feed(line)
            if line.startswith(("|turn|", "|request|", "|faint|")):
                same = same and pair[0].state.to_dict() == pair[1].state.to_dict()
        if any(line.startswith("|replace|") for line in lines):
            other += not same
        else:
            assert same
            quiet += 1
    assert quiet > 50
    assert other  # the comparison sees a difference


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
