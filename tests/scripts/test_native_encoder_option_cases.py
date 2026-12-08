"""The hand-written cases of the options' own columns (ADR-033 step A3c) say what they are for.

``fixtures/native-observation/encoder-view/option-cases/`` holds cases that only an option set
reads. The gate holds the Rust encoder equal to the reference on each of them; these tests hold the
reference's answer on them to the rule each case was written for, so a case that stops reaching its
branch (a corpus or reducer change) fails here, not silently in the digests.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from areneon_ml.model.encoder import EncodedQuery, Encoder, EncoderSession, bucket
from areneon_ml.model.gamedata import NONE, GameData
from areneon_ml.model.options import read_options

from scripts import native_encoder_gate as gate
from scripts import native_reducer_gate as reducer_gate
from scripts.native_encoder_options import PORTED_SETS, config_with
from scripts.native_encoder_subset import HARNESS_CONFIG

ALL = {"candidate_matchup": True, "candidate_target": True, "recent_history": True}
GAME = GameData.from_table(gate._read(reducer_gate.ENGINE_FILE))
ENCODER = Encoder(GAME, config_with(HARNESS_CONFIG, read_options("encoder", ALL)))
NAMES = ENCODER.layout


def encode_case(name: str) -> list[tuple[EncodedQuery, Any]]:
    """Each query of a case read by one session: its encoding and the reduced state after it."""
    document = gate._read(gate.OPTION_CASES_DIR / name)
    session = EncoderSession(ENCODER)
    out = []
    for query in gate.case_queries(document):
        encoded = session.encode(query)
        state = session.state
        assert state is not None
        out.append((encoded, copy.deepcopy(state)))  # the session's state moves on
    return out


def row(state: Any, name: str, side: str = "own") -> int:
    """The row of a Pokemon token: own rows first, then the opponent's, in roster order."""
    own, opponent = state.own.roster, state.opponent.roster
    if side == "own":
        return next(i for i, m in enumerate(own) if m.name == name)
    return len(own) + next(i for i, m in enumerate(opponent) if m.name == name)


def mon(encoded: EncodedQuery, at: int) -> dict[str, float]:
    return dict(zip(NAMES.mon_num, encoded.mon_num[at].tolist(), strict=True))


def approx(value: float) -> Any:
    return pytest.approx(value, rel=1e-6, abs=1e-9)


def test_the_option_cases_are_the_rust_count_and_each_is_a_job_of_every_set() -> None:
    names = sorted(p.name for p in gate.OPTION_CASES_DIR.glob("*.json"))
    assert len(names) == 4
    source = (gate.ROOT / "crates/areneon-observe/tests/encoder_tensors.rs").read_text("utf-8")
    assert f"const OPTION_CASES: usize = {len(names)};" in source
    option_less = {key for key, _, _ in gate.jobs()}
    with_options = [key for key, _, _ in gate.jobs(option_cases=True)]
    assert len(with_options) == len(option_less) + len(names)
    assert all("option-cases" not in key for key in option_less)
    # Each set of the gate reads them: the files of ``options/`` carry the jobs.
    for stem, _ in PORTED_SETS:
        document = gate._read(gate.OPTIONS_DIR / f"{stem}.json")
        assert sum("option-cases" in key for key in document["records"]) == len(names), stem


def test_recent_units_an_amount_is_in_the_units_its_pokemon_shows() -> None:
    first, state = encode_case("recent-units-targets-and-resets.json")[0]
    # An own Pokemon: taken in exact hit points, dealt in points of 100 (the foe's units).
    indeedee = mon(first, row(state, "Indeedee"))
    assert indeedee["hp_dealt_last_turn"] == approx(30 / 100)
    assert indeedee["hp_taken_last_turn"] == 0.0
    meowscarada = mon(first, row(state, "Meowscarada"))
    assert meowscarada["hp_taken_last_turn"] == approx(55 / HARNESS_CONFIG.stat_scale)
    assert meowscarada["protect_streak"] == approx(1 / 4)
    # An opponent: taken in points of 100, dealt in exact hit points (the own side's units).
    sableye = mon(first, row(state, "Sableye", "opponent"))
    assert sableye["hp_taken_last_turn"] == approx(12 / 100)
    assert sableye["hp_dealt_last_turn"] == approx(55 / HARNESS_CONFIG.stat_scale)
    altaria = mon(first, row(state, "Altaria", "opponent"))
    assert altaria["hp_taken_last_turn"] == approx(30 / 100)
    assert altaria["hp_dealt_last_turn"] == approx(12 / HARNESS_CONFIG.stat_scale)
    # A turn ago: the ages and the place among the turn's actions.
    assert indeedee["last_move_age"] == approx(1 / HARNESS_CONFIG.turn_scale)
    assert indeedee["last_action_known"] == 1.0
    assert indeedee["last_action_order"] == approx(1 / 8)
    assert meowscarada["last_action_order"] == approx(3 / 8)
    assert indeedee["active_turns"] == approx(2 / HARNESS_CONFIG.turn_scale)
    # A Pokemon that has not acted shows none of it.
    hatterene = mon(first, row(state, "Hatterene"))
    assert hatterene["last_action_known"] == 0.0
    assert hatterene["last_move_age"] == 0.0
    assert NAMES.mon_cat[-1] == ("last_move", "move")
    assert first.mon_cat[row(state, "Hatterene")][-1].item() == NONE


def test_recent_last_target_names_each_side_and_position() -> None:
    cases = encode_case("recent-units-targets-and-resets.json")
    seen = set()
    for encoded, state in cases:
        for side, roster in (("own", state.own.roster), ("opponent", state.opponent.roster)):
            for at, pokemon in enumerate(roster):
                target = pokemon.recent.last_target
                if target is None:
                    continue
                token = row(state, pokemon.name, side)
                flags = {
                    k: v for k, v in mon(encoded, token).items() if k.startswith("last_target")
                }
                name = "last_target_" + target.replace(":", "_")
                assert flags[name] == 1.0, (pokemon.name, target)
                assert sum(flags.values()) == 1.0
                seen.add(target)
                assert at >= 0
    assert seen == {"own:a", "own:b", "opponent:a", "opponent:b"}


def test_recent_everything_resets_on_a_switch_out_and_on_a_faint() -> None:
    cases = encode_case("recent-units-targets-and-resets.json")
    after_switch, state = cases[1]
    gone = mon(after_switch, row(state, "Indeedee"))
    assert not any(v for k, v in gone.items() if k in _RECENT)
    assert after_switch.mon_cat[row(state, "Indeedee")][-1].item() == NONE
    assert mon(after_switch, row(state, "Meowscarada"))["protect_streak"] == approx(2 / 4)
    # A turn with no action of its own (a `cant`) still counts as a place among the actions.
    sableye = mon(after_switch, row(state, "Sableye", "opponent"))
    assert sableye["last_action_known"] == 1.0
    assert sableye["last_action_order"] == approx(3 / 8)
    after_faint, state = cases[2]
    fainted = mon(after_faint, row(state, "Altaria", "opponent"))
    assert not any(v for k, v in fainted.items() if k in _RECENT)


_RECENT = {
    "active_turns",
    "last_move_age",
    "last_action_known",
    "last_action_age",
    "last_action_order",
    "hp_taken_this_turn",
    "hp_taken_last_turn",
    "hp_dealt_this_turn",
    "hp_dealt_last_turn",
    "protect_streak",
    "last_target_own_a",
    "last_target_own_b",
    "last_target_own_c",
    "last_target_opponent_a",
    "last_target_opponent_b",
    "last_target_opponent_c",
}


def spread(began: dict[str, int], turn: int) -> list[float]:
    """The reference's rule written out again: turns since each condition began, in a bucket's
    name order, added as binary64 and rounded once."""
    out = [0.0] * HARNESS_CONFIG.condition_buckets
    for name in sorted(began):
        out[bucket(name, HARNESS_CONFIG.condition_buckets)] += (turn - began[name]) / 100.0
    return out


def test_recent_condition_turns_and_the_swap_of_side_conditions() -> None:
    cases = encode_case("condition-turns-and-a-swap-of-side-conditions.json")
    buckets = HARNESS_CONFIG.condition_buckets
    names = NAMES.field_num
    recent_at = names.index("weather_elapsed")
    assert names[recent_at : recent_at + 2] == ("weather_elapsed", "terrain_elapsed")
    collided = 0
    for encoded, state in cases:
        values = encoded.field_num.tolist()
        weather, terrain = values[recent_at : recent_at + 2]
        turn = state.turn
        assert weather == approx(
            0.0 if state.weather_started is None else (turn - state.weather_started) / 100
        )
        assert terrain == approx(
            0.0 if state.terrain_started is None else (turn - state.terrain_started) / 100
        )
        groups = (
            state.field_started,
            state.own.condition_started,
            state.opponent.condition_started,
        )
        for k, began in enumerate(groups):
            start = recent_at + 2 + k * buckets
            assert values[start : start + buckets] == [approx(x) for x in spread(began, turn)]
            collided += len(began) - len({bucket(n, buckets) for n in began})
    # Conditions that share a bucket add as binary64 in name order, and the cases have them.
    assert collided >= 3
    # A swap of side conditions hands each side's start turns to the other (Court Change).
    before, after = cases[3][1], cases[4][1]
    assert after.own.condition_started == before.opponent.condition_started
    assert after.opponent.condition_started == before.own.condition_started
    assert before.own.condition_started != before.opponent.condition_started
    # The weather and the terrain ended on the swap's turn: none elapsed.
    values = cases[4][0].field_num.tolist()
    assert values[recent_at : recent_at + 2] == [0.0, 0.0]
    assert cases[3][0].field_num.tolist()[recent_at] > 0.0
    assert cases[5][0].field_num.tolist()[recent_at] == approx(1 / 100)


def candidate(encoded: EncodedQuery, choice: list[str], index: int) -> tuple[Any, Any]:
    return encoded.cand_cat[index], encoded.cand_tok[index]


def test_target_tokens_follow_the_engines_locations() -> None:
    (encoded, state), *_ = encode_case("matchup-and-target-of-every-location.json")
    document = gate._read(gate.OPTION_CASES_DIR / "matchup-and-target-of-every-location.json")
    choices = [c[0] for c in document["queries"][0]["candidates"]]
    own = len(state.own.roster)
    altaria, sableye = row(state, "Altaria", "opponent"), row(state, "Sableye", "opponent")
    meowscarada = row(state, "Meowscarada")
    sandaconda = row(state, "Sandaconda")
    wanted = {
        "move 1 1, move 1 1": (altaria, altaria),  # a foe in slot a
        "move 1 2, move 1 2": (sableye, sableye),  # a foe in slot b
        "move 1 3, move 1 3": (-1, -1),  # past the slots
        "move 1 9, move 1 9": (-1, -1),
        "move 1 -1, move 1 -1": (-1, row(state, "Indeedee")),  # the user itself; the ally of slot b
        "move 1 -2, move 1 -2": (meowscarada, -1),
        "move 1 -3, move 1 -3": (sandaconda, sandaconda),  # a position of the request, not a slot
        "move 1 -9, move 1 -9": (-1, -1),
        "move 1, move 1": (-1, -1),  # untargeted
    }
    for at, choice in enumerate(choices):
        if choice in wanted:
            assert tuple(encoded.cand_tok[at, :, 2].tolist()) == wanted[choice], choice
    assert own == 6
    # A pass and a switch carry no target.
    assert encoded.cand_tok[choices.index("move 1 2, pass"), 1, 2].item() == -1
    assert encoded.cand_tok[choices.index("pass, move 4 -1"), 0, 2].item() == -1


def test_matchup_columns_of_a_move_are_chart_cells_and_a_same_type_flag() -> None:
    (encoded, _), *_ = encode_case("matchup-and-target-of-every-location.json")
    document = gate._read(gate.OPTION_CASES_DIR / "matchup-and-target-of-every-location.json")
    choices = [c[0] for c in document["queries"][0]["candidates"]]
    first = NAMES.cand_cat.index(("matchup_foe_1_1", "matchup"))
    width = len(NAMES.cand_cat) - first
    assert width == 7
    # A status move (Sleep Talk, Power Split) and a pass carry NONE in every column.
    status = choices.index("move 2, move 4")
    assert encoded.cand_cat[status, 0, first:].tolist() == [NONE] * width
    assert encoded.cand_cat[choices.index("pass, move 4 -1"), 0, first:].tolist() == [NONE] * width
    # A damaging move: a cell per type of each place (two types shown), then the same-type flag.
    cells = encoded.cand_cat[choices.index("move 1, move 1"), 0, first:].tolist()
    assert all(c >= 2 for c in cells[:6]) or NONE in cells[:6]
    assert cells[-1] in (2, 3)
    # Indeedee (Psychic and Normal) using Round (Normal) shares a type; Meowscarada (Grass and Dark)
    # using Low Sweep (Fighting) does not.
    flags = encoded.cand_cat[choices.index("move 1, move 1"), :, first:][:, -1].tolist()
    assert flags == [3, 2]


def test_matchup_reads_only_the_species_a_position_shows() -> None:
    cases = encode_case("matchup-and-target-of-positions.json")
    first = NAMES.cand_cat.index(("matchup_foe_1_1", "matchup"))
    foe_a, foe_b, ally = slice(0, 2), slice(2, 4), slice(4, 6)  # of the columns from the first cell

    def cells(at: int, candidate: int = 0, slot: int = 0) -> list[int]:
        return cases[at][0].cand_cat[candidate, slot, first:].tolist()

    full = cells(0)
    assert NONE not in full[:6]  # four foe cells and two ally cells, all species with two types
    mono = cells(1)  # Arbok has one type: the second cell is NONE
    assert mono[1] == NONE
    assert mono[0] != NONE
    assert cells(2)[foe_b] == [NONE, NONE]  # no foe in slot b
    assert cells(3)[foe_b] == [NONE, NONE]  # a fainted foe
    assert cells(4)[ally] == [NONE, NONE]  # a fainted ally
    assert cells(4)[foe_a] == full[foe_a]
    # A copied species (Transform) shows the copy's types: Low Sweep (Fighting) meets Altaria
    # (Dragon, Flying) as one thing and its copy of Indeedee (Psychic, Normal) as another.
    assert cells(5, 0, 1)[foe_a] != cells(0, 0, 1)[foe_a]
    # A request that lists no ally: its cells are NONE; a target past the request is none.
    short = cases[6]
    assert cells(6)[ally] == [NONE, NONE]
    tokens = short[0].cand_tok[:, 0, 2].tolist()
    assert tokens[:3] == [row(short[1], "Altaria", "opponent"), -1, -1]
