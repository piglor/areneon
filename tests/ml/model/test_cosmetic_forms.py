"""A cosmetic forme (Florges-Blue, ...) encodes as its base species, and nothing else moves.

The engine-data table has no row for the formes; the committed cosmetic-forms table maps each to the
row of its base species, so the tensors of a battle that shows Florges-Blue equal those of the
same battle that shows Florges, and no species index, `game_data` hash or encoder version moves.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from typing import Any

import pytest
import torch
from areneon_ml.model.encoder import Encoder, encoder_version
from areneon_ml.model.gamedata import RESERVED, GameData, GameDataError, IdVocab

from .support import (
    FORMAT_DIR,
    RANDOM,
    TINY_ENCODER,
    candidates_for,
    observation,
    request_points,
    table,
)

CHANNELS = json.loads((FORMAT_DIR / "channels" / "p1.json").read_text())["channel"]["lines"]
TEAM = json.loads((FORMAT_DIR / "synthetic-team.json").read_text())
FORMES = json.loads((FORMAT_DIR / "cosmetic-forms.json").read_text())["forms"]


def _opposing(lines: list[str], species: str) -> list[str]:
    """The channel with the opposing Venusaur shown as `species` (its ident stays its own)."""
    return [
        line.replace("Venusaur, L50, M", f"{species}, L50, M") if "p2" in line else line
        for line in lines
    ]


def _own(lines: list[str], team: list[dict[str, Any]], species: str, nickname: str) -> list[str]:
    ident = nickname or species.split("-", maxsplit=1)[0]
    out = []
    for original in lines:
        line = original
        if original.startswith("|request|"):
            body = json.loads(original[len("|request|") :])
            for mon in body["side"]["pokemon"]:
                if mon["details"].startswith("Venusaur, "):
                    mon["details"] = mon["details"].replace("Venusaur", species)
                    mon["ident"] = f"p1: {ident}"
            line = "|request|" + json.dumps(body, separators=(",", ":"))
        elif original.startswith("|poke|p1|Venusaur, "):
            line = original.replace("Venusaur", species)
        elif original.startswith("|switch|p1") and "|Venusaur, " in original:
            parts = original.split("|")
            parts[2] = parts[2].replace(": Venusaur", f": {ident}")
            parts[3] = parts[3].replace("Venusaur", species)
            line = "|".join(parts)
        elif "p1a: Venusaur" in original or "p1b: Venusaur" in original:
            line = original.replace(": Venusaur", f": {ident}")
        out.append(line)
    team[0].update(species=species, name=nickname)
    return out


def _encode(game: GameData, lines: list[str], team: list[dict[str, Any]]) -> list[Any]:
    encoder = Encoder(game, TINY_ENCODER)
    out = []
    for index, body in request_points(lines):
        kind = "preview" if body.get("teamPreview") else "battle"
        obs = observation("p1", lines[: index + 1], team, kind)
        out.append(encoder.encode({"observation": obs, "candidates": candidates_for(body)}))
    return out


def _equal(a: list[Any], b: list[Any]) -> bool:
    return len(a) == len(b) and all(
        x.kind == y.kind and all(torch.equal(t, y.tensors()[k]) for k, t in x.tensors().items())
        for x, y in zip(a, b, strict=True)
    )


@pytest.fixture(scope="module")
def game() -> GameData:
    return GameData.from_table(table())


def test_the_formes_add_no_row_and_move_no_index(game: GameData) -> None:
    assert len(FORMES) == 14
    for forme, base in FORMES.items():
        assert forme not in game.species.index
        assert game.species.lookup(forme) == game.species.lookup(base) >= RESERVED
        assert game.species.lookup_or_unknown(forme) == game.species.lookup(base)
    assert len(game.species.ids) == len(table()["species"])
    with pytest.raises(GameDataError):
        game.species.lookup("florgespurple")


@pytest.fixture(scope="module")
def without(game: GameData) -> GameData:
    """The same game data with no cosmetic formes known: the vocabulary and the species index."""
    return replace(
        game,
        vocabulary=replace(game.vocabulary, cosmetic_forms={}),
        species=IdVocab.of("species", game.species.ids),
    )


def test_the_table_changes_no_identity_of_the_game_data(game: GameData, without: GameData) -> None:
    # the two sides really differ (the negative control): one knows the formes, the other none
    assert len(game.vocabulary.cosmetic_forms) == 14
    assert not without.vocabulary.cosmetic_forms
    assert not without.species.alias
    with pytest.raises(GameDataError):
        without.species.lookup("florgesblue")
    assert game.species.lookup("florgesblue") == game.species.lookup("florges")
    # and yet none of the identities moves
    assert without.engine_data_hash == game.engine_data_hash
    assert without.attribute_digest == game.attribute_digest
    assert without.species.ids == game.species.ids
    assert encoder_version(without, TINY_ENCODER) == encoder_version(game, TINY_ENCODER)


@pytest.mark.parametrize("forme", ["Florges-Blue", "Furfrou-Star", "Alcremie-Salted-Cream"])
def test_an_opposing_forme_encodes_as_its_base_species(game: GameData, forme: str) -> None:
    base = forme.split("-", maxsplit=1)[0]
    plain = _encode(game, _opposing(CHANNELS, base), TEAM)
    shown = _encode(game, _opposing(CHANNELS, forme), TEAM)
    assert len(plain) >= 2
    assert _equal(plain, shown)


# a validated team: the validator fills an empty name with the base species' name
@pytest.mark.parametrize("nickname", ["Florges", "Bluey"])
def test_an_own_forme_encodes_as_its_base_species(game: GameData, nickname: str) -> None:
    team_plain, team_shown = copy.deepcopy(TEAM), copy.deepcopy(TEAM)
    plain = _encode(game, _own(CHANNELS, team_plain, "Florges", nickname), team_plain)
    shown = _encode(game, _own(CHANNELS, team_shown, "Florges-Blue", nickname), team_shown)
    assert len(plain) >= 2
    assert _equal(plain, shown)


def test_a_team_without_a_forme_encodes_to_the_same_bytes_with_and_without_the_table(
    game: GameData, without: GameData
) -> None:
    """The differential: every committed battle, every decision point, the real table and none."""
    points = 0
    for path in RANDOM:
        battle = json.loads(path.read_text())
        for player in ("p1", "p2"):
            lines = battle["channels"][player]["lines"]
            team = battle["teams"][player]
            for index, body in request_points(lines):
                kind = "preview" if body.get("teamPreview") else "battle"
                query = {
                    "observation": observation(player, lines[: index + 1], team, kind),
                    "candidates": candidates_for(body),
                }
                real = Encoder(game, TINY_ENCODER).encode(query)
                none = Encoder(without, TINY_ENCODER).encode(query)
                assert _equal([real], [none])
                points += 1
    assert points > 100
