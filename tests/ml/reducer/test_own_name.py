"""An own Pokemon without a nickname is named by the engine's name of its base species.

The engine prints `p1a: Rotom` for a Rotom-Fan whose set has no nickname, so the reducer's own
Pokemon must carry that name to be found by the protocol's ident.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from areneon_ml.reducer import reduce_channel

from .support import HEADER, TEAM, VOCAB


def _channel(species: str, ident: str) -> list[str]:
    return [
        line.replace("|poke|p1|Venusaur,", f"|poke|p1|{species},").replace(
            "p1a: Venusaur|Venusaur, L50, F", f"p1a: {ident}|{species}, L50, F"
        )
        for line in HEADER
    ]


def _team(species: str, name: str) -> list[dict[str, Any]]:
    team = copy.deepcopy(TEAM)
    team[0].update(species=species, name=name, ability="Levitate", item="", moves=["Hydro Pump"])
    return team


def test_a_forme_without_a_nickname_is_named_by_its_base_species() -> None:
    state = reduce_channel("p1", _channel("Rotom-Fan", "Rotom"), _team("Rotom-Fan", ""), VOCAB)
    first = state.own.roster[0]
    assert (first.name, first.species, first.base_species) == ("Rotom", "rotomfan", "rotom")


def test_a_nickname_is_kept() -> None:
    state = reduce_channel("p1", _channel("Rotom-Fan", "Zap"), _team("Rotom-Fan", "Zap"), VOCAB)
    assert state.own.roster[0].name == "Zap"


def test_a_species_without_a_forme_is_named_as_before() -> None:
    state = reduce_channel("p1", HEADER, TEAM, VOCAB)
    assert state.own.roster[0].name == "Venusaur"


def test_the_ident_name_of_an_unknown_species_is_refused() -> None:
    with pytest.raises(KeyError):
        VOCAB.ident_name("notaspecies")
