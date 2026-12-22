"""The cosmetic formes (Florges-Blue, Furfrou-Dandy, ...) in the reducer's vocabulary.

The engine-data table has no row for them; the committed cosmetic-forms table maps each to the
row of its base species. The reducer keeps the forme's own id in the state (the protocol shows
the forme) and takes the base species where it looks one up.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from areneon_ml.reducer import Vocabulary, VocabularyError, reduce_channel

from .support import FORMAT_DIR, HEADER, TEAM, VOCAB

FORMES = json.loads((FORMAT_DIR / "cosmetic-forms.json").read_text())["forms"]


def test_the_fourteen_formes_the_engine_data_has_no_row_for_are_known() -> None:
    assert len(FORMES) == 14
    assert dict(VOCAB.cosmetic_forms) == FORMES
    for forme, base in FORMES.items():
        assert forme not in VOCAB.species_base
        assert VOCAB.species_base[base] == base


@pytest.mark.parametrize(
    ("name", "forme", "base"),
    [
        ("Florges-Blue", "florgesblue", "florges"),
        ("Furfrou-La Reine", "furfroulareine", "furfrou"),
        ("Alcremie-Salted-Cream", "alcremiesaltedcream", "alcremie"),
    ],
)
def test_a_forme_is_a_species_with_its_base_species(name: str, forme: str, base: str) -> None:
    assert VOCAB.species(name) == forme
    assert VOCAB.base_species(forme) == base


def test_an_unknown_species_is_still_refused() -> None:
    with pytest.raises(VocabularyError, match="unknown species"):
        VOCAB.species("Florges-Purple")


def _data() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((FORMAT_DIR / "engine-data.json").read_text())
    return loaded


def test_a_table_that_names_a_row_of_the_engine_data_as_a_forme_is_refused(tmp_path: Any) -> None:
    record = json.loads((FORMAT_DIR / "cosmetic-forms.json").read_text())
    record["forms"] = {"florges": "florges", **record["forms"]}
    (tmp_path / "cosmetic-forms.json").write_text(json.dumps(record))
    with pytest.raises(VocabularyError, match="cosmetic"):
        Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path)


def test_a_table_for_another_format_is_refused(tmp_path: Any) -> None:
    record = json.loads((FORMAT_DIR / "cosmetic-forms.json").read_text())
    record["format_id"] = "gen9other"
    (tmp_path / "cosmetic-forms.json").write_text(json.dumps(record))
    with pytest.raises(VocabularyError, match="another format"):
        Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path)


def test_a_table_for_another_pin_gives_no_formes(tmp_path: Any) -> None:
    record = json.loads((FORMAT_DIR / "cosmetic-forms.json").read_text())
    record["showdown_commit"] = "0" * 40
    (tmp_path / "cosmetic-forms.json").write_text(json.dumps(record))
    assert not Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path).cosmetic_forms


def test_a_malformed_table_is_refused(tmp_path: Any) -> None:
    (tmp_path / "cosmetic-forms.json").write_text(json.dumps({"forms": {}}))
    with pytest.raises(VocabularyError, match="not a cosmetic-forms table"):
        Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path)
    record = json.loads((FORMAT_DIR / "cosmetic-forms.json").read_text())
    record["forms"] = {"b": "florges", "a": "florges"}
    (tmp_path / "cosmetic-forms.json").write_text(json.dumps(record))
    with pytest.raises(VocabularyError, match="sorted"):
        Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path)
    record["forms"] = {"a": 3}
    (tmp_path / "cosmetic-forms.json").write_text(json.dumps(record))
    with pytest.raises(VocabularyError, match="maps to an id"):
        Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path)


def test_no_table_for_a_format_gives_no_formes(tmp_path: Any) -> None:
    assert not Vocabulary.from_engine_data(_data(), cosmetic_forms_dir=tmp_path).cosmetic_forms


def _own(species: str, nickname: str, ident: str) -> tuple[list[str], list[dict[str, Any]]]:
    team = copy.deepcopy(TEAM)
    team[0].update(
        species=species,
        name=nickname,
        ability="Flower Veil",
        item="",
        moves=["Moonblast", "Protect"],
    )
    lines = [
        line.replace("|poke|p1|Venusaur,", f"|poke|p1|{species},").replace(
            "p1a: Venusaur|Venusaur, L50, F", f"p1a: {ident}|{species}, L50, F"
        )
        for line in HEADER
    ]
    return lines, team


# The validator fills an empty name with the base species' name (the real team pools are validated
# before they play), so a set without a nickname is named "Florges" here.
@pytest.mark.parametrize(("nickname", "ident"), [("Florges", "Florges"), ("Bluey", "Bluey")])
def test_an_own_forme_with_and_without_a_nickname(nickname: str, ident: str) -> None:
    lines, team = _own("Florges-Blue", nickname, ident)
    state = reduce_channel("p1", lines, team, VOCAB)
    first = state.own.roster[0]
    assert (first.name, first.species, first.base_species) == (ident, "florgesblue", "florges")


@pytest.mark.parametrize("forme", ["Florges-Orange", "Alcremie-Salted-Cream", "Furfrou-Star"])
def test_an_opposing_forme_in_team_preview_and_after_a_switch(forme: str) -> None:
    lines = [
        line.replace("|poke|p2|Venusaur,", f"|poke|p2|{forme},").replace(
            "p2a: Venusaur|Venusaur, L50, M",
            f"p2a: {forme.split('-', maxsplit=1)[0]}|{forme}, L50, M",
        )
        for line in HEADER
    ]
    state = reduce_channel("p1", lines, TEAM, VOCAB)
    foe = state.opponent.roster[0]
    assert foe.species == VOCAB.species(forme)
    assert foe.base_species == VOCAB.base_species(foe.species)
    assert foe.base_species == forme.split("-", maxsplit=1)[0].lower()
    assert foe.name == forme.split("-", maxsplit=1)[0]


def test_no_native_routing_ledger_admits_a_cosmetic_forme() -> None:
    """The native engine serves only the entities a routing ledger lists, so a game that holds one
    of these formes is routed to Showdown, not played natively, until the native readers know
    them."""
    ledgers = sorted(
        (FORMAT_DIR.parents[2] / "config" / "backends").glob(
            f"{FORMAT_DIR.name}.native-battle.routing*.jsonl"
        )
    )
    assert ledgers
    for ledger in ledgers:
        listed = {
            json.loads(line)["entity"]["id"]
            for line in ledger.read_text().splitlines()
            if line.startswith('{"entity"')
        }
        assert listed
        assert not {f"species:{forme}" for forme in FORMES} & listed, ledger.name
