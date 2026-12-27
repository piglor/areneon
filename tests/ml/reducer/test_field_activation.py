"""A field condition the engine announces only as `-fieldactivate` (Fairy Lock).

Fairy Lock prints `-fieldactivate|move: Fairy Lock` and nothing at its start or end, while the
engine holds it for the rest of the turn it was used and the next one (its condition's `duration`).
The reducer takes it from the line and ends it at the `|turn|` that reaches the duration; the
duration is the `field_activations` entry of the history-facts data, read from the engine's moves.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from areneon_ml.reducer import reduce_channel

from .support import FORMAT_DIR, VOCAB

BATTLE: dict[str, Any] = json.loads((FORMAT_DIR / "side-guard" / "battle.json").read_text())
PLAYERS = ("p1", "p2")
LOCK = "|-fieldactivate|move: Fairy Lock"


def _through(player: str, last_turn: int) -> list[str]:
    """The channel up to turn `last_turn`, with Fairy Lock announced at the end of turn 1."""
    lines = list(BATTLE["channels"][player]["lines"])
    first = lines.index("|turn|2")
    cut = lines.index(f"|turn|{last_turn}")
    return [*lines[:first], LOCK, *lines[first:cut], f"|turn|{last_turn}"]


def _state(player: str, last_turn: int, vocab: Any = VOCAB) -> Any:
    return reduce_channel(player, _through(player, last_turn), BATTLE["teams"][player], vocab)


@pytest.mark.parametrize("player", PLAYERS)
def test_the_condition_is_up_for_the_next_turn_and_ends_after_its_duration(player: str) -> None:
    assert VOCAB.history_data is not None
    assert VOCAB.history_data["field_activations"] == [{"id": "fairylock", "duration": 2}]
    during = _state(player, 2)
    assert "fairylock" in during.field_conditions
    assert during.field_started["fairylock"] == 1
    after = _state(player, 3)
    assert "fairylock" not in after.field_conditions
    assert "fairylock" not in after.field_started


@pytest.mark.parametrize("player", PLAYERS)
def test_a_vocabulary_without_the_data_keeps_the_old_state(player: str) -> None:
    assert VOCAB.history_data is not None
    bare = {k: v for k, v in VOCAB.history_data.items() if k != "field_activations"}
    state = _state(player, 2, replace(VOCAB, history_data=bare))
    assert "fairylock" not in state.field_conditions


@pytest.mark.parametrize("player", PLAYERS)
def test_it_is_gone_at_the_end_of_turn_request_of_the_last_turn(player: str) -> None:
    """The engine counts it down in the residual phase, before `|upkeep`, so a replacement
    request at the end of that turn no longer sees it."""
    lines = _through(player, 3)
    upkeep = len(lines) - 1 - lines[::-1].index("|upkeep")
    before = reduce_channel(player, lines[:upkeep], BATTLE["teams"][player], VOCAB)
    after = reduce_channel(player, lines[: upkeep + 1], BATTLE["teams"][player], VOCAB)
    assert "fairylock" in before.field_conditions
    assert "fairylock" not in after.field_conditions
