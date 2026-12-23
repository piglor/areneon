"""The inspector's model reads a native generation's routed self-play rows (ADR-032 section 4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from areneon_ml.inspector.model import _check_counts, _join
from areneon_ml.inspector.readers import InspectError
from areneon_ml.loop.routed_id import routed_policy_id_of

PAIR = "policy:" + "c" * 64
ROUTED = routed_policy_id_of(PAIR)


def _fixture(opponent: str) -> tuple[tuple[object, ...], object, object]:
    entry = SimpleNamespace(game=0, seed="s", opponent="self", teams={"p1": 0, "p2": 0})
    row = SimpleNamespace(
        seed="s", opponent=opponent, outcome="played", forfeit=None, winner="p1", turns=3
    )
    pool = SimpleNamespace(teams=[SimpleNamespace(hash="h")])
    return (entry,), SimpleNamespace(games=(row,)), pool


def test_a_routed_self_row_joins_in_a_native_generation_and_not_in_a_plain_one() -> None:
    plan, generation, pool = _fixture(ROUTED)
    games = _join(1, plan, generation, pool, PAIR, native=True)  # type: ignore[arg-type]
    assert games[0].row.opponent == ROUTED
    with pytest.raises(InspectError, match="opponent"):
        _join(1, plan, generation, pool, PAIR, native=False)  # type: ignore[arg-type]


def test_the_opponent_counts_key_self_rows_by_the_label_the_row_carries() -> None:
    plan, generation, pool = _fixture(ROUTED)
    games = _join(1, plan, generation, pool, PAIR, native=True)  # type: ignore[arg-type]
    gen_file = SimpleNamespace(forfeits=0, episode_hashes=["a", "b"], forfeit_causes=None)
    record = SimpleNamespace(
        played=1,
        forfeits=0,
        reader_capacity_skips=0,
        refused_choice_skips=0,
        episodes=2,
        pair_policy_id=PAIR,
        opponents=[(ROUTED, 1)],
    )
    _check_counts(1, games, gen_file, record)  # type: ignore[arg-type]
