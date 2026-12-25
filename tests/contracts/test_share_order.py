"""The ShareOrder reader on the corpus samples.

The TS reader refuses the same ones with the same words (``share-order.test.ts`` of
``@areneon/showdown-bridge``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.share_order import (
    ShareOrderError,
    games_of_share,
    read_share_order,
    share_order_hash,
)

SAMPLES = Path(__file__).resolve().parents[2] / "fixtures/contracts/v1/share-order"
SHADOW = "shadow_games must be sorted by game, each once"
READER_INVALID = {
    "more-shares-than-games": "every share must hold a game: there are more shares than games",
    "pair-of-the-same-generation": "the pair that plays must be of an earlier generation",
    "shadow-game-outside-the-plan": "a shadow game must be a game of the plan",
    "shadow-game-twice": SHADOW,
    "shadow-games-unsorted": SHADOW,
}


def load(kind: str, name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((SAMPLES / kind / f"{name}.json").read_text())
    return found


def listed(kind: str) -> list[str]:
    return sorted(path.stem for path in (SAMPLES / kind).glob("*.json"))


@pytest.mark.parametrize("name", listed("valid"))
def test_valid_samples_read_as_a_copy(name: str) -> None:
    raw = load("valid", name)
    order = read_share_order(raw)
    assert order == raw
    assert order is not raw


@pytest.mark.parametrize("name", listed("invalid"))
def test_invalid_samples_are_refused_by_the_schema(name: str) -> None:
    with pytest.raises(ShareOrderError, match="share-order v1"):
        read_share_order(load("invalid", name))


def test_every_reader_invalid_sample_is_listed() -> None:
    assert listed("reader-invalid") == sorted(READER_INVALID)


@pytest.mark.parametrize("name", sorted(READER_INVALID))
def test_reader_invalid_samples_are_refused(name: str) -> None:
    with pytest.raises(ShareOrderError, match=READER_INVALID[name]):
        read_share_order(load("reader-invalid", name))


def test_the_hash_leaves_out_the_claim_and_equals_the_ts_side() -> None:
    order = load("valid", "native-sampled-audit")
    pinned = "3c85dbf27c0a28e47931156c64006c6ef9290060390e33105179e261d91f4bd3"
    assert share_order_hash(order) == pinned
    assert share_order_hash({**order, "claim": order["claim"] + 1}) == pinned
    assert share_order_hash({k: v for k, v in order.items() if k != "claim"}) == pinned
    assert share_order_hash({**order, "shares": order["shares"] + 1}) != pinned


def test_the_games_of_the_shares_are_the_plan() -> None:
    order = {"games": 11, "shares": 4}
    assert games_of_share(order, 0) == [0, 4, 8]
    assert games_of_share(order, 3) == [3, 7]
    assert sorted(g for share in range(4) for g in games_of_share(order, share)) == list(range(11))
    for share in (-1, 4):
        with pytest.raises(ShareOrderError, match="the order has no such share"):
            games_of_share(order, share)
