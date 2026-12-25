"""The ShareOrder reader (contract ``share-order``), the twin of ``share-order.ts``.

What the machines that play one attempt of one generation together must play and check. The
schema checks the shape; the rules it cannot say are checked here with the TS reader's words.
"""

from __future__ import annotations

import copy
from typing import Any

from areneon_contracts.contracts import ContractError, jcs, sha256_hex, validate


class ShareOrderError(ValueError):
    """The value is not a ShareOrder this code may follow."""


def _rule(holds: bool, message: str) -> None:
    if not holds:
        raise ShareOrderError(message)


def read_share_order(value: object) -> dict[str, Any]:
    """Read a ShareOrder: the schema, then the reader's rules. Returns a copy."""
    try:
        validate("share-order", value)
    except ContractError as exc:
        raise ShareOrderError(str(exc)) from exc
    assert isinstance(value, dict)  # validate() accepted an object
    order = copy.deepcopy(value)
    _rule(
        order["shares"] <= order["games"],
        "every share must hold a game: there are more shares than games",
    )
    _rule(
        order["pair"]["of_generation"] < order["generation"],
        "the pair that plays must be of an earlier generation",
    )
    shadow = order["play"].get("shadow_games", [])
    _rule(shadow == sorted(set(shadow)), "shadow_games must be sorted by game, each once")
    _rule(
        all(game < order["games"] for game in shadow),
        "a shadow game must be a game of the plan",
    )
    return order


def share_order_hash(order: dict[str, Any]) -> str:
    """SHA-256 of the order's JCS bytes without the claim."""
    return sha256_hex(jcs({key: value for key, value in order.items() if key != "claim"}))


def games_of_share(order: dict[str, Any], share: int) -> list[int]:
    """The games of one share, in plan order: index modulo the number of shares."""
    _rule(0 <= share < order["shares"], "the order has no such share")
    return list(range(share, order["games"], order["shares"]))
