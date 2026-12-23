"""The audit's digest service checks an opponent sheet block with the model generated from the
contract: never one that the contract's schema refuses may pass, whatever is wrong with it."""

from __future__ import annotations

import copy
import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import ContractError, validate
from areneon_contracts.models.v1.opponent_sheet import OpponentSheet
from pydantic import ValidationError

SAMPLES = Path(__file__).parents[3] / "fixtures/contracts/v1"
#: What a mutation puts in a place: every JSON type, the edges of the contract's numbers and
#: lengths, and text that is nearly right.
VALUES: list[Any] = [
    *(None, True, False, 0, 1, -1, 1.0, 1.5, 8, 1_000_000, 1_000_001, 2**70),
    *("", "a", "A", "a\n", "é", "a" * 64, "a" * 65, "0" * 64, "0" * 63 + "\n"),
    *([], {}, [[]], [None], "sheet", "unknown", "belief", "reader_flagged"),
]


def schema_takes(block: Any) -> bool:
    try:
        validate("opponent-sheet", block)
    except ContractError:
        return False
    return True


def model_takes(block: Any) -> bool:
    try:
        OpponentSheet.model_validate(block, strict=True)
    except ValidationError:
        return False
    return True


def blocks_in(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        if {"source", "slots"} <= set(value):
            yield value
        for item in value.values():
            yield from blocks_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from blocks_in(item)


def samples() -> list[Any]:
    """The contract's own samples, and every block inside another contract's sample."""
    own = [json.loads(path.read_text()) for path in sorted(SAMPLES.glob("opponent-sheet/*/*.json"))]
    others = sorted(set(SAMPLES.glob("*/*/*.json")) - set(SAMPLES.glob("opponent-sheet/*/*.json")))
    return own + [block for path in others for block in blocks_in(json.loads(path.read_text()))]


def places(value: Any, at: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    items: Any = ()
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    for key, item in items:
        yield (*at, key)
        yield from places(item, (*at, key))


def mutated(draw: random.Random, block: Any) -> Any:
    """``block`` with one place changed, removed, added or repeated."""
    block = copy.deepcopy(block)
    *path, key = draw.choice(list(places(block)))
    parent = block
    for step in path:
        parent = parent[step]
    kind = draw.choice(["change", "change", "change", "remove", "add", "repeat"])
    if kind == "remove":
        del parent[key]
    elif kind == "add" and isinstance(parent, dict):
        parent[draw.choice(["x", "refusal", "source", "id", ""])] = draw.choice(VALUES)
    elif kind == "repeat" and isinstance(parent, list):
        parent *= draw.choice([2, 3, 9])
    else:
        parent[key] = copy.deepcopy(draw.choice(VALUES))
    return block


def test_the_model_refuses_every_sample_the_schema_refuses_and_takes_the_others() -> None:
    found = [(schema_takes(block), model_takes(block)) for block in samples()]
    assert set(found) == {(True, True), (False, False)}
    assert min(Counter(found).values()) > 5


def test_the_model_refuses_every_mutated_block_the_schema_refuses() -> None:
    draw = random.Random(1)
    good = [block for block in samples() if schema_takes(block)]
    seen: Counter[tuple[bool, bool]] = Counter()
    for _ in range(4000):
        block = mutated(draw, draw.choice(good))
        takes = (schema_takes(block), model_takes(block))
        assert takes != (False, True), block
        seen[takes] += 1
    # The mutations reach both sides of the schema.
    assert seen[(False, False)] > 1000
    assert seen[(True, True)] > 100
