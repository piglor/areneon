"""The quick check of a schema definition says yes only where jsonschema does.

A yes is a verdict, so it must never be wrong. A no only means "ask the whole check", so the
reader's refusals and their messages stay those of the whole check.
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts import surely_valid, training
from areneon_contracts.contracts import ContractError, parse, schema
from areneon_contracts.surely_valid import quick_check
from areneon_contracts.training import ExampleReader
from jsonschema import Draft202012Validator

CORPUS = Path(__file__).resolve().parents[2] / "fixtures/contracts/v1/training-example"
EXAMPLE: dict[str, Any] = json.loads((CORPUS / "valid/battle-opponent-sheet.json").read_text())
BLOCK: dict[str, Any] = EXAMPLE["opponent_sheet"]
DEFINITIONS: dict[str, Any] = schema("training-example")["$defs"]
SHEET = {"$ref": "#/$defs/TrainingOpponentSheet"}
WHOLE = Draft202012Validator({"$defs": DEFINITIONS, **SHEET})


def quick(value: Any) -> bool:
    check = quick_check(DEFINITIONS, SHEET)
    assert check is not None
    return check(value)


def verdict(call: Callable[[Any], Any], raw: Any) -> str:
    try:
        call(copy.deepcopy(raw))
    except ContractError as error:
        return f"refused: {error}"
    except Exception as error:  # the typed model's own refusal
        return f"{type(error).__name__}: {error}"
    return "accepted"


def same_verdict(block: Any) -> str:
    """The reader's verdict on an example with this block, equal to the whole check's."""
    raw = {**EXAMPLE, "opponent_sheet": block}
    found = verdict(lambda r: parse("training-example", r), raw)
    reader = ExampleReader()
    for before in (None, EXAMPLE):  # alone, and after a valid line
        if before is not None:
            reader.parse(copy.deepcopy(before))
        assert verdict(reader.parse, raw) == found
    return found


def places(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    yield path
    if isinstance(value, dict | list):
        for key, item in list(value.items() if isinstance(value, dict) else enumerate(value)):
            yield from places(item, (*path, key))


def at(value: Any, path: tuple[Any, ...]) -> Any:
    for key in path:
        value = value[key]
    return value


def put(path: tuple[Any, ...], new: Any) -> Any:
    if not path:
        return copy.deepcopy(new)
    block = copy.deepcopy(BLOCK)
    at(block, path[:-1])[path[-1]] = copy.deepcopy(new)
    return block


#: Values of every JSON type, and the ones Python and JSON Schema see differently.
ODD: tuple[Any, ...] = (
    None, True, False, 0, 1, 4, 5, -1, 1_000_000, 1_000_001, 10**30, 1.0, 1.5, float("nan"),
    float("inf"), "", "a", "A", "a\n", "a b", "é", "a" * 64, "a" * 65, "belief", "4" * 64, [], {},
    [None], {"a": 1},
)  # fmt: skip


def damaged() -> Iterator[Any]:
    """The block with one thing wrong, or odd, at every place."""
    for path in places(BLOCK):
        for new in ODD:
            yield put(path, new)
        here = at(BLOCK, path)
        if isinstance(here, dict):
            yield put(path, {**here, "extra": 1})
            yield put(path, {**here, 1: 2})  # a key that is no JSON
            for key in here:
                yield put(path, {k: v for k, v in here.items() if k != key})
        if isinstance(here, list):
            yield put(path, [*here, here[0]])  # the same item twice
            yield put(path, here * 9)
            yield put(path, tuple(here))


@pytest.fixture(scope="module")
def judged() -> list[tuple[Any, bool]]:
    """Every damaged block with jsonschema's verdict."""
    return [(block, WHOLE.is_valid(block)) for block in damaged()]


def test_a_yes_is_never_wrong_and_a_plain_valid_block_gets_one(
    judged: list[tuple[Any, bool]],
) -> None:
    assert quick(BLOCK)
    accepted = [valid for block, valid in judged if quick(block)]
    assert 100 < len(accepted) < len(judged)  # the comparison sees both answers
    assert all(accepted)


@pytest.mark.parametrize(
    "fault",
    [
        ("type(value) is int and", "isinstance(value, int) and"),  # True would be a number
        ("low <= value <= high", "low <= value"),
        ("required <= value.keys() <= names", "required <= value.keys()"),
        ("required <= value.keys() <= names", "value.keys() <= names"),
        ("low <= len(value) <= high and all(", "all("),
        ("and search(value) is not None", ""),
    ],
)
def test_the_comparison_finds_a_planted_fault(
    fault: tuple[str, str], judged: list[tuple[Any, bool]]
) -> None:
    source = Path(surely_valid.__file__).read_text(encoding="utf-8")
    assert fault[0] in source
    planted: dict[str, Any] = {"__name__": "planted"}
    exec(compile(source.replace(*fault), "planted", "exec"), planted)
    check = planted["quick_check"](DEFINITIONS, SHEET)
    assert any(check(block) and not valid for block, valid in judged)


ENTRIES = ("slots", 0, "item", "entries")


@pytest.mark.parametrize(
    ("path", "new", "accepted"),
    [
        (("slots", 0, "brought_ppm"), True, False),
        ((*ENTRIES, 0, "ppm"), 1.5, False),
        ((*ENTRIES, 0, "ppm"), float("nan"), False),
        ((*ENTRIES, 0, "ppm"), float("inf"), False),
        ((*ENTRIES, 0, "extra"), 1, False),
        ((*ENTRIES, 0, 1), 2, False),
        (ENTRIES, [*at(BLOCK, ENTRIES), at(BLOCK, ENTRIES)[0]], True),  # `sheet_problem` refuses it
        ((*ENTRIES, 0, "id"), None, True),
        (("slots",), [], False),
        (("source", "hash"), "4" * 63, False),
        (("source", "kind"), "oracle-diagnostic", False),
    ],
)
def test_pythons_own_traps_get_the_verdict_of_the_whole_check(
    path: tuple[Any, ...], new: Any, accepted: bool
) -> None:
    assert (same_verdict(put(path, new)) == "accepted") is accepted


def test_a_whole_number_written_as_a_float_is_left_to_the_whole_check() -> None:
    block = put(("slots", 0, "brought_ppm"), 1.0)
    assert WHOLE.is_valid(block)  # JSON Schema calls 1.0 an integer
    assert not quick(block)
    assert "valid integer" in same_verdict(block)  # the strict model, built for every line, refuses


@pytest.mark.parametrize("seed", range(2))
def test_random_damage_gets_the_verdict_and_message_of_the_whole_check(seed: int) -> None:
    blocks = list(damaged())
    for block in random.Random(seed).sample(blocks, 60):
        same_verdict(block)
    nothing: tuple[Any, ...] = (None, [], 5, "x")
    for block in nothing:
        same_verdict(block)


def test_a_valid_line_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(training, "validate", lambda name, _: asked.append(name))
    reader = ExampleReader()
    for _ in range(3):
        reader.parse(copy.deepcopy(EXAMPLE))
    assert asked == []


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["properties"]["opponent_sheet"].__setitem__("minProperties", 1),
        lambda s: s["properties"].__setitem__("opponent_sheet", True),
        lambda s: s["required"].append("opponent_sheet"),
        lambda s: s["properties"].pop("opponent_sheet"),
        lambda s: s["$defs"]["SheetSlot"].__setitem__("minProperties", 1),
        lambda s: s["$defs"].pop("SheetSlot"),
    ],
)
def test_the_reader_does_without_it_when_the_schema_says_anything_else(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[dict[str, Any]], Any]
) -> None:
    altered = copy.deepcopy(schema("training-example"))
    change(altered)
    monkeypatch.setattr(training, "schema", lambda _: altered)
    split = training._static_shortcut()
    assert split is not None
    assert split.sheet is None
    kept = "opponent_sheet" in altered["properties"]
    assert ("opponent_sheet" in split.reduced.schema["properties"]) is kept


INTEGER = {"type": "integer", "minimum": 0, "maximum": 3}


@pytest.mark.parametrize(
    "rule",
    [
        True,
        {},
        {"type": "number"},
        {"type": ["string", "integer"]},
        {**INTEGER, "multipleOf": 2},
        {"type": "integer", "minimum": 0},
        {**INTEGER, "maximum": 2.5},
        {**INTEGER, "minimum": True},
        {"enum": ["a", 1]},
        {"enum": "ab"},
        {"enum": ["a"], "type": "string"},
        {"type": "string", "format": "date"},
        {"type": "string", "minLength": "1"},
        {"type": "string", "pattern": 5},
        {"type": "string", "pattern": "("},
        {"type": "array"},
        {"type": "array", "items": INTEGER, "uniqueItems": True},
        {"type": "array", "items": {"type": "number"}},
        {"type": "object", "properties": {}, "required": []},
        {"type": "object", "properties": [], "required": [], "additionalProperties": False},
        {"type": "object", "properties": {}, "required": ["a"], "additionalProperties": False},
        {"type": "object", "properties": {}, "required": [[]], "additionalProperties": False},
        {"$ref": "#/$defs/Missing"},
        {"$ref": "other.json"},
        {"$ref": 5},
        {"$ref": "#/$defs/Loop"},
        {"$ref": "#/$defs/Small", "minimum": 1},
    ],
)
def test_a_rule_it_does_not_know_turns_it_off(rule: Any) -> None:
    definitions = {
        "Small": INTEGER,
        "Loop": {"type": "array", "items": {"$ref": "#/$defs/Loop"}},
    }
    assert quick_check(definitions, rule) is None


def test_the_rules_it_knows() -> None:
    check = quick_check(
        {"Small": INTEGER},
        {"type": "array", "items": {"$ref": "#/$defs/Small", "description": "d"}},
    )
    assert check is not None
    assert check([0, 3])
    assert not check([4])
    word = quick_check({}, {"type": "string"})
    assert word is not None
    assert word("")
    assert not word(None)
    assert re.search(r"^[a-z0-9]+$", "a\n")  # as jsonschema reads `$`, and so does this check
