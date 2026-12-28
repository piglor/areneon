"""The compiled form of a contract check gives the verdict of ``jsonschema``, message by message."""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import schema
from areneon_ml.worker import protocol
from areneon_ml.worker.quick_schema import UnknownSchemaError, compiled
from jsonschema import Draft202012Validator

from tests.ml.helpers import (
    SAMPLES,
    battle_query,
    hello,
    line,
    make_worker,
    preview_query,
    session,
)

#: Every contract the worker checks a message against.
CHECKED = ("evaluation-reply", "policy-handshake", "policy-query", "policy-reply")
#: What a broken message may hold in place of a value: each JSON type, and the edges of the limits.
OTHERS: tuple[Any, ...] = (
    None, True, False, 0, 1, -1, 1.0, 1.5, 2**53, "", "x", "1", "a" * 64, "a" * 64 + "\n",
    "0" * 40, "é" * 600, [], [None], ["x"] * 1100, {}, {"kind": "argmax"}, {"schema_version": 1},
)  # fmt: skip
MUTATIONS = 30


def _samples(name: str) -> list[Path]:
    return sorted((SAMPLES / name).glob("*/*.json"))


def _places(value: Any, at: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    if at:
        yield at
    for key, one in (
        value.items() if isinstance(value, dict)
        else enumerate(value) if isinstance(value, list) else ()
    ):  # fmt: skip
        yield from _places(one, (*at, key))


def broken(message: Any, rng: random.Random) -> Any:
    """The message with one thing changed: a value replaced, removed, doubled or added."""
    out = copy.deepcopy(message)
    *path, last = rng.choice(list(_places(out)))
    holder = out
    for key in path:
        holder = holder[key]
    match rng.randrange(6):
        case 0:
            del holder[last]
        case 1 if isinstance(holder, list):
            holder.append(copy.deepcopy(holder[last]))
        case 1:
            holder["more"] = holder[last]
        case 2 if isinstance(holder[last], str):
            holder[last] += rng.choice(("x", "\n", "A"))
        case 2 if isinstance(holder[last], int):
            holder[last] += rng.choice((-1, 1, 10**6, -(10**6)))
        case _:
            holder[last] = rng.choice(OTHERS)
    return out


@pytest.mark.parametrize("name", CHECKED)
def test_real_and_broken_messages_get_the_same_verdict(name: str) -> None:
    quick, slow = compiled(schema(name)), Draft202012Validator(schema(name))
    rng, verdicts = random.Random(name), {True: 0, False: 0}
    paths = _samples(name)
    assert paths
    for path in paths:
        message = json.loads(path.read_text(encoding="utf-8"))
        for one in (message, *(broken(message, rng) for _ in range(MUTATIONS))):
            valid = slow.is_valid(one)
            assert quick(one) is valid, f"{path.name}: {[e.message for e in slow.iter_errors(one)]}"
            verdicts[valid] += 1
    assert min(verdicts.values()) >= len(paths) // 2, verdicts


@pytest.mark.parametrize(
    "rule",
    [
        *({"type": t} for t in ("array", "boolean", "integer", "null", "object", "string")),
        {"type": ["integer", "null"]},
        *({"const": c} for c in (1, 0, "x", None, True)),
        {"enum": [1, "x", None, False]},
        {"minimum": 1}, {"maximum": 1}, {"minLength": 1}, {"maxLength": 1},
        {"minItems": 1}, {"maxItems": 1}, {"pattern": "^[a-z0-9]{1,64}$"},
        {"oneOf": [{"type": "integer"}, {"minimum": 1}]},
        {"oneOf": [{"const": 1}, {"type": "boolean"}, {"maxLength": 1}]},
        {"properties": {"kind": {"type": "integer"}}},
        {"required": ["kind"]},
        {"properties": {"kind": {}}, "additionalProperties": False},
        {"items": {"type": "null"}},
        {"$defs": {"a": {"items": {"$ref": "#/$defs/a"}, "maxItems": 1}}, "$ref": "#/$defs/a"},
    ],
    ids=json.dumps,
)  # fmt: skip
def test_each_keyword_means_what_it_means_to_jsonschema(rule: dict[str, Any]) -> None:
    quick, slow = compiled(rule), Draft202012Validator(rule)
    verdicts = set()
    for value in (*OTHERS, [[]], [[], []], [[[], []]], {"kind": 1}, {"kind": "x"}):
        assert quick(value) is slow.is_valid(value), value
        verdicts.add(quick(value))
    assert verdicts == {True, False}


@pytest.mark.parametrize(
    "rule",
    [
        {"uniqueItems": True},
        {"items": {"format": "date"}},
        {"type": "number"},
        {"const": []},
        {"items": False},
        {"additionalProperties": {"type": "null"}},
        {"$ref": "other.json#/$defs/a"},
        {"$ref": "#/$defs/a"},
    ],
    ids=json.dumps,
)
def test_a_schema_it_does_not_know_whole_is_refused(rule: dict[str, Any]) -> None:
    with pytest.raises(UnknownSchemaError):
        compiled(rule)


def test_a_valid_message_never_reaches_jsonschema(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(_name: str) -> Any:
        raise AssertionError("asked")

    monkeypatch.setattr(protocol, "_validator", never)
    protocol.check("policy-query", battle_query())


def test_jsonschema_has_the_last_word_on_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocol, "_quick", lambda _name: lambda _value: False)
    protocol.check("policy-query", battle_query())
    with pytest.raises(protocol.QueryError, match="not a policy-query: /candidates type"):
        protocol.check("policy-query", battle_query(candidates="secret"))


def test_a_session_ends_and_answers_the_same_with_and_without_the_compiled_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = [battle_query(query_id=1), preview_query(query_id=2), battle_query(query_id=3)]
    bad = battle_query(query_id=4, candidates="secret")

    def played(folder: str) -> list[Any]:
        (tmp_path / folder).mkdir()
        return [
            session(make_worker(tmp_path / folder), line(hello()), *(line(q) for q in queries))
            for queries in (good, [*good, bad])
        ]

    # each reply also says how long it took: the one thing that may differ
    monkeypatch.setattr("time.perf_counter", lambda: 0.0)
    compiled_form = played("a")
    monkeypatch.setattr(protocol, "_quick", lambda _name: lambda _value: False)
    assert played("b") == compiled_form
    assert len(compiled_form[0][1]) == 4
    assert compiled_form[0] != compiled_form[1]
