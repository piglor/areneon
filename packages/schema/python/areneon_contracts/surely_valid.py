"""A quick check made from a schema definition that says "surely valid" or "ask the whole check".

``jsonschema`` looks up every reference and builds a validator again for every value, which is
slow for a block of many small objects. ``quick_check`` turns a definition into plain functions
once. Its yes is a verdict: whatever it accepts, the schema accepts. Its no is none: a value
``jsonschema`` would accept too can get one (``1.0`` for an integer), so the caller then asks
``jsonschema``, which also words the refusal.

It knows the few forms ``_check`` lists and reads every keyword of a rule. For anything else,
in the rule or in what it refers to, there is no quick check at all (``None``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

Check = Callable[[Any], bool]

_REFERENCE = "#/$defs/"
#: A length without a limit in the schema.
_NO_LIMIT = 1 << 62


class _UnknownRuleError(Exception):
    """The schema says something this module does not read."""


def _only(rule: dict[str, Any], *keywords: str) -> None:
    if not set(rule) <= {"description", *keywords}:
        raise _UnknownRuleError


def _whole(value: Any) -> int:
    if type(value) is not int:
        raise _UnknownRuleError
    return value


def _reference(definitions: dict[str, Any], rule: dict[str, Any], inside: tuple[str, ...]) -> Check:
    _only(rule, "$ref")
    target = rule["$ref"]
    if type(target) is not str or not target.startswith(_REFERENCE):
        raise _UnknownRuleError
    name = target.removeprefix(_REFERENCE)
    if name in inside or name not in definitions:  # a definition that holds itself has no end
        raise _UnknownRuleError
    return _check(definitions, definitions[name], (*inside, name))


def _enum(rule: dict[str, Any]) -> Check:
    _only(rule, "enum")
    words = rule["enum"]
    if type(words) is not list or any(type(word) is not str for word in words):
        raise _UnknownRuleError
    allowed = frozenset(words)
    return lambda value: type(value) is str and value in allowed


def _integer(rule: dict[str, Any]) -> Check:
    _only(rule, "type", "minimum", "maximum")
    low, high = _whole(rule.get("minimum")), _whole(rule.get("maximum"))
    # `type() is`: True is an int to Python, and no integer to JSON Schema.
    return lambda value: type(value) is int and low <= value <= high


def _string(rule: dict[str, Any]) -> Check:
    _only(rule, "type", "pattern", "minLength", "maxLength")
    low, high = _whole(rule.get("minLength", 0)), _whole(rule.get("maxLength", _NO_LIMIT))
    pattern = rule.get("pattern", "")
    if type(pattern) is not str:
        raise _UnknownRuleError
    try:
        search = re.compile(pattern).search  # as jsonschema applies a pattern
    except re.error:
        raise _UnknownRuleError from None
    return lambda value: (
        type(value) is str and low <= len(value) <= high and search(value) is not None
    )


def _string_or_null(rule: dict[str, Any]) -> Check:
    text = _string(rule)
    return lambda value: value is None or text(value)


def _array(definitions: dict[str, Any], rule: dict[str, Any], inside: tuple[str, ...]) -> Check:
    _only(rule, "type", "items", "minItems", "maxItems")
    low, high = _whole(rule.get("minItems", 0)), _whole(rule.get("maxItems", _NO_LIMIT))
    item = _check(definitions, rule.get("items"), inside)
    return lambda value: type(value) is list and low <= len(value) <= high and all(map(item, value))


def _object(definitions: dict[str, Any], rule: dict[str, Any], inside: tuple[str, ...]) -> Check:
    _only(rule, "type", "properties", "required", "additionalProperties")
    properties, listed = rule.get("properties"), rule.get("required", [])
    if rule.get("additionalProperties") is not False or type(properties) is not dict:
        raise _UnknownRuleError
    if type(listed) is not list or any(
        type(name) is not str or name not in properties for name in listed
    ):
        raise _UnknownRuleError
    names, required = frozenset(properties), frozenset(listed)
    checks = [(name, _check(definitions, entry, inside)) for name, entry in properties.items()]

    def check(value: Any) -> bool:
        if type(value) is not dict or not required <= value.keys() <= names:
            return False
        return all(name not in value or valid(value[name]) for name, valid in checks)

    return check


def _check(definitions: dict[str, Any], rule: Any, inside: tuple[str, ...]) -> Check:
    if type(rule) is not dict:
        raise _UnknownRuleError
    if "$ref" in rule:
        return _reference(definitions, rule, inside)
    if "enum" in rule:
        return _enum(rule)
    kind = rule.get("type")
    if kind in ("object", "array"):
        return (_object if kind == "object" else _array)(definitions, rule, inside)
    alone = {"integer": _integer, "string": _string}
    if type(kind) is str and kind in alone:
        return alone[kind](rule)
    if kind == ["string", "null"]:
        return _string_or_null(rule)
    raise _UnknownRuleError


def quick_check(definitions: dict[str, Any], rule: Any) -> Check | None:
    """The quick check of ``rule``, whose references point into ``definitions``; None if it says
    anything this module does not read."""
    try:
        return _check(definitions, rule, ())
    except _UnknownRuleError:
        return None
