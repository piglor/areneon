"""The accept path of a contract check, compiled once from the schema itself.

``jsonschema`` walks the schema again for each message, which costs more than the network's encoder.
``compiled`` turns the same schema into nested functions that answer only "is this valid". It
answers as ``jsonschema``'s Draft 2020-12 validator does for every value JSON can hold; the tests
hold the two to each other on real messages and on thousands of broken ones. It knows the keywords
our contracts use and refuses a schema with any other, so a new keyword is never passed over in
silence.

It says yes or no and nothing else. A message it refuses goes to ``jsonschema``, which finds the
errors and has the last word (``protocol.check``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

Check = Callable[[Any], bool]

#: Keywords that say nothing about validity (``discriminator`` only names the field that tells the
#: branches of a ``oneOf`` apart; every branch is still tried).
_NOTES = frozenset({"$schema", "$id", "$defs", "title", "description", "discriminator"})


class UnknownSchemaError(ValueError):
    """The schema uses something this compiler does not know."""


def _is_integer(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and value.is_integer())


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


_TYPES: dict[str, Check] = {
    "array": lambda value: isinstance(value, list),
    "boolean": lambda value: isinstance(value, bool),
    "integer": _is_integer,
    "null": lambda value: value is None,
    "object": lambda value: isinstance(value, dict),
    "string": lambda value: isinstance(value, str),
}


def _type(names: Any) -> Check:
    names = names if isinstance(names, list) else [names]
    if not all(isinstance(name, str) and name in _TYPES for name in names):
        raise UnknownSchemaError("type")
    checks = [_TYPES[name] for name in names]
    if len(checks) == 1:
        return checks[0]
    return lambda value: any(check(value) for check in checks)


def _one_of_values(allowed: list[Any]) -> Check:
    """``enum`` and ``const``: for JSON true is not 1, although Python calls them equal."""
    if not all(value is None or isinstance(value, str | int) for value in allowed):
        raise UnknownSchemaError("enum")

    def check(value: Any) -> bool:
        return any(
            value == one and isinstance(value, bool) == isinstance(one, bool) for one in allowed
        )

    return check


def _minimum(limit: Any) -> Check:
    return lambda value: not (_is_number(value) and value < limit)


def _maximum(limit: Any) -> Check:
    return lambda value: not (_is_number(value) and value > limit)


def _min_size(kind: type[str] | type[list[Any]]) -> Callable[[Any], Check]:
    return lambda limit: lambda value: not isinstance(value, kind) or len(value) >= limit


def _max_size(kind: type[str] | type[list[Any]]) -> Callable[[Any], Check]:
    return lambda limit: lambda value: not isinstance(value, kind) or len(value) <= limit


def _pattern(text: Any) -> Check:
    search = re.compile(text).search
    return lambda value: not isinstance(value, str) or search(value) is not None


#: The keywords that hold a number, a length or a pattern, each for its own type of value only.
_LIMITS: dict[str, Callable[[Any], Check]] = {
    "minimum": _minimum,
    "maximum": _maximum,
    "minLength": _min_size(str),
    "maxLength": _max_size(str),
    "minItems": _min_size(list),
    "maxItems": _max_size(list),
    "pattern": _pattern,
}
_KNOWN = (
    _NOTES
    | _LIMITS.keys()
    | {"type", "const", "enum", "$ref", "oneOf", "items", "required", "properties"}
    | {"additionalProperties"}
)


class _Compiler:
    def __init__(self, root: dict[str, Any]) -> None:
        self.definitions = root.get("$defs", {})
        self.made: dict[str, Check] = {}

    def reference(self, ref: Any) -> Check:
        """A definition of the same schema. It may use itself, so it is looked up when asked."""
        prefix, _, name = ref.rpartition("/")
        if prefix != "#/$defs" or name not in self.definitions:
            raise UnknownSchemaError("$ref")
        if name not in self.made:

            def later(value: Any) -> bool:
                return self.made[name](value)

            self.made[name] = later
            self.made[name] = self.schema(self.definitions[name])
        return self.made[name]

    def object(self, schema: dict[str, Any]) -> Check:
        required = tuple(schema.get("required", ()))
        properties = {
            name: self.schema(found) for name, found in schema.get("properties", {}).items()
        }
        more = schema.get("additionalProperties", True)
        if not isinstance(more, bool):
            raise UnknownSchemaError("additionalProperties")

        def check(value: Any) -> bool:
            if not isinstance(value, dict):
                return True
            for name in required:
                if name not in value:
                    return False
            for name, found in value.items():
                one = properties.get(name)
                if one is None:
                    if not more:
                        return False
                elif not one(found):
                    return False
            return True

        return check

    def items(self, schema: Any) -> Check:
        one = self.schema(schema)

        def check(value: Any) -> bool:
            if not isinstance(value, list):
                return True
            for item in value:  # noqa: SIM110 -- a generator costs a third more here
                if not one(item):
                    return False
            return True

        return check

    def one_of(self, schemas: list[Any]) -> Check:
        branches = [self.schema(schema) for schema in schemas]
        return lambda value: sum(branch(value) for branch in branches) == 1

    def schema(self, schema: Any) -> Check:
        if not isinstance(schema, dict):
            raise UnknownSchemaError("a schema that is no object")
        if unknown := sorted(set(schema) - _KNOWN):
            raise UnknownSchemaError(unknown[0])
        checks: list[Check] = []
        if "type" in schema:
            checks.append(_type(schema["type"]))
        if "const" in schema:
            checks.append(_one_of_values([schema["const"]]))
        if "enum" in schema:
            checks.append(_one_of_values(schema["enum"]))
        checks += [_LIMITS[word](limit) for word, limit in schema.items() if word in _LIMITS]
        if "$ref" in schema:
            checks.append(self.reference(schema["$ref"]))
        if "oneOf" in schema:
            checks.append(self.one_of(schema["oneOf"]))
        if schema.keys() & {"required", "properties", "additionalProperties"}:
            checks.append(self.object(schema))
        if "items" in schema:
            checks.append(self.items(schema["items"]))
        if len(checks) == 1:
            return checks[0]

        def check(value: Any) -> bool:
            for one in checks:  # noqa: SIM110 -- a generator costs a third more here
                if not one(value):
                    return False
            return True

        return check


def compiled(schema: dict[str, Any]) -> Check:
    """The check of ``schema``; ``UnknownSchemaError`` for a schema it does not know whole."""
    return _Compiler(schema).schema(schema)
