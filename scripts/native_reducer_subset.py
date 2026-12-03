"""The subset of channels the native reducer reads (ADR-033 step A2e), as the Python reference
states it.

The Rust reducer (``crates/areneon-observe-core/src/reducer/``) is bit-equal with
``ChannelReducer`` on
the channels both can read. Where the two would read a line differently, both refuse it the same
way: a
fixed ``Unsupported`` refusal at that line, after the records before it, never a guess. This
module is
the Python side of that contract, and the Rust driver
(``crates/areneon-observe/src/reducer_driver.rs``) holds the mirror of every rule here:

* a line holds only printable ASCII and the printable letters and quotes of Latin-1 supplement,
  Latin
  Extended-A (without U+0130, whose lower case is an ASCII letter) and U+2018..U+201F (Python's
  ``str.lower``, ``\\s``, ``\\d`` and ``repr`` then agree with Rust's);
* no run of 16 or more digits in a line (Rust reads integers into 64 bits);
* a ``|request|`` body is JSON both readers take the same way: no ``\\u`` escape, nesting at
  most 128,
  no fraction, exponent or ``-0``, no ``NaN``/``Infinity``, and it must parse (the reference's own
  "request is not JSON" refusal is therefore never reached);
* a request shape on which the reference raises an exception that is not a ``ReducerError`` (a
  missing
  key, a value of another type) is refused up front (``request_shape_refused``);
* the Illusion machinery (``|replace|``, the settle of a disguise, a Pokemon shown in a second
  position) and the engine's ``|showteam|`` are not ported in A2e-1: the line that would enter
  them is
  deferred;
* a line the reference crashes on in any other way (the ``|swap|`` position ``chr`` cannot take)
  is a
  crash refusal.

A team the reference cannot construct from refuses at index 0 with line 0 (a construction has no
line).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from areneon_ml.reducer import ReducerError, Vocabulary
from areneon_ml.reducer.reducer import ChannelReducer

NONASCII_MESSAGE = "reducer: a character outside the supported subset"
DIGITS_MESSAGE = "reducer: a number of more than 15 digits is outside the supported subset"
BODY_MESSAGE = "reducer: request JSON outside the supported subset"
SHAPE_MESSAGE = "reducer: request shape the reference cannot take"
CRASH_MESSAGE = "reducer: a line the reference cannot take"
DEFERRED_MESSAGE = "reducer: the Illusion and team-sheet machinery is outside this slice"

PRINTABLE_LOW, PRINTABLE_HIGH = 0x20, 0x7E
MAX_DEPTH = 128
# Printable, not whitespace, not a digit, and a lower case that stays outside ASCII.
_EXTRA = ((0xA1, 0xAC), (0xAE, 0xFF), (0x100, 0x12F), (0x131, 0x17F), (0x2018, 0x201F))
REQUEST_KEYS = frozenset(
    {
        "wait", "teamPreview", "forceSwitch", "maxChosenTeamSize", "active", "side", "noCancel",
        "update", "rqid",
    }
)  # fmt: skip
SIDE_KEYS = frozenset({"name", "id", "pokemon", "noCancel"})
POKEMON_KEYS = frozenset(
    {"ident", "details", "condition", "active", "stats", "moves", "baseAbility", "item", "pokeball",
     "ability", "commanding", "reviving"}
)  # fmt: skip
ACTIVE_KEYS = frozenset(
    {"moves", "maybeDisabled", "maybeLocked", "trapped", "maybeTrapped", "canMegaEvo",
     "canMegaEvoX", "canMegaEvoY"}
)  # fmt: skip
MOVE_KEYS = frozenset({"move", "id", "pp", "maxpp", "target", "disabled", "disabledSource"})
_DIGITS = re.compile(r"[0-9]{16}")


class _Deferred(Exception):
    """A line that would enter machinery A2e-1 does not port."""


def char_ok(char: str) -> bool:
    code = ord(char)
    return PRINTABLE_LOW <= code <= PRINTABLE_HIGH or any(
        low <= code <= high for low, high in _EXTRA
    )


def line_outside_subset(raw: str) -> str | None:
    """The refusal of a line before the reference reads it, or None."""
    if not all(char_ok(c) for c in raw):
        return NONASCII_MESSAGE
    if _DIGITS.search(raw):
        return DIGITS_MESSAGE
    return None


def _scan_body(body: str) -> bool:
    """Whether the characters outside strings hold a fraction, an exponent, a ``-0`` or a
    nesting too deep."""
    in_string = escaped = False
    depth = run = 0
    for at, char in enumerate(body):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                return True
        elif char in "]}":
            depth = max(0, depth - 1)
        elif char == "-" and body[at + 1 : at + 2] == "0" and not body[at + 2 : at + 3].isdigit():
            return True
        if char == "." or (char in "eE" and run > 0):
            return True
        run = run + 1 if "0" <= char <= "9" else 0
    return False


def _has_unicode_escape(body: str) -> bool:
    """Whether a string of the body holds an escape that starts ``\\u``."""
    in_string = escaped = False
    for char in body:
        if not in_string:
            in_string = char == '"'
        elif escaped:
            if char == "u":
                return True
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            in_string = False
    return False


def _refuse_constant(_: str) -> Any:
    raise ValueError("a JSON constant")


def body_outside_subset(body: str) -> bool:
    """Whether a request body is outside the JSON the two readers take alike (or does not parse)."""
    if _scan_body(body) or _has_unicode_escape(body):
        return True
    try:
        json.loads(body, parse_constant=_refuse_constant)
    except (ValueError, RecursionError):
        return True
    return False


def truthy(value: Any) -> bool:
    """Python truthiness of a parsed JSON value."""
    return bool(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _strict_entry(entry: dict[str, Any]) -> bool:
    """Whether the reference reads this request Pokemon without an exception that is not a
    refusal."""
    if not all(isinstance(entry.get(key), str) for key in ("ident", "details", "condition")):
        return False
    if "item" not in entry or not (entry["item"] is None or isinstance(entry["item"], str)):
        return False
    ability = entry.get("ability")
    if not (ability is None or isinstance(ability, str)):
        return False
    if not ability and not isinstance(entry.get("baseAbility"), str):
        return False
    stats = entry.get("stats")
    if not isinstance(stats, dict) or not all(_is_int(v) for v in stats.values()):
        return False
    moves = entry.get("moves")
    return isinstance(moves, list) and all(isinstance(m, str) for m in moves)


def _actives_refused(value: dict[str, Any], entries: list[Any]) -> bool:
    """Whether an ``active`` list holds a shape the reference cannot take (see
    ``request_shape_refused``)."""
    actives = value.get("active", [])
    if not isinstance(actives, list):
        return True
    for index, active in enumerate(actives):
        if not isinstance(active, dict) or set(active) - ACTIVE_KEYS or index >= len(entries):
            return False
        moves = active.get("moves")
        if not isinstance(moves, list):
            return True
        for move in moves:
            if not isinstance(move, dict) or set(move) - MOVE_KEYS:
                return False
            pp = move.get("pp")
            if isinstance(pp, bool) or (_is_int(pp) and not isinstance(move.get("id"), str)):
                return True
    return False


def _phase_named(value: dict[str, Any]) -> bool:
    return bool(
        truthy(value.get("wait"))
        or truthy(value.get("teamPreview"))
        or "forceSwitch" in value
        or "active" in value
    )


def request_shape_refused(body: str, seat: str) -> bool:
    """Whether the reader refuses the request shape up front.

    The reference would raise an exception that is not a ``ReducerError``. Evaluated after the
    shape refusals the
    reducer states itself, in its order: where the reducer states the refusal, this is False.
    """
    value = json.loads(body)
    side = _own_side(value, seat)
    if side is None:
        return False
    entries = side.get("pokemon", [])
    if not isinstance(entries, list):
        return True
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - POKEMON_KEYS:
            return False
    if not all(_strict_entry(entry) for entry in entries):
        return True
    return _actives_refused(value, entries)


def _own_side(value: Any, seat: str) -> dict[str, Any] | None:
    """The request's ``side`` when the reducer's own head checks pass, else None."""
    if not isinstance(value, dict) or set(value) - REQUEST_KEYS:
        return None
    side = value.get("side")
    if not isinstance(side, dict) or set(side) - SIDE_KEYS or side.get("id") != seat:
        return None
    return side if _phase_named(value) else None


class _SubsetReducer(ChannelReducer):
    """The reference reducer, with the machinery A2e-1 does not port raising ``_Deferred`` where
    it starts."""

    def _showteam(self, line: Any) -> None:
        raise _Deferred

    def _replace(self, line: Any) -> None:
        raise _Deferred

    def _settle(self, *args: Any) -> None:
        raise _Deferred

    def _bind(self, side: Any, name: str, details: Any, line: Any) -> Any:
        mon = super()._bind(side, name, details, line)
        letter = self._ref(line.args[0], line)[1]
        if (mon.fainted and not mon.own) or mon.active_slot not in (None, letter):
            raise _Deferred
        return mon


def _unsupported(index: int, message: str) -> dict[str, Any]:
    return {"index": index, "refusal": {"class": "Unsupported", "message": message, "line": index}}


def _refusal(index: int, error: ReducerError, line: int) -> dict[str, Any]:
    return {
        "index": index,
        "refusal": {"class": type(error).__name__, "message": str(error), "line": line},
    }


def _outside(raw: str, player: str) -> str | None:
    """The subset refusal of one line, or None."""
    why = line_outside_subset(raw)
    if why is not None:
        return why
    if raw == "|request":
        return BODY_MESSAGE
    if raw.startswith("|request|"):
        body = raw[len("|request|") :]
        if body_outside_subset(body):
            return BODY_MESSAGE
        if request_shape_refused(body, player):
            return SHAPE_MESSAGE
    return None


def reducer_records(
    player: str, lines: list[str], team: list[dict[str, Any]], vocab: Vocabulary
) -> Iterator[dict[str, Any]]:
    """The state after every ``|request|`` line and at the end; a refusal ends the stream.

    A line outside the subset, one that enters deferred machinery, or one the reference crashes
    on, is an
    ``Unsupported`` refusal at that line. A refused construction is a refusal at index 0.
    """
    try:
        reducer = _SubsetReducer(player, team, vocab)
    except ReducerError as error:
        yield _refusal(0, error, 0)
        return
    for index, raw in enumerate(lines):
        why = _outside(raw, player)
        if why is not None:
            yield _unsupported(index, why)
            return
        try:
            reducer.feed(raw)
        except ReducerError as error:
            yield _refusal(index, error, index)
            return
        except _Deferred:
            yield _unsupported(index, DEFERRED_MESSAGE)
            return
        except Exception:
            yield _unsupported(index, CRASH_MESSAGE)
            return
        if raw.startswith("|request|"):
            yield {"index": index, "value": reducer.state.to_dict()}
    yield {"index": len(lines), "value": reducer.state.to_dict()}
