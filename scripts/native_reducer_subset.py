"""The subset of channels the native reducer reads (ADR-033 step A2e), as the Python reference
states it. The Illusion machinery and the engine's ``|showteam|`` sheet are inside it (A2e-2).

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
* a capacity the Rust state holds fixed and the reference does not bound is refused at the line that
  first exceeds it, with the record Rust emits (``CapacityOverflow`` naming the field): more than
  ``ROSTER_CAPACITY`` roster entries of a side (an own team included), more than
  ``MOVES_CAPACITY`` moves in one sheet entry or one own set (a test holds both equal to
  ``crates/areneon-observe-core/src/capacity.rs``), more than ``LISTED_CAPACITY`` Pokemon listed by
  one request (refused once the 17th is applied), and more than ``PAIRS_CAPACITY`` Illusion
  pairs at once (``feed.rs``; an opponent can hold six and the own side more, so a hand-written
  channel reaches it). A roster entry or pair is refused where the reference adds it (the roster
  and the pair table are bounded containers that raise there), not after the line returns, as
  Rust refuses at the push: a later reference error on the same line (a bad hit-point field) never
  replaces it;
* a line the reference crashes on in any other way (the ``|swap|`` position ``chr`` cannot take,
  a request that lists fewer Pokemon than the position a twin is shown in) is a crash refusal.

A team the reference cannot construct from refuses at index 0 with line 0 (a construction has no
line).
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Iterator
from typing import Any

from areneon_ml.reducer import ReducerError, Vocabulary
from areneon_ml.reducer import sheet as _sheet
from areneon_ml.reducer.reducer import ChannelReducer

NONASCII_MESSAGE = "reducer: a character outside the supported subset"
DIGITS_MESSAGE = "reducer: a number of more than 15 digits is outside the supported subset"
BODY_MESSAGE = "reducer: request JSON outside the supported subset"
SHAPE_MESSAGE = "reducer: request shape the reference cannot take"
CRASH_MESSAGE = "reducer: a line the reference cannot take"

# The Rust capacities the reference does not have (``capacity.rs`` ``ROSTER`` and ``MOVES``).
ROSTER_CAPACITY = 12
MOVES_CAPACITY = 8
LISTED_CAPACITY = 16  # Pokemon one request lists (``feed.rs`` ``LISTED``)
PAIRS_CAPACITY = 6  # Illusion pairs held at once, both sides together (``feed.rs`` ``PAIRS``)
MOVES_FIELD = 4  # the moves of a packed sheet entry
OVERFLOW_MESSAGE = "reducer: capacity {} exceeded"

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


def char_ok(char: str) -> bool:
    code = ord(char)
    return PRINTABLE_LOW <= code <= PRINTABLE_HIGH or any(
        low <= code <= high for low, high in _EXTRA
    )


def _class_range(low: int, high: int) -> str:
    return f"\\U{low:08x}-\\U{high:08x}"


# ``char_ok`` for a whole line at once: one class of the same ranges, so the regex engine reads the
# line and not one Python call per character (a test holds the two equal on every code point).
_LINE_OK = re.compile(
    "["
    + _class_range(PRINTABLE_LOW, PRINTABLE_HIGH)
    + "".join(_class_range(low, high) for low, high in _EXTRA)
    + "]*"
)


def line_outside_subset(raw: str) -> str | None:
    """The refusal of a line before the reference reads it, or None."""
    if _LINE_OK.fullmatch(raw) is None:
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


class CapacityOverflow(Exception):
    """A Rust fixed capacity the reference does not have; ``field`` is Rust's ``Field::name``."""

    def __init__(self, field: str) -> None:
        super().__init__(field)
        self.field = field


_reference_pokemon = _sheet._pokemon


def _capped_pokemon(fields: list[str], vocab: Vocabulary, raw: str) -> _sheet.SheetMon:
    """``sheet._pokemon``, refusing an entry of more than ``MOVES_CAPACITY`` moves as Rust does.

    Rust resolves the moves in order and fails when the move after the last one it can keep is
    pushed, so the reference reads the entry cut to one move past the capacity (every earlier
    refusal, the empty-move check aside, is then the same) and the overflow comes if it passes.
    """
    moves = fields[MOVES_FIELD] if len(fields) > MOVES_FIELD else ""
    names = moves.split(",")
    if len(names) > MOVES_CAPACITY and "" not in names:
        cut = list(fields)
        cut[MOVES_FIELD] = ",".join(names[: MOVES_CAPACITY + 1])
        _reference_pokemon(cut, vocab, raw)
        raise CapacityOverflow("moves")
    return _reference_pokemon(fields, vocab, raw)


_sheet._pokemon = _capped_pokemon


class _BoundedRoster(list[Any]):
    """A roster that refuses the entry past ``ROSTER_CAPACITY`` where it is appended."""

    def append(self, item: Any) -> None:
        if len(self) >= ROSTER_CAPACITY:
            raise CapacityOverflow("roster")
        super().append(item)


class _BoundedPairs(dict[Any, Any]):
    """The Illusion pair table, refusing a pair past ``PAIRS_CAPACITY`` where it is added."""

    def __setitem__(self, key: Any, value: Any) -> None:
        if key not in self and len(self) >= PAIRS_CAPACITY:
            raise CapacityOverflow("roster")
        super().__setitem__(key, value)


_reference_apply_request_mon = ChannelReducer._apply_request_mon
_reference_request = ChannelReducer._request


def _counted_apply_request_mon(self: ChannelReducer, entry: object, line: Any) -> Any:
    """``_apply_request_mon``, refusing the entry past ``LISTED_CAPACITY`` once it has been applied.

    Rust applies each listed Pokemon in order and pushes it to a list of 16: the 17th is applied
    (so its own refusal comes first) and then does not fit.
    """
    result = _reference_apply_request_mon(self, entry, line)
    self._listed_count += 1  # type: ignore[attr-defined]
    if self._listed_count > LISTED_CAPACITY:  # type: ignore[attr-defined]
        raise CapacityOverflow("roster")
    return result


def _counting_request(self: ChannelReducer, line: Any) -> None:
    self._listed_count = 0  # type: ignore[attr-defined]
    _reference_request(self, line)


ChannelReducer._apply_request_mon = _counted_apply_request_mon  # type: ignore[method-assign,assignment]
ChannelReducer._request = _counting_request  # type: ignore[method-assign,assignment]


def _bound(reducer: ChannelReducer) -> None:
    """Put the bounded containers back (a handler may have rebuilt them) before a line is fed."""
    for side in (reducer.state.own, reducer.state.opponent):
        if not isinstance(side.roster, _BoundedRoster):
            side.roster = _BoundedRoster(side.roster)
    if not isinstance(reducer._pairs, _BoundedPairs):
        reducer._pairs = _BoundedPairs(reducer._pairs)


def _overflow(index: int, field: str) -> dict[str, Any]:
    return {
        "index": index,
        "refusal": {
            "class": "CapacityOverflow",
            "message": OVERFLOW_MESSAGE.format(field),
            "line": index,
        },
    }


def _construction_refusal(
    player: str, team: list[dict[str, Any]], vocab: Vocabulary
) -> dict[str, Any] | None:
    """The refusal Rust gives while it builds the own roster, or None.

    Rust builds each set in order, keeping at most ``MOVES_CAPACITY`` moves and ``ROSTER_CAPACITY``
    sets: the move after the last it can keep is resolved before the overflow, and the set after the
    last it can keep is built before it. Each set is read alone, cut to one move past the capacity,
    so every refusal before the overflow is the reference's own.
    """
    moves_of = [s.get("moves") if isinstance(s, dict) else None for s in team]
    if len(team) <= ROSTER_CAPACITY and not any(
        isinstance(m, list) and len(m) > MOVES_CAPACITY for m in moves_of
    ):
        return None
    for at, given in enumerate(team[: ROSTER_CAPACITY + 1]):
        moves = moves_of[at]
        long = isinstance(moves, list) and len(moves) > MOVES_CAPACITY
        cut = given
        if isinstance(moves, list) and long:
            cut = {**given, "moves": moves[: MOVES_CAPACITY + 1]}
        try:
            ChannelReducer(player, [cut], vocab)
        except ReducerError as error:
            return _refusal(0, error, 0)
        if long:
            return _overflow(0, "moves")
        if at == ROSTER_CAPACITY:
            return _overflow(0, "roster")
    return None


def _unsupported(index: int, message: str) -> dict[str, Any]:
    return {"index": index, "refusal": {"class": "Unsupported", "message": message, "line": index}}


def _refusal(index: int, error: ReducerError, line: int) -> dict[str, Any]:
    return {
        "index": index,
        "refusal": {"class": type(error).__name__, "message": str(error), "line": line},
    }


# A gate run reads far fewer distinct (line, seat) pairs than this; the bound keeps a long-lived
# process from holding every line it ever saw.
@functools.lru_cache(maxsize=1 << 20)
def _outside(raw: str, player: str) -> str | None:
    """The subset refusal of one line, or None.

    A pure function of the line and the seat (the gate reads the same corpus lines under every
    encoder and mode), so each answer is computed once per process."""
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

    A line outside the subset, or one the reference crashes on, is an ``Unsupported`` refusal at
    that line. A refused construction is a refusal at index 0.
    """
    early = _construction_refusal(player, team, vocab)
    if early is None:
        try:
            reducer = ChannelReducer(player, team, vocab)
        except ReducerError as error:
            early = _refusal(0, error, 0)
    if early is not None:
        yield early
        return
    for index, raw in enumerate(lines):
        why = _outside(raw, player)
        if why is not None:
            yield _unsupported(index, why)
            return
        _bound(reducer)
        try:
            reducer.feed(raw)
        except ReducerError as error:
            yield _refusal(index, error, index)
            return
        except CapacityOverflow as overflow:
            yield _overflow(index, overflow.field)
            return
        except Exception:
            yield _unsupported(index, CRASH_MESSAGE)
            return
        if raw.startswith("|request|"):
            yield {"index": index, "value": reducer.state.to_dict()}
    yield {"index": len(lines), "value": reducer.state.to_dict()}
