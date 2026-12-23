"""The subset of queries the native encoder takes (ADR-033 step A3), as the Python reference
states it.

The Rust encoder (``crates/areneon-observe-core/src/encoder/``) is bit-equal with ``Encoder`` /
``EncoderSession`` on the queries both can read, for the option-less encoder configuration. Where
the
two would differ, both refuse the same way: a record ``{"class", "message", "line"}`` and never a
guess. The reducer's own subset (``scripts/native_reducer_subset.py``) applies to every line fed. On
top of it:

* a fixed capacity Rust holds and the reference does not bound is refused before the encoder reads
  the query, with ``CapacityOverflow`` naming the field: more than ``MAX_CANDIDATES`` candidates,
  more
  than ``MAX_REQUEST_POKEMON`` Pokemon in the last request's ``side.pokemon``, more than
  ``MAX_REQUEST_ACTIVES`` entries in its ``active`` list, more than ``MAX_REQUEST_MOVES`` moves in
  one of them (a test holds the four equal to ``encoder/mod.rs``);
* a tensor value that is not finite is refused (``EncodingError``, ``NOT_FINITE``);
* any other exception the reference raises on a query is the crash refusal ``CRASH``.

Option sets are another module's subset (``scripts/native_encoder_options.py``): the native encoder
reads the option-less configuration, and a ``Mode`` reads each query as ``value_only`` and adds the
whole-query digest to a record.

Under the ``candidate_features`` option (``probe-outcome/1``, step A6; ``probe-damage/1`` and
``/2``, step A5b) the query's
``candidate_features`` must have the closed shape of the contract (``feature_shape_ok``: every field
and no other, each of its type and range, every array within its bound, no ``probe-damage/3``
array); any other shape is the crash refusal ``CRASH``, checked after the lines are fed and before
the capacities, as the native driver does. An encoder without the option reads no such shape.

The records are as the harness states them: ``{"index", "value"}`` with the encoded query as the
SHA-256 of each tensor's exact bytes (little endian, row major, ``int64`` and ``float32``), or
``{"index", "refusal"}``. A job is a list of queries read by one session: a query whose log extends
the lines already fed feeds only the new lines, any other starts a fresh reducer
(``EncoderSession``).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from areneon_ml.model.candidates import UnsupportedCandidate
from areneon_ml.model.encoder import (
    EncodedQuery,
    Encoder,
    EncoderConfig,
    EncodingError,
)
from areneon_ml.model.features import array_names
from areneon_ml.model.gamedata import GameDataError
from areneon_ml.model.options import feature_set, sheet_set
from areneon_ml.model.query_digest import query_digest
from areneon_ml.reducer import ReducerError
from areneon_ml.reducer.reducer import ChannelReducer

from scripts.native_reducer_subset import (
    CRASH_MESSAGE,
    CapacityOverflow,
    _bound,
    _construction_refusal,
    _outside,
    _overflow,
    _refusal,
    _unsupported,
    truthy,
)

CRASH = "encoder: a query the reference cannot take"
NOT_FINITE = "a feature value is not finite"
OVERFLOW = "encoder: capacity {} exceeded"
# The Rust capacities of ``encoder/mod.rs`` the reference does not have.
MAX_CANDIDATES = 1024
MAX_REQUEST_POKEMON = 16
MAX_REQUEST_ACTIVES = 4
MAX_REQUEST_MOVES = 16

# The harness option-less configuration (``native_observation_ref.HARNESS_ENCODER``), repeated
# here so this module does not import torch-free code through the harness reference.
HARNESS_CONFIG = EncoderConfig(
    volatile_buckets=4,
    condition_buckets=4,
    max_moves=4,
    max_team=6,
    max_picks=4,
    stat_scale=500.0,
    turn_scale=100.0,
)

REQUEST = "|request|"

# The closed shape of ``candidate_features`` (the policy-query contract's ``CandidateFeatures``), as
# ``crates/areneon-observe/src/feature_rows.rs`` reads it. A check is ``("int", low, high)``,
# ``("bool",)``, ``("word",)``, ``("enum", names)`` or one of the first and third made nullable.
_DAMAGE_REASONS = ("query_kind", "random_effect", "scenario_rule_table", "history_unknown")
_ALL_REASONS = (
    "query_kind",
    "random_effect",
    "scenario_rule_table",
    "unqueueable",
    "fractional_priority",
    "history_unknown",
)
_PPM = ("int", 0, 1_000_000)
_DAMAGE = {
    "mean_ppm": _PPM,
    "max_ppm": _PPM,
    "min_ppm": _PPM,
    "ohko_rolls": ("null_int", 0, 16),
}
_PRIORITY = ("int", -9999, 9999)
_WORD = re.compile(r"[a-z0-9]{1,64}")
_HASH = re.compile(r"[0-9a-f]{64}")
# array name: (bound, shared fields, computed fields, reasons of an unsupported row)
FEATURE_ARRAYS: dict[str, tuple[int, dict[str, Any], dict[str, Any], tuple[str, ...]]] = {
    "rows": (
        128,
        {"slot": ("int", 0, 3), "move": ("int", 1, 9), "target": ("int", 1, 9), "mega": ("bool",)},
        _DAMAGE,
        _DAMAGE_REASONS,
    ),
    "threats": (
        512,
        {"own": ("int", 0, 5), "mega": ("bool",), "foe": ("int", 1, 9), "move": ("word",)},
        _DAMAGE,
        _DAMAGE_REASONS,
    ),
    "speeds": (
        128,
        {"own": ("int", 0, 5), "mega": ("bool",), "foe": ("int", 1, 9)},
        {"relation": ("enum", ("own_first", "tie", "foe_first"))},
        _ALL_REASONS,
    ),
    "own_priorities": (
        128,
        {"slot": ("int", 0, 3), "move": ("int", 1, 9), "mega": ("bool",)},
        {"priority": _PRIORITY},
        _ALL_REASONS,
    ),
    "foe_priorities": (
        128,
        {"foe": ("int", 1, 9), "move": ("word",)},
        {"priority": _PRIORITY},
        _ALL_REASONS,
    ),
    "outcomes": (
        1024,
        {
            "slot": ("int", 0, 3),
            "move": ("int", 1, 9),
            "target": ("int", -9, 9),
            "mega": ("bool",),
            "action": ("enum", ("switch", "move")),
            "foe_move": ("null_word",),
            "assumed": ("bool",),
        },
        {
            "precondition": ("enum", ("passes", "fails", "chance")),
            "precondition_ppm": _PPM,
            "hit_ppm": _PPM,
            "success_ppm": _PPM,
        },
        _DAMAGE_REASONS,
    ),
}


def _value_ok(check: tuple[Any, ...], value: Any) -> bool:
    kind = check[0]
    if kind in ("null_int", "null_word") and value is None:
        return True
    if kind in ("int", "null_int"):
        return type(value) is int and check[1] <= value <= check[2]
    if kind == "bool":
        return type(value) is bool
    if kind in ("word", "null_word"):
        return isinstance(value, str) and _WORD.fullmatch(value) is not None
    return isinstance(value, str) and value in check[1]


def _row_ok(row: Any, shared: dict[str, Any], computed: dict[str, Any], reasons: Any) -> bool:
    if not isinstance(row, dict):
        return False
    if row.get("kind") == "computed":
        fields = {**shared, **computed}
    elif row.get("kind") == "unsupported":
        fields = {**shared, "reason": ("enum", reasons)}
    else:
        return False
    if set(row) != {"kind", *fields}:
        return False
    return all(_value_ok(check, row[name]) for name, check in fields.items())


def feature_shape_ok(features: Any) -> bool:  # noqa: PLR0911
    """Whether ``candidate_features`` has the closed shape the native driver reads."""
    if not isinstance(features, dict):
        return False
    if not set(features) <= {"feature_set", "feature_set_hash", *FEATURE_ARRAYS}:
        return False
    if not isinstance(features.get("feature_set"), str):
        return False
    digest = features.get("feature_set_hash")
    if not isinstance(digest, str) or _HASH.fullmatch(digest) is None:
        return False
    if "rows" not in features:
        return False
    for name, (bound, shared, computed, reasons) in FEATURE_ARRAYS.items():
        if name not in features:
            continue
        rows = features[name]
        if not isinstance(rows, list) or len(rows) > bound:
            return False
        if not all(_row_ok(row, shared, computed, reasons) for row in rows):
            return False
    return True


# The closed shape of ``opponent_sheet`` (the contract's ``OpponentSheet``), as
# ``crates/areneon-observe/src/sheet_block.rs`` reads it. A slot count has no lower bound here: a
# block with too few slots is the encoder's own refusal.
SHEET_MAX_SLOTS = 8
SHEET_MAX_ENTRIES = 8
_SHEET_FIELD_SOURCES = ("sheet", "revealed", "predicted", "unknown")
_SHEET_BROUGHT_SOURCES = ("revealed", "predicted", "unknown")
_SHEET_KINDS = ("engine-sheet", "belief", "revealed-only", "oracle-diagnostic")
_SHEET_REFUSALS = (
    "reader_flagged",
    "team_size",
    "species_not_in_prior",
    "forme_not_in_prior",
    "brought_exceeds_picked",
    "disguise_assignments_exceeded",
    "evidence_has_no_support",
    "legality_redraws_exhausted",
    "empty_distribution",
    "disguise_unsettled",
)
_SHEET_ENTRY_PPM = ("int", 1, 1_000_000)
# An entry id is hashed (a nature) or looked up; the native hash takes 55 bytes at most.
_SHEET_ID = re.compile(r"[a-z0-9]{1,55}")


def _sheet_entry_ok(entry: Any, weight: str, nullable: bool) -> bool:
    if not isinstance(entry, dict) or set(entry) != {"id", weight}:
        return False
    ident = entry["id"]
    if ident is None:
        id_ok = nullable
    else:
        id_ok = isinstance(ident, str) and _SHEET_ID.fullmatch(ident) is not None
    return id_ok and _value_ok(_SHEET_ENTRY_PPM, entry[weight])


def _sheet_field_ok(field: Any, name: str) -> bool:
    last = "slots_known" if name == "moves" else "other_ppm"
    if not isinstance(field, dict) or set(field) != {"source", "entries", last}:
        return False
    entries = field["entries"]
    if type(field["source"]) is not str or field["source"] not in _SHEET_FIELD_SOURCES:
        return False
    if not isinstance(entries, list) or len(entries) > SHEET_MAX_ENTRIES:
        return False
    weight = "inclusion_ppm" if name == "moves" else "ppm"
    if not all(_sheet_entry_ok(e, weight, name == "item") for e in entries):
        return False
    return _value_ok(("int", 0, 4) if name == "moves" else _PPM, field[last])


def _sheet_slot_ok(slot: Any) -> bool:
    names = {"species", "brought_ppm", "brought_source", "item", "ability", "nature", "moves"}
    if not isinstance(slot, dict) or set(slot) != names:
        return False
    return (
        _value_ok(("word",), slot["species"])
        and _value_ok(_PPM, slot["brought_ppm"])
        and type(slot["brought_source"]) is str
        and slot["brought_source"] in _SHEET_BROUGHT_SOURCES
        and all(
            _sheet_field_ok(slot[name], name) for name in ("item", "ability", "nature", "moves")
        )
    )


def sheet_shape_ok(sheet: Any) -> bool:  # noqa: PLR0911
    """Whether ``opponent_sheet`` has the closed shape the native driver reads."""
    if not isinstance(sheet, dict) or set(sheet) != {"source", "slots"}:
        return False
    source, slots = sheet["source"], sheet["slots"]
    if not isinstance(source, dict) or not {"kind", "hash"} <= set(source) <= {
        "kind",
        "hash",
        "refusal",
    }:
        return False
    if type(source["kind"]) is not str or source["kind"] not in _SHEET_KINDS:
        return False
    if not isinstance(source["hash"], str) or _HASH.fullmatch(source["hash"]) is None:
        return False
    refusal = source.get("refusal", _SHEET_REFUSALS[0])
    if type(refusal) is not str or refusal not in _SHEET_REFUSALS:
        return False
    if not isinstance(slots, list) or len(slots) > SHEET_MAX_SLOTS:
        return False
    return all(_sheet_slot_ok(slot) for slot in slots)


def empty_features(options: Any) -> dict[str, Any]:
    """The ``candidate_features`` of a query that has no candidates, under an encoder with the
    option: no rows and every array the set carries empty (``probe-damage/1``: the rows alone;
    ``/2``: and the four arrays; ``probe-outcome/1``: and the outcomes)."""
    named = feature_set(options)
    assert named is not None
    return {
        "feature_set": named.feature_set,
        "feature_set_hash": named.feature_set_hash,
        "rows": [],
        **{name: [] for name in array_names(named.feature_set)},
    }


def decision_kind(raw: str) -> str | None:
    """The observation kind a channel's ``|request|`` line is encoded as, or None for a wait
    request.

    The channel jobs encode every request that asks the player for a decision; a request the
    reducer reads as a wait is no decision (the encoder refuses it, which the hand cases hold).
    """
    try:
        body = json.loads(raw[len(REQUEST) :])
    except ValueError:
        return "battle"
    if not isinstance(body, dict):
        return "battle"
    if truthy(body.get("wait")):
        return None
    return "preview" if truthy(body.get("teamPreview")) else "battle"


def last_request(log: Sequence[str]) -> str | None:
    found = [line for line in log if line.startswith(REQUEST)]
    return found[-1] if found else None


def capacity_field(candidates: Sequence[Any], raw: str | None) -> str | None:
    """The Rust capacity the query exceeds, or None. Checked after the lines are fed."""
    if len(candidates) > MAX_CANDIDATES:
        return "candidates"
    if raw is None:
        return None
    body = json.loads(raw[len(REQUEST) :])
    pokemon = body["side"].get("pokemon", [])
    if len(pokemon) > MAX_REQUEST_POKEMON:
        return "roster"
    actives = body.get("active", [])
    if len(actives) > MAX_REQUEST_ACTIVES:
        return "actives"
    if any(len(active["moves"]) > MAX_REQUEST_MOVES for active in actives):
        return "moves"
    return None


def _digest(tensor: torch.Tensor) -> dict[str, Any]:
    flat = tensor.contiguous().reshape(-1)
    size = flat.numel() * flat.element_size()
    data = ctypes.string_at(flat.data_ptr(), size) if size else b""
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def encoded_value(encoded: EncodedQuery) -> dict[str, Any]:
    return {
        "kind": encoded.kind,
        "n_own": encoded.n_own,
        "tensors": {name: _digest(t) for name, t in sorted(encoded.tensors().items())},
    }


def _refusal_record(index: int, name: str, message: str, line: int | None) -> dict[str, Any]:
    return {"index": index, "refusal": {"class": name, "message": message, "line": line}}


@dataclass(frozen=True)
class Mode:
    """How a session reads its queries: ``value_only`` encodes each as ``encode(query,
    value_only=True)``; ``digests`` adds the whole-query digest (``query_sha256``) to the ``value``
    of a record."""

    value_only: bool = False
    digests: bool = False


class Session:
    """``EncoderSession`` with the reducer's subset guards on every line fed."""

    def __init__(self, encoder: Encoder, mode: Mode | None = None) -> None:
        mode = mode or Mode()
        self.encoder = encoder
        self.value_only = mode.value_only
        self.digests = mode.digests
        self._key: tuple[Any, Any] | None = None
        self._reducer: ChannelReducer | None = None
        self._fed: list[str] = []
        self._last: str | None = None

    def _reset(self) -> None:
        self._reducer = None
        self._fed = []
        self._last = None

    def _start(self, player: str, team: list[dict[str, Any]]) -> dict[str, Any] | None:
        vocab = self.encoder.game.vocabulary
        early = _construction_refusal(player, team, vocab)
        if early is None:
            try:
                self._reducer = ChannelReducer(player, team, vocab)
            except ReducerError as error:
                early = _refusal(0, error, 0)
        if early is not None:
            self._reset()
            return early["refusal"]  # type: ignore[no-any-return]
        self._key = (player, team)
        self._fed = []
        self._last = None
        return None

    def _feed(self, raw: str, player: str, index: int) -> dict[str, Any] | None:
        """The refusal of one line, or None (``reducer_records``' loop body)."""
        assert self._reducer is not None
        why = _outside(raw, player)
        if why is not None:
            return _unsupported(index, why)["refusal"]  # type: ignore[no-any-return]
        _bound(self._reducer)
        try:
            self._reducer.feed(raw)
        except ReducerError as error:
            return _refusal(index, error, index)["refusal"]  # type: ignore[no-any-return]
        except CapacityOverflow as overflow:
            return _overflow(index, overflow.field)["refusal"]  # type: ignore[no-any-return]
        except Exception:
            return _unsupported(index, CRASH_MESSAGE)["refusal"]  # type: ignore[no-any-return]
        return None

    def encode(self, position: int, query: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR0911
        """The record of one query."""
        observation = query["observation"]
        log = observation["log"]
        player, team = observation["player"], observation["team"]["team"]
        fed = len(self._fed)
        if self._reducer is None or self._key != (player, team) or log[:fed] != self._fed:
            early = self._start(player, team)
            if early is not None:
                return {"index": position, "refusal": early}
            fed = 0
        for at in range(fed, len(log)):
            raw = log[at]
            refusal = self._feed(raw, player, at)
            if refusal is not None:
                self._reset()
                return {"index": position, "refusal": refusal}
            self._fed.append(raw)
            if raw.startswith(REQUEST):
                self._last = raw
        assert self._reducer is not None
        sent = query.get("candidate_features")
        if (
            sent is not None
            and feature_set(self.encoder.config.options) is not None
            and not feature_shape_ok(sent)
        ):
            self._reset()
            return _refusal_record(position, "Unsupported", CRASH, None)
        sheet = query.get("opponent_sheet")
        if (
            sheet is not None
            and sheet_set(self.encoder.config.options) is not None
            and not sheet_shape_ok(sheet)
        ):
            self._reset()
            return _refusal_record(position, "Unsupported", CRASH, None)
        field = capacity_field(query["candidates"], self._last)
        if field is not None:
            self._reset()
            return _refusal_record(position, "CapacityOverflow", OVERFLOW.format(field), None)
        try:
            encoded = self.encoder._encode_state(
                query, self._reducer.state, self._last, self.value_only
            )
            if not all(bool(torch.isfinite(t.float()).all()) for t in encoded.tensors().values()):
                raise EncodingError(NOT_FINITE)
        except (EncodingError, UnsupportedCandidate, GameDataError) as error:
            self._reset()
            # The committed records hold the class: every kind of EncodingError has one name.
            encoding = isinstance(error, EncodingError)
            name = EncodingError.__name__ if encoding else type(error).__name__
            return _refusal_record(position, name, str(error), None)
        except Exception:
            self._reset()
            return _refusal_record(position, "Unsupported", CRASH, None)
        value = encoded_value(encoded)
        if self.digests:
            value["query_sha256"] = query_digest(encoded)
        return {"index": position, "value": value}


def make_query(
    kind: str,
    player: str,
    team: list[dict[str, Any]],
    log: list[str],
    candidates: Any,
) -> dict[str, Any]:
    """A query (a hand case may add ``candidate_features`` / ``opponent_sheet`` keys to it)."""
    return {
        "observation": {"kind": kind, "player": player, "log": log, "team": {"team": team}},
        "candidates": [{"choice": c, "pending": p} for c, p in candidates],
    }


def channel_records(
    encoder: Encoder,
    player: str,
    team: list[dict[str, Any]],
    lines: list[str],
    mode: Mode | None = None,
) -> Iterator[dict[str, Any]]:
    """Every decision request of one channel, each as the query its prefix makes (no candidates).

    A refusal ends the stream, as the reducer gate's does.
    """
    session = Session(encoder, mode)
    for index, raw in enumerate(lines):
        if not raw.startswith(REQUEST):
            continue
        kind = decision_kind(raw)
        if kind is None:
            continue
        query = make_query(kind, player, team, lines[: index + 1], [])
        if feature_set(encoder.config.options) is not None:
            # A feature set reads rows: a channel query has no candidates to need any.
            query["candidate_features"] = empty_features(encoder.config.options)
        record = session.encode(index, query)
        yield record
        if "refusal" in record:
            return


def query_records(
    encoder: Encoder,
    queries: list[dict[str, Any]],
    mode: Mode | None = None,
) -> Iterator[dict[str, Any]]:
    """The queries of one job read by one session, each its own record (a refusal does not end
    it)."""
    session = Session(encoder, mode)
    for position, query in enumerate(queries):
        yield session.encode(position, query)
