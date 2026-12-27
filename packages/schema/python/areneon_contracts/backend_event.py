"""Reader for the backend event log (ADR-031 section 4; ``BackendEvent``).

The log is one JCS line per event, a hash chain: ``prev`` is the SHA-256 of the previous line's
JCS bytes (64 zeros for the first), ``seq`` counts from 0. The reader checks every line against
the contract and recomputes what the profile cannot say: canonical bytes, the chain, time,
generation and attempt order, the fields each kind needs and forbids, a taint naming only earlier
generations, and a clear naming only generations that are tainted and uncleared. The TS reader of
``@areneon/differential`` refuses the same logs.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Sequence
from typing import Any

from areneon_contracts.contracts import ContractError, jcs, sha256_hex, validate

GENESIS = "0" * 64
#: What each kind may carry beyond the common fields, and the causes it allows.
_CAUSES = {
    "ledger": {"shadow_difference", "reference_limit", "check_difference"},
    "taint": {"shadow_difference", "check_difference"},
    "clear": {"owner_decision"},
    "mode": {
        "consecutive_differences",
        "owner_decision",
        "operator_off",
        "arm_single_difference",
        "canary_failure",
        "host_failure",
        "check_overdue",
        "check_difference",
    },
    "check": {"declared", "dropped", "recorded"},
}
_FIELD = {
    "ledger": "admission_hash",
    "taint": "generations",
    "clear": "generations",
    "mode": "backend_mode",
    "check": "state_hash",
}
_OPTIONAL = ("admission_hash", "generations", "backend_mode", "state_hash")


class BackendEventError(ValueError):
    """A log the reader refuses."""


def line_hash(event: dict[str, Any]) -> str:
    """SHA-256 of one event's JCS bytes: the ``prev`` of the next line and the head after it."""
    return sha256_hex(jcs(event))


def event_line(event: dict[str, Any]) -> str:
    """The log line of an event (no newline)."""
    return jcs(event).decode("utf-8")


def _check_event(event: dict[str, Any]) -> None:
    kind = event["kind"]
    if event["cause"] not in _CAUSES[kind]:
        raise BackendEventError(f"a {kind} event does not take that cause")
    for field in _OPTIONAL:
        if (field in event) != (field == _FIELD[kind]):
            raise BackendEventError(
                f"a {kind} event carries {_FIELD[kind]} and no other kind's field"
            )
    if kind in ("taint", "clear"):
        gens = event["generations"]
        if not all(a < b for a, b in itertools.pairwise(gens)):
            raise BackendEventError("generations must be sorted and unique")
    if kind == "taint" and any(g >= event["generation"] for g in event["generations"]):
        raise BackendEventError("a taint names earlier generations only")
    if kind == "clear" and any(g >= event["generation"] for g in event["generations"]):
        raise BackendEventError("a clear names earlier generations only")
    owner = event["cause"] == "owner_decision"
    if "journal" in event and not owner:
        raise BackendEventError("only an owner_decision names a journal")
    if kind == "mode" and not owner and event["backend_mode"] != "showdown":
        raise BackendEventError("that cause switches to showdown")


def _check_way_back(event: dict[str, Any], causes: set[str]) -> None:
    """A switch to native after the check with the run's own model (``causes``: those so far)."""
    if event["kind"] != "mode" or event["backend_mode"] != "native":
        return
    if "check_difference" in causes:
        raise BackendEventError(
            "a run whose model check found a difference does not go back to native"
        )
    if "check_overdue" in causes and "journal" not in event:
        raise BackendEventError(
            "the way back to native after an overdue check names the journal of the "
            "owner's decision"
        )


def read_backend_events(
    events: Sequence[dict[str, Any]], lines: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """Read an event list (already parsed): the schema, the chain and the order rules."""
    out: list[dict[str, Any]] = []
    tainted: set[int] = set()
    causes: set[str] = set()
    prev = GENESIS
    for i, event in enumerate(events):
        try:
            validate("backend-event", event)
        except ContractError as exc:
            raise BackendEventError(str(exc)) from exc
        if lines is not None and jcs(event).decode("utf-8") != lines[i]:
            raise BackendEventError("an event line is not canonical (RFC 8785)")
        if event["seq"] != i:
            raise BackendEventError("seq must count from 0, one per line")
        if event["prev"] != prev:
            raise BackendEventError(
                "prev must be the hash of the previous line (zeros for the first)"
            )
        if out:
            last = out[-1]
            if event["at"] < last["at"]:
                raise BackendEventError("time must not go back")
            if (event["generation"], event["attempt"]) < (last["generation"], last["attempt"]):
                raise BackendEventError("generation and attempt must not go back")
        _check_event(event)
        _check_way_back(event, causes)
        causes.add(event["cause"])
        if event["kind"] == "taint":
            tainted.update(event["generations"])
        elif event["kind"] == "clear":
            if not set(event["generations"]) <= tainted:
                raise BackendEventError("a clear names only generations that are tainted")
            tainted.difference_update(event["generations"])
        prev = line_hash(event)
        out.append(event)
    return out


def read_backend_event_log(text: str) -> list[dict[str, Any]]:
    """Read the log's text: one canonical JSON line per event, each ending with a newline."""
    if text == "":
        return []
    if not text.endswith("\n"):
        raise BackendEventError("the event log ends with a newline")
    lines = text[:-1].split("\n")
    events: list[dict[str, Any]] = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError as exc:
            raise BackendEventError("an event line is not JSON") from exc
        if not isinstance(value, dict):
            raise BackendEventError("an event line is an object")
        events.append(value)
    return read_backend_events(events, lines)


def backend_event_log_text(events: Iterable[dict[str, Any]]) -> str:
    """The log text of events: their canonical lines, each with a newline."""
    return "".join(event_line(e) + "\n" for e in events)


def log_head(events: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The chain head: the last event's position and line hash (``None`` for an empty log)."""
    if not events:
        return None
    return {"seq": events[-1]["seq"], "hash": line_hash(events[-1])}


def uncleared_taints(events: Sequence[dict[str, Any]]) -> frozenset[int]:
    """The generations tainted and not cleared (adoption refuses a lineage that holds one)."""
    tainted: set[int] = set()
    for event in events:
        if event["kind"] == "taint":
            tainted.update(event["generations"])
        elif event["kind"] == "clear":
            tainted.difference_update(event["generations"])
    return frozenset(tainted)


def check_clear_heads(events: Sequence[dict[str, Any]], heads: Iterable[dict[str, Any]]) -> None:
    """Every ``clear`` needs its head journaled outside the run; none may disagree with the log."""
    journaled = {h["seq"]: h["hash"] for h in heads}
    for seq, digest in journaled.items():
        if seq >= len(events) or line_hash(events[seq]) != digest:
            raise BackendEventError("a journaled head does not match the log (rollback or fork)")
    for event in events:
        if event["kind"] == "clear" and event["seq"] not in journaled:
            raise BackendEventError("a clear needs its chain head journaled")


def reconcile(
    existing: Sequence[dict[str, Any]], staged: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The staged events (a committed generation's) still to append, idempotent by seq and hash.

    Staged events already in the log (same seq, same line) are skipped; the rest must continue
    the chain. An event at a logged position with another line is a conflict.
    """
    todo: list[dict[str, Any]] = []
    for event in staged:
        seq = event["seq"]
        if seq < len(existing):
            if line_hash(existing[seq]) != line_hash(event):
                raise BackendEventError("a staged event conflicts with the logged one at its seq")
            continue
        todo.append(event)
    read_backend_events([*existing, *todo])
    return todo
