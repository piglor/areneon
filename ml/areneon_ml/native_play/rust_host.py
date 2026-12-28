"""The Python adapter over the PyO3 host binding (ADR-032, step MC-6, #1537).

``areneon_loop_py.Host`` returns tuples of words and integers (``core.rs`` of
``crates/areneon-loop-py``: ``RowTuple``, ``TensorTuple``) and the addresses of its buffers;
the driver (``host.py``) expects
``RowInfo``, ``Waited`` and ``BufferHandle`` and a writable float32 ``memoryview`` of the answers.
``RustHostPort`` is that conversion and nothing else; it holds no state of its own.

The row tuple is ``(role, bucket, slot, seat, request_seq, candidates, offset, place)`` where
``place`` is ``None`` when the host encodes no rows and ``(ordinal, mon_rows, n_own, preview)``
otherwise (``RowTuple`` of the MC-2 binding). Any other shape is refused.
"""

from __future__ import annotations

import ctypes
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from areneon_ml.native_play.host import BufferHandle, DriverError, RowInfo, Waited

SEAT_POLICY = 0
SEAT_ACTOR_RULE = 1
SEAT_RANDOM_LEGAL = 2
SEAT_DAMAGE_AWARE = 3
SEATS = 2
SEAT_CODES = (SEAT_POLICY, SEAT_ACTOR_RULE, SEAT_RANDOM_LEGAL, SEAT_DAMAGE_AWARE)

# The names ``stats()`` of the binding returns, in order (``stats_pairs`` of ``core.rs``):
# counts, then the phase timers in nanoseconds.
STATS_FIELDS = (
    "games_started",
    "games_finished",
    "policy_decisions",
    "scripted_decisions",
    "refusals",
    "advances",
    "live_slots",
    "total_slots",
    "advances_under_quarter",
    "engine_ns",
    "reducer_encoder_ns",
    "sampler_ns",
    "sheet_build_ns",
)

PlanRow = tuple[int, str, int, str, list[int], list[str], list[int], int | None]

ROW_FIELDS = 8
PLACE_FIELDS = 4
WAITED_FIELDS = 3


SEAT_REPORT_KEYS = frozenset({"plan_index", "seat", "counts", "routing", "shadow"})
SEAT_COUNT_KEYS = frozenset(
    {
        "decisions",
        "preview_decisions",
        "scored_decisions",
        "queries",
        "probe_runs",
        "unsupported_queries",
        "reader_fallbacks",
        "assumed_set_fallbacks",
        "epsilon_plays",
        "probe_refusals",
    }
)
SEAT_ROUTING_KEYS = frozenset({"native", "unadmitted", "abstained"})
SEAT_SHADOW_KEYS = frozenset({"decisions", "sampled", "equal", "reference_errors", "differences"})


class BindingHostError(DriverError):
    """The binding's ``HostError``: a failed attempt, with the rule it states (never a value)."""


RETIRED_ADVANCE = "half {half}: advance while retired"
"""The binding's message (``HostError::State``, host.rs) for ``advance`` on a half-wave retired from
the start; the binding raises one untyped ``HostError``, so this is matched exactly and pinned to
the Rust source by ``tests/ml/native_play/test_rust_host_plan.py``."""


def _stated(error: Exception) -> Exception:
    """The binding's ``HostError`` as a driver error keeping its message; others as they are."""
    return BindingHostError(str(error)) if type(error).__name__ == "HostError" else error


class BindingShapeError(DriverError):
    """The binding returned a tuple of another shape than ``core.rs`` documents."""


class SeatRouting(TypedDict):
    """How a seat's routed probe answered: native, not admitted by the ledger, abstained."""

    native: int
    unadmitted: int
    abstained: dict[str, int]


class SeatReport(TypedDict):
    """One game's native damage-aware seat (``GameReport::to_json``): integers and words only.

    ``counts`` are the scorer's counts, ``shadow`` the ADR-031 shadow check (differences by number).
    """

    plan_index: int
    seat: str
    counts: dict[str, int]
    routing: SeatRouting
    shadow: dict[str, int]


def _int_map(value: Any, keys: frozenset[str] | None) -> dict[str, int]:
    if not isinstance(value, Mapping) or (keys is not None and set(value) != keys):
        raise BindingShapeError("a seat report holds an object of another shape")
    if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in value.values()):
        raise BindingShapeError("a seat report holds a count that is not a non-negative integer")
    return {str(k): v for k, v in value.items()}


def seat_report(text: str) -> SeatReport:
    """One ``seat_reports`` entry of the binding as a typed report; any other shape is refused."""
    try:
        found = json.loads(text)
    except ValueError as error:
        raise BindingShapeError("a seat report is not JSON") from error
    if not isinstance(found, Mapping) or set(found) != SEAT_REPORT_KEYS:
        raise BindingShapeError("a seat report has an unknown set of fields")
    routing = found["routing"]
    if not isinstance(routing, Mapping) or set(routing) != SEAT_ROUTING_KEYS:
        raise BindingShapeError("a seat report's routing has an unknown set of fields")
    plan_index, seat = found["plan_index"], found["seat"]
    if not isinstance(plan_index, int) or isinstance(plan_index, bool) or seat not in ("p1", "p2"):
        raise BindingShapeError("a seat report names no plan index or seat")
    return {
        "plan_index": plan_index,
        "seat": seat,
        "counts": _int_map(found["counts"], SEAT_COUNT_KEYS),
        "routing": {
            "native": _int_map({"n": routing["native"]}, None)["n"],
            "unadmitted": _int_map({"n": routing["unadmitted"]}, None)["n"],
            "abstained": _int_map(routing["abstained"], None),
        },
        "shadow": _int_map(found["shadow"], SEAT_SHADOW_KEYS),
    }


class PlanError(DriverError):
    """A plan entry the binding would refuse: an unknown seat code or a misfit baseline seed."""


@dataclass(frozen=True)
class PlanEntry:
    """A plan entry before it is handed to the binding."""

    index: int
    seed: str
    attempt: int
    ledger_hash: str
    team_indices: Sequence[int]
    team_hashes: Sequence[str]
    seats: Sequence[int]
    baseline_seed: int | None = None


def plan_row(entry: PlanEntry) -> PlanRow:
    """One plan entry as the binding's eight-tuple, refusing what ``plan_of`` refuses."""
    seats = entry.seats
    if len(seats) != SEATS or any(code not in SEAT_CODES for code in seats):
        raise PlanError("a seat code is 0, 1, 2 or 3")
    seed = entry.baseline_seed
    if (SEAT_RANDOM_LEGAL in seats) != (seed is not None):
        raise PlanError("a baseline seed is given exactly when a seat is 2 (random-legal)")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise PlanError("a baseline seed is an unsigned 32-bit integer")
    return (
        entry.index,
        entry.seed,
        entry.attempt,
        entry.ledger_hash,
        list(entry.team_indices),
        list(entry.team_hashes),
        list(seats),
        seed,
    )


def row_info(row: Sequence[Any]) -> RowInfo:
    """One ``RowTuple`` of the binding as the driver's ``RowInfo``."""
    if len(row) != ROW_FIELDS:
        raise BindingShapeError("a row tuple has an unknown number of fields")
    role, bucket, slot, seat, request_seq, candidates, offset, place = row
    if place is not None and len(place) != PLACE_FIELDS:
        raise BindingShapeError("a row's place has an unknown number of fields")
    ordinal, mon_rows, n_own, preview = place if place is not None else (None, 0, 0, False)
    return RowInfo(
        role=role,
        bucket=bucket,
        slot=slot,
        seat=seat,
        request_seq=request_seq,
        candidates=candidates,
        offset=offset,
        ordinal=ordinal,
        mon_rows=mon_rows,
        n_own=n_own,
        preview=bool(preview),
    )


def float_view(address: int, count: int) -> memoryview:
    """A writable float32 view (format ``f``) of ``count`` values at ``address``, without a copy."""
    if count < 0:
        raise BindingShapeError("an answer length cannot be negative")
    if count > 0 and (address == 0 or address % ctypes.sizeof(ctypes.c_float) != 0):
        raise BindingShapeError("an answer buffer's address is null or misaligned")
    array = (ctypes.c_float * count).from_address(address)
    view: memoryview = memoryview(array).cast("B").cast("f")  # type: ignore[assignment]
    return view


class RustHostPort:
    """The ``HostPort`` of the driver over an ``areneon_loop_py.Host`` (or a stub of its shapes)."""

    def __init__(self, host: Any) -> None:
        self.host = host
        self._advanced: set[int] = set()

    def advance(self, half: int) -> bool:
        """Refill the half-wave; ``False`` when it has nothing left to play.

        That includes a half-wave with no games from the start: a wave of one or two games has one
        slot, and the host builds its second half-wave retired and refuses calls on it.
        """
        first = half not in self._advanced
        self._advanced.add(half)
        try:
            return bool(self.host.advance(half))
        except Exception as error:
            if first and str(error) == RETIRED_ADVANCE.format(half=half):
                return False
            raise _stated(error) from error

    def wait(self, half: int) -> Waited:
        found = self.host.wait(half)
        if len(found) != WAITED_FIELDS:
            raise BindingShapeError("a wait result has an unknown number of fields")
        rows, answer_len, live = found
        return Waited(rows=rows, answer_len=answer_len, live=live)

    def rows(self, half: int) -> list[RowInfo]:
        return [row_info(row) for row in self.host.rows(half)]

    def answers(self, half: int) -> memoryview:
        address, length = self.host.answers(half)
        return float_view(address, length)

    def buffer(self, half: int) -> BufferHandle:
        address, capacity = self.host.buffer(half)
        return BufferHandle(address=address, capacity=capacity)

    def row_tensors(self, half: int) -> list[tuple[str, str, int, int, int, str]]:
        """The half-wave's row buffers as ``TensorTuple`` tuples (``arena.py`` reads them)."""
        return [tuple(t) for t in self.host.row_tensors(half)]

    def apply(self, half: int) -> None:
        try:
            self.host.apply(half)
        except Exception as error:
            raise _stated(error) from error

    def take_records(self) -> list[Any]:
        return list(self.host.take_records())

    def stats(self) -> dict[str, int]:
        found = list(self.host.stats())
        if [name for name, _ in found] != list(STATS_FIELDS):
            raise BindingShapeError("stats do not hold the documented fields in order")
        if any(type(value) is not int or value < 0 for _, value in found):
            raise BindingShapeError("a stats field is not a non-negative whole number")
        return dict(found)

    def seat_reports(self) -> list[SeatReport]:
        """The native damage-aware seats of the finished games, once both half-waves retired."""
        return [seat_report(text) for text in self.host.seat_reports()]
