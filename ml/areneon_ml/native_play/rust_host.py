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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from areneon_ml.native_play.host import BufferHandle, DriverError, RowInfo, Waited

SEAT_POLICY = 0
SEAT_ACTOR_RULE = 1
SEAT_RANDOM_LEGAL = 2
SEATS = 2
SEAT_CODES = (SEAT_POLICY, SEAT_ACTOR_RULE, SEAT_RANDOM_LEGAL)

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
)

PlanRow = tuple[int, str, int, str, list[int], list[str], list[int], int | None]

ROW_FIELDS = 8
PLACE_FIELDS = 4
WAITED_FIELDS = 3


class BindingShapeError(DriverError):
    """The binding returned a tuple of another shape than ``core.rs`` documents."""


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
        raise PlanError("a seat code is 0, 1 or 2")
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

    def advance(self, half: int) -> bool:
        return bool(self.host.advance(half))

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
        self.host.apply(half)

    def take_records(self) -> list[Any]:
        return list(self.host.take_records())

    def stats(self) -> dict[str, int]:
        found = list(self.host.stats())
        if [name for name, _ in found] != list(STATS_FIELDS):
            raise BindingShapeError("stats do not hold the documented fields in order")
        if any(type(value) is not int or value < 0 for _, value in found):
            raise BindingShapeError("a stats field is not a non-negative whole number")
        return dict(found)
