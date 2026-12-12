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
from typing import Any

from areneon_ml.native_play.host import BufferHandle, DriverError, RowInfo, Waited

ROW_FIELDS = 8
PLACE_FIELDS = 4
WAITED_FIELDS = 3


class BindingShapeError(DriverError):
    """The binding returned a tuple of another shape than ``core.rs`` documents."""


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
        return dict(self.host.stats())
