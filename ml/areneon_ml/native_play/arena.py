"""The row arena of the native play host as ``EncodedQuery`` objects (ADR-032, step MC-6, #1537).

The Rust host encodes every parked row into pinned buffers (``RowArena`` in
``crates/areneon-loop/src/encode.rs``); the policy inference takes ``EncodedQuery``. This module
reads one into the other. ``ArenaQuerySource`` implements the driver's ``QuerySource``.

Single source of the layout: ``RowArena::tensors`` in ``encode.rs`` (names, dtypes, order, strides,
``Per``). ``TENSORS`` below restates it as data and ``tests/ml/native_play/test_arena.py`` checks it
against that Rust source text (and the MC-8 slice adds an assert in the Rust tests); the strides are
derived from the encoder's ``Layout`` widths exactly as there:

    mon_cat   int64    row        MAX_ROWS * len(layout.mon_cat)
    mon_num   float32  row        MAX_ROWS * len(layout.mon_num)
    field_cat int64    row        len(layout.field_cat)
    field_num float32  row        len(layout.field_num)
    cand_cat  int64    candidate  SLOTS * len(layout.cand_cat)
    cand_tok  int64    candidate  SLOTS * len(layout.cand_tok)
    team_tok  int64    candidate  max_picks
    pending   float32  candidate  1
    cand_num  float32  candidate  SLOTS * len(layout.cand_num)   (only with a feature set)

``MAX_ROWS`` is not repeated here: it is the ``mon_cat`` stride over its column count. A row's
``mon_*`` hold ``mon_rows`` written token rows (own first) then zero padding; only those are read.
The tensors are zero-copy views of the arena (``torch.frombuffer`` over the addresses, fixed for the
host's life), so they are valid until the row's half-wave is ``apply``-ed and parked again.
A layout with threat or foe priority rows (``thr_*``, ``foe_*``) has no place in the arena and is
refused.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from typing import Any

import torch

from areneon_ml.model.candidates import SLOTS
from areneon_ml.model.encoder import EncodedQuery, Layout
from areneon_ml.native_play.host import DriverError

# (name, dtype, per), in the order of ``RowArena::tensors``.
TENSORS: tuple[tuple[str, str, str], ...] = (
    ("mon_cat", "int64", "row"),
    ("mon_num", "float32", "row"),
    ("field_cat", "int64", "row"),
    ("field_num", "float32", "row"),
    ("cand_cat", "int64", "candidate"),
    ("cand_tok", "int64", "candidate"),
    ("team_tok", "int64", "candidate"),
    ("pending", "float32", "candidate"),
)
# The one buffer an encoder with a feature set adds, after the others.
FEATURE_TENSOR: tuple[str, str, str] = ("cand_num", "float32", "candidate")
TENSOR_FIELDS = 6  # name, dtype, address, capacity, stride, per
_DTYPES: dict[str, tuple[Any, torch.dtype]] = {
    "int64": (ctypes.c_int64, torch.int64),
    "float32": (ctypes.c_float, torch.float32),
}


class ArenaError(DriverError):
    """The arena does not have the layout the encoder implies, or a row does not fit it."""


def tensors_for(layout: Layout) -> tuple[tuple[str, str, str], ...]:
    """The buffers of an arena of ``layout``, in the order of ``RowArena::tensors``."""
    return (*TENSORS, FEATURE_TENSOR) if layout.cand_num else TENSORS


def expected_strides(layout: Layout, max_picks: int, max_rows: int) -> dict[str, int]:
    """The stride of each buffer in values, as ``RowArena::tensors`` computes it."""
    strides = {
        "mon_cat": max_rows * len(layout.mon_cat),
        "mon_num": max_rows * len(layout.mon_num),
        "field_cat": len(layout.field_cat),
        "field_num": len(layout.field_num),
        "cand_cat": SLOTS * len(layout.cand_cat),
        "cand_tok": SLOTS * len(layout.cand_tok),
        "team_tok": max_picks,
        "pending": 1,
    }
    if layout.cand_num:
        strides["cand_num"] = SLOTS * len(layout.cand_num)
    return strides


class _Half:
    """One half-wave's buffers as flat tensors; the caller checked the shape of ``tensors``."""

    def __init__(self, tensors: Sequence[Sequence[Any]], strides: dict[str, int]) -> None:
        self.flat: dict[str, torch.Tensor] = {}
        self.blocks: dict[str, int] = {}
        table = (*TENSORS, FEATURE_TENSOR)[: len(strides)]
        for found, (name, dtype, per) in zip(tensors, table, strict=True):
            f_name, f_dtype, address, capacity, stride, f_per = found
            if (f_name, f_dtype, f_per) != (name, dtype, per):
                raise ArenaError("a buffer's name, dtype or indexing is not the expected one")
            if stride != strides[name] or stride < 1:
                raise ArenaError("a buffer's stride is not the one the layout implies")
            if capacity % stride != 0:
                raise ArenaError("a buffer's capacity is not a whole number of blocks")
            ctype, torch_dtype = _DTYPES[dtype]
            if capacity > 0 and (address == 0 or address % ctypes.sizeof(ctype) != 0):
                raise ArenaError("a buffer's address is null or misaligned")
            self.blocks[name] = capacity // stride
            if capacity == 0:
                self.flat[name] = torch.empty(0, dtype=torch_dtype)
            else:
                array = (ctype * capacity).from_address(address)
                self.flat[name] = torch.frombuffer(array, dtype=torch_dtype)


class ArenaQuerySource:
    """The driver's ``QuerySource`` over the host's row arena.

    ``tensors_of(half)`` is the binding's ``row_tensors`` (``RustHostPort.row_tensors``); the
    addresses never change, so each half-wave is read once and cached. The views point into the
    host's memory: this object and every query it returned must not outlive the host.
    """

    def __init__(
        self,
        tensors_of: Callable[[int], Sequence[Sequence[Any]]],
        layout: Layout,
        max_picks: int,
        max_rows: int | None = None,
    ) -> None:
        if layout.thr_cat or layout.foe_cat:
            raise ArenaError("the arena holds no threat or priority rows")
        self._tensors_of = tensors_of
        self._layout = layout
        self._max_picks = max_picks
        self._max_rows = max_rows
        self._halves: dict[int, _Half] = {}

    def _half(self, half: int) -> _Half:
        if half not in self._halves:
            tensors = self._tensors_of(half)
            if len(tensors) != len(tensors_for(self._layout)) or any(
                len(t) != TENSOR_FIELDS for t in tensors
            ):
                raise ArenaError("the arena does not hold the expected buffers")
            max_rows = self._max_rows
            if max_rows is None:  # the host's own MAX_ROWS: the mon_cat stride over its columns
                width = len(self._layout.mon_cat)
                max_rows = tensors[0][4] // width if width else 0
            strides = expected_strides(self._layout, self._max_picks, max_rows)
            if max_rows < 1 or strides["mon_cat"] != tensors[0][4]:
                raise ArenaError("the arena's token rows do not fit the layout")
            self._max_rows = max_rows
            self._halves[half] = _Half(tensors, strides)
        return self._halves[half]

    def queries(self, half: int, rows: Sequence[Any]) -> list[EncodedQuery]:
        arena = self._half(half)
        return [self._query(arena, row) for row in rows]

    def _query(self, arena: _Half, row: Any) -> EncodedQuery:
        ordinal, count, offset = row.ordinal, row.candidates, row.offset
        mon_rows = row.mon_rows
        rows_held = min(arena.blocks[n] for n in ("mon_cat", "mon_num", "field_cat", "field_num"))
        if ordinal is None or not 0 <= ordinal < rows_held:
            raise ArenaError("a row's ordinal is not in the arena")
        held = min(arena.blocks[n] for n, _, per in tensors_for(self._layout) if per == "candidate")
        if offset < 0 or count < 1 or offset + count > held:
            raise ArenaError("a row's candidates are not in the arena")
        if not 1 <= mon_rows <= (self._max_rows or 0) or not 0 <= row.n_own <= mon_rows:
            raise ArenaError("a row's token rows do not fit the arena")
        layout = self._layout
        flat = arena.flat

        max_rows = self._max_rows or 0

        def tokens(name: str, columns: int) -> torch.Tensor:
            start = ordinal * max_rows * columns
            return flat[name][start : start + mon_rows * columns].view(mon_rows, columns)

        def single(name: str, columns: int) -> torch.Tensor:
            return flat[name][ordinal * columns : (ordinal + 1) * columns]

        mon_cat = tokens("mon_cat", len(layout.mon_cat))
        mon_num = tokens("mon_num", len(layout.mon_num))
        field_cat = single("field_cat", len(layout.field_cat))
        field_num = single("field_num", len(layout.field_num))

        def block(name: str, stride: int) -> torch.Tensor:
            return flat[name][offset * stride : (offset + count) * stride]

        cand_width = (len(layout.cand_cat), len(layout.cand_tok))
        numbers = len(layout.cand_num)
        return EncodedQuery(
            kind="preview" if row.preview else "battle",
            n_own=row.n_own,
            mon_cat=mon_cat,
            mon_num=mon_num,
            field_cat=field_cat,
            field_num=field_num,
            cand_cat=block("cand_cat", SLOTS * cand_width[0]).view(count, SLOTS, cand_width[0]),
            cand_tok=block("cand_tok", SLOTS * cand_width[1]).view(count, SLOTS, cand_width[1]),
            team_tok=block("team_tok", self._max_picks).view(count, self._max_picks),
            pending=block("pending", 1),
            cand_num=(
                block("cand_num", SLOTS * numbers).view(count, SLOTS, numbers) if numbers else None
            ),
        )
