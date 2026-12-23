"""The Rust row arena read into ``EncodedQuery``; the binding's tuples as driver types (MC-6)."""

from __future__ import annotations

import ctypes
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model.candidates import SLOTS
from areneon_ml.model.encoder import EncodedQuery, Encoder, Layout
from areneon_ml.native_play import arena as arena_module
from areneon_ml.native_play.arena import (
    FEATURE_TENSOR,
    TENSORS,
    ArenaError,
    ArenaQuerySource,
    expected_strides,
    tensors_for,
)
from areneon_ml.native_play.host import BufferHandle, DriverError, RowInfo, Waited
from areneon_ml.native_play.rust_host import (
    STATS_FIELDS,
    BindingShapeError,
    RustHostPort,
    float_view,
    row_info,
)

from tests.ml.model.support import TINY_ENCODER, game
from tests.ml.native_play.support import pool

REPO = Path(__file__).resolve().parents[3]
MAX_ROWS = (
    12  # the host's MAX_ROWS is the mon_cat stride over its columns; any value >= 2 * team fits
)


class CtypesArena:
    """Buffers laid out like ``RowArena`` (``encode.rs``); ``tuples`` is ``row_tensors``."""

    def __init__(
        self,
        encoder: Encoder,
        rows: int,
        candidates: int,
        max_rows: int = MAX_ROWS,
        layout: Layout | None = None,
    ) -> None:
        layout = layout or encoder.layout
        table = tensors_for(layout)
        picks = TINY_ENCODER.max_picks
        strides = expected_strides(layout, picks, max_rows)
        blocks = {n: rows if per == "row" else candidates for n, _, per in table}
        self.arrays: dict[str, Any] = {}
        self.tuples: list[tuple[str, str, int, int, int, str]] = []
        for name, dtype, per in table:
            ctype = ctypes.c_int64 if dtype == "int64" else ctypes.c_float
            capacity = blocks[name] * strides[name]
            array = (ctype * capacity)()
            self.arrays[name] = array
            self.tuples.append((name, dtype, ctypes.addressof(array), capacity, strides[name], per))
        self.strides = strides
        self.max_rows = max_rows

    def tensor(self, name: str) -> torch.Tensor:
        dtype = (
            torch.int64
            if name in ("mon_cat", "field_cat", "cand_cat", "cand_tok", "team_tok")
            else torch.float32
        )
        return torch.frombuffer(self.arrays[name], dtype=dtype)

    def write(self, query: EncodedQuery, ordinal: int, offset: int) -> RowInfo:
        s = self.strides
        count = int(query.pending.shape[0])
        mon_rows = int(query.mon_cat.shape[0])
        mon_cols, num_cols = query.mon_cat.shape[1], query.mon_num.shape[1]
        self.tensor("mon_cat")[
            ordinal * s["mon_cat"] : ordinal * s["mon_cat"] + mon_rows * mon_cols
        ] = query.mon_cat.reshape(-1)
        self.tensor("mon_num")[
            ordinal * s["mon_num"] : ordinal * s["mon_num"] + mon_rows * num_cols
        ] = query.mon_num.reshape(-1)
        self.tensor("field_cat")[ordinal * s["field_cat"] : (ordinal + 1) * s["field_cat"]] = (
            query.field_cat
        )
        self.tensor("field_num")[ordinal * s["field_num"] : (ordinal + 1) * s["field_num"]] = (
            query.field_num
        )
        for name in (n for n, _, _, _, _, per in self.tuples if per == "candidate"):
            self.tensor(name)[offset * s[name] : (offset + count) * s[name]] = getattr(
                query, name
            ).reshape(-1)
        return RowInfo(
            role=query.kind,
            bucket=384,
            slot=0,
            seat=0,
            request_seq=1,
            candidates=count,
            offset=offset,
            ordinal=ordinal,
            mon_rows=mon_rows,
            n_own=query.n_own,
            preview=query.kind == "preview",
        )


def encoder() -> Encoder:
    return Encoder(game(), TINY_ENCODER)


def fill(queries: list[EncodedQuery]) -> tuple[CtypesArena, list[RowInfo]]:
    total = sum(int(q.pending.shape[0]) for q in queries)
    arena = CtypesArena(encoder(), len(queries), total)
    rows, offset = [], 0
    for ordinal, query in enumerate(queries):
        rows.append(arena.write(query, ordinal, offset))
        offset += int(query.pending.shape[0])
    return arena, rows


def source(arena: CtypesArena, max_rows: int | None = None) -> ArenaQuerySource:
    return ArenaQuerySource(
        lambda half: arena.tuples, encoder().layout, TINY_ENCODER.max_picks, max_rows
    )


def test_roundtrip_is_bit_equal_for_the_committed_corpus() -> None:
    queries = pool()
    assert {q.kind for q in queries} == {"preview", "battle"}
    # Rows are parked in groups; the arena holds all of them at their ordinals and offsets.
    arena, rows = fill(queries)
    for max_rows in (None, MAX_ROWS):
        read = source(arena, max_rows).queries(0, rows)
        assert len(read) == len(queries)
        for want, got in zip(queries, read, strict=True):
            assert (got.kind, got.n_own) == (want.kind, want.n_own)
            for (name, a), (_, b) in zip(
                want.tensors().items(), got.tensors().items(), strict=True
            ):
                assert a.dtype == b.dtype, name
                assert a.shape == b.shape, name
                assert torch.equal(a, b), name


def feature_layout() -> Layout:
    return replace(encoder().layout, cand_num=("mean", "max", "min"))


def with_numbers(queries: list[EncodedQuery]) -> list[EncodedQuery]:
    """The queries with numbers of their own in every candidate slot."""
    out, start = [], 0
    for query in queries:
        count = int(query.pending.shape[0])
        size = count * SLOTS * 3
        numbers = torch.arange(start, start + size, dtype=torch.float32).view(count, SLOTS, 3)
        out.append(replace(query, cand_num=numbers))
        start += size
    return out


def test_the_numbers_of_a_feature_set_are_a_ninth_buffer() -> None:
    queries = with_numbers(pool()[:6])
    total = sum(int(q.pending.shape[0]) for q in queries)
    layout = feature_layout()
    arena = CtypesArena(encoder(), len(queries), total, layout=layout)
    assert [t[0] for t in arena.tuples] == [n for n, _, _ in (*TENSORS, FEATURE_TENSOR)]
    rows, offset = [], 0
    for ordinal, query in enumerate(queries):
        rows.append(arena.write(query, ordinal, offset))
        offset += int(query.pending.shape[0])
    read = ArenaQuerySource(lambda half: arena.tuples, layout, TINY_ENCODER.max_picks)
    for want, got in zip(queries, read.queries(0, rows), strict=True):
        assert want.tensors().keys() == got.tensors().keys()
        for name, a in want.tensors().items():
            assert torch.equal(a, got.tensors()[name]), name
    # Neither side reads the other's arena: with the numbers left out, or where none belong.
    with pytest.raises(ArenaError, match="expected buffers"):
        ArenaQuerySource(lambda half: arena.tuples[:8], layout, 4).queries(0, rows)
    with pytest.raises(ArenaError, match="expected buffers"):
        source(arena).queries(0, rows)


def test_tensors_are_views_of_the_arena() -> None:
    arena, rows = fill(pool()[:2])
    first = source(arena).queries(0, rows)[0]
    arena.tensor("pending")[rows[0].offset] = 7.0
    assert float(first.pending[0]) == 7.0


def test_layout_matches_rust_source() -> None:
    text = (REPO / "crates" / "areneon-loop" / "src" / "encode.rs").read_text(encoding="utf-8")
    body = text[text.index("pub fn tensors(&self)") :]
    body = body[: body.index("    /// The row's slices")]
    found = re.findall(r'(int|float)\(\s*"(\w+)",[^"]*?Per::(Row|Candidate)', body)
    dtype = {"int": "int64", "float": "float32"}
    assert [(n, dtype[d], p.lower()) for d, n, p in found] == [*TENSORS, FEATURE_TENSOR]
    assert arena_module.TENSORS is TENSORS


def test_strides_follow_the_layout() -> None:
    layout = encoder().layout
    strides = expected_strides(layout, 4, 12)
    assert strides["mon_cat"] == 12 * len(layout.mon_cat)
    assert strides["cand_tok"] == SLOTS * len(layout.cand_tok)
    assert strides["team_tok"] == 4
    assert strides["pending"] == 1


def test_wrong_stride_dtype_name_or_capacity_fail() -> None:
    arena, rows = fill(pool()[:2])

    def broken(index: int, field: int, value: Any) -> ArenaQuerySource:
        tuples = [list(t) for t in arena.tuples]
        tuples[index][field] = value
        return ArenaQuerySource(lambda half: tuples, encoder().layout, TINY_ENCODER.max_picks)

    cases = [
        (4, 4, arena.tuples[4][4] + 1, "stride is not the one"),  # cand_cat stride
        (6, 4, 1, "stride is not the one"),  # team_tok stride
        (0, 4, arena.tuples[0][4] + 1, "token rows do not fit"),  # mon_cat stride
        (1, 1, "int64", "not the expected one"),  # dtype
        (2, 0, "other", "not the expected one"),  # name
        (7, 5, "row", "not the expected one"),  # indexing
        (3, 3, arena.tuples[3][3] + 1, "whole number of blocks"),  # field_num capacity
    ]
    for index, field, value, message in cases:
        with pytest.raises(ArenaError, match=message):
            broken(index, field, value).queries(0, rows)
    with pytest.raises(ArenaError):
        ArenaQuerySource(lambda half: arena.tuples[:7], encoder().layout, 4).queries(0, rows)
    with pytest.raises(ArenaError):
        ArenaQuerySource(lambda half: [(*t, 0) for t in arena.tuples], encoder().layout, 4).queries(
            0, rows
        )
    with pytest.raises(ArenaError):
        ArenaQuerySource(
            lambda half: arena.tuples, encoder().layout, TINY_ENCODER.max_picks + 1
        ).queries(0, rows)


def test_wrong_row_fields_fail() -> None:
    arena, rows = fill(pool()[:2])
    row = rows[0]
    src = source(arena)
    bad = [
        RowInfo(**{**row.__dict__, "ordinal": None}),
        RowInfo(**{**row.__dict__, "ordinal": 2}),
        RowInfo(**{**row.__dict__, "offset": 10_000}),
        RowInfo(**{**row.__dict__, "candidates": 0}),
        RowInfo(**{**row.__dict__, "mon_rows": 0}),
        RowInfo(**{**row.__dict__, "mon_rows": MAX_ROWS + 1}),
        RowInfo(**{**row.__dict__, "n_own": row.mon_rows + 1}),
    ]
    for entry in bad:
        with pytest.raises(ArenaError):
            src.queries(0, [entry])
    assert issubclass(ArenaError, DriverError)


def test_empty_arena_and_features_are_refused() -> None:
    layout = encoder().layout
    with pytest.raises(ArenaError):
        ArenaQuerySource(lambda half: [], layout, 4).queries(0, [])
    with pytest.raises(ArenaError):
        ArenaQuerySource(lambda half: [], replace(layout, thr_cat=(("x", "y"),)), 4)


def test_empty_buffer_reads_no_rows() -> None:
    empty = CtypesArena(encoder(), 0, 0)
    assert source(empty).queries(0, []) == []


def test_answers_view_is_writable_float32() -> None:
    buffer = (ctypes.c_float * 5)()
    view = float_view(ctypes.addressof(buffer), 3)
    assert view.format == "f"
    assert not view.readonly
    assert len(view) == 3
    assert view.nbytes == 12
    view[1] = 0.5  # type: ignore[call-overload]
    assert buffer[1] == 0.5
    out = torch.frombuffer(view, dtype=torch.float32, count=3)
    out[2] = 0.25
    assert buffer[2] == 0.25
    assert float_view(ctypes.addressof(buffer), 0).nbytes == 0
    with pytest.raises(BindingShapeError):
        float_view(ctypes.addressof(buffer), -1)


class StubBinding:
    """Mimics the tuple shapes of ``python.rs``."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.row_list = rows
        self.buf = (ctypes.c_float * 4)()
        self.calls: list[tuple[str, int]] = []

    def advance(self, half: int) -> bool:
        self.calls.append(("advance", half))
        return half == 0

    def wait(self, half: int) -> tuple[int, int, int]:
        return (len(self.row_list), 3, 2)

    def rows(self, half: int) -> list[tuple[Any, ...]]:
        return self.row_list

    def answers(self, half: int) -> tuple[int, int]:
        return (ctypes.addressof(self.buf), 3)

    def buffer(self, half: int) -> tuple[int, int]:
        return (ctypes.addressof(self.buf), 4)

    def row_tensors(self, half: int) -> list[list[Any]]:
        return [["mon_cat", "int64", 1, 2, 3, "row"]]

    def apply(self, half: int) -> None:
        self.calls.append(("apply", half))

    def take_records(self) -> list[str]:
        return ["{}"]

    def stats(self) -> list[tuple[str, int]]:
        return [(name, i) for i, name in enumerate(STATS_FIELDS)]


def test_rust_host_port_converts_the_binding_shapes() -> None:
    base = ("battle", 16, 1, 0, 3, 3, 0)
    stub = StubBinding([(*base, (5, 7, 4, False)), ("preview", 384, 2, 1, 1, 3, 3, None)])
    port = RustHostPort(stub)
    assert port.advance(0) is True
    assert port.advance(1) is False
    assert port.wait(0) == Waited(rows=2, answer_len=3, live=2)
    rows = port.rows(0)
    assert rows[0] == RowInfo(
        "battle", 16, 1, 0, 3, 3, 0, ordinal=5, mon_rows=7, n_own=4, preview=False
    )
    assert rows[1].ordinal is None
    assert rows[1].mon_rows == 0
    assert rows[1].role == "preview"
    answers = port.answers(0)
    assert answers.format == "f"
    assert not answers.readonly
    assert len(answers) == 3
    handle = port.buffer(0)
    assert handle == BufferHandle(address=ctypes.addressof(stub.buf), capacity=4)
    assert port.row_tensors(0) == [("mon_cat", "int64", 1, 2, 3, "row")]
    port.apply(1)
    assert stub.calls[-1] == ("apply", 1)
    assert port.take_records() == ["{}"]
    assert port.stats() == dict(zip(STATS_FIELDS, range(len(STATS_FIELDS)), strict=True))


def test_row_tuple_of_another_shape_is_refused() -> None:
    with pytest.raises(BindingShapeError):
        row_info(("battle", 16, 1, 0, 3, 3, 0))
    with pytest.raises(BindingShapeError):
        row_info(("battle", 16, 1, 0, 3, 3, 0, (1, 2, 3)))
    assert row_info(("preview", 16, 1, 1, 3, 3, 0, (2, 1, 1, True))).preview is True


def test_candidate_buffer_shorter_than_pending_fails() -> None:
    arena, rows = fill(pool()[:2])
    tuples: list[list[Any]] = [list(t) for t in arena.tuples]
    tuples[5][3] -= tuples[5][4]  # cand_tok: one block short, still a whole number of blocks
    short = ArenaQuerySource(lambda half: tuples, encoder().layout, TINY_ENCODER.max_picks)
    with pytest.raises(ArenaError, match="candidates are not in the arena"):
        short.queries(0, rows)


def test_malformed_tuple_sets_fail_typed_with_explicit_max_rows() -> None:
    layout = encoder().layout
    arena, _ = fill(pool()[:1])
    for found in ([], [()] * 8, arena.tuples[:3]):
        with pytest.raises(ArenaError, match="expected buffers"):
            ArenaQuerySource(lambda half, f=found: f, layout, 4, MAX_ROWS).queries(0, [])  # type: ignore[misc]
    null: list[list[Any]] = [list(t) for t in arena.tuples]
    null[0][2] = 0
    with pytest.raises(ArenaError, match="null or misaligned"):
        ArenaQuerySource(lambda half: null, layout, TINY_ENCODER.max_picks).queries(0, [])
    odd: list[list[Any]] = [list(t) for t in arena.tuples]
    odd[0][2] += 4
    with pytest.raises(ArenaError, match="null or misaligned"):
        ArenaQuerySource(lambda half: odd, layout, TINY_ENCODER.max_picks).queries(0, [])


def test_independent_stride_values() -> None:
    layout = encoder().layout
    strides = expected_strides(layout, 4, 12)
    assert strides["mon_cat"] == 12 * len(layout.mon_cat)
    assert strides["mon_num"] == 12 * len(layout.mon_num)
    assert strides["field_cat"] == len(layout.field_cat)
    assert strides["cand_cat"] == SLOTS * len(layout.cand_cat)


def test_float_view_and_wait_shape_errors() -> None:
    with pytest.raises(BindingShapeError):
        float_view(0, 3)
    with pytest.raises(BindingShapeError):
        float_view(2, 3)
    stub = StubBinding([])
    stub.wait = lambda half: (1, 2)  # type: ignore[method-assign,assignment,return-value]
    with pytest.raises(BindingShapeError):
        RustHostPort(stub).wait(0)
