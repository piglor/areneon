"""The ring/1 byte layout: golden image, parse and the fail-closed refusals (#1682)."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import replace
from pathlib import Path

import pytest
from areneon_ml.model.encoder import Encoder
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play.arena import FEATURE_TENSOR, TENSORS, expected_strides

from tests.ml.model.support import TINY_ENCODER, game

REPO = Path(__file__).resolve().parents[3]
GOLDEN = REPO / "fixtures" / "native-loop" / "ring-v1-tiny"
GOLDEN_FEATURES = GOLDEN.with_name("ring-v2-tiny")
GOLDENS = [(GOLDEN, rl.GOLDEN_PARAMS), (GOLDEN_FEATURES, rl.GOLDEN_FEATURE_PARAMS)]


@pytest.mark.parametrize(("stem", "params"), GOLDENS)
def test_golden_image_is_the_checked_in_fixture(stem: Path, params: rl.RingParams) -> None:
    text = stem.with_suffix(".hex").read_text()
    assert text == rl.golden_hex(params)
    assert bytes.fromhex(text) == bytes(rl.golden_image(params))
    expected = json.loads(stem.with_suffix(".json").read_text())
    assert expected == json.loads(json.dumps(rl.golden_description(params)))


@pytest.mark.parametrize(("stem", "params"), GOLDENS)
def test_golden_parses_and_matches_expectation(stem: Path, params: rl.RingParams) -> None:
    image = bytes.fromhex(stem.with_suffix(".hex").read_text())
    assert rl.parse_ring(image, params) == params
    others = [other for _, other in GOLDENS if other != params]
    for other in others:
        with pytest.raises(rl.RingFormatError):
            rl.parse_ring(image, other)


def test_sections_are_aligned_and_disjoint() -> None:
    params = rl.GOLDEN_PARAMS
    end = params.control_offset() + rl.CONTROL_SIZE * (1 + params.n_sections)
    for s in params.sections():
        assert s.meta_offset == end
        assert s.meta_offset % rl.ALIGN == 0
        offsets = [o for o, _ in s.tensor_blocks(params.strides)]
        assert offsets == sorted(offsets)
        assert all(o % rl.ALIGN == 0 for o in offsets)
        assert s.probs_offset % rl.ALIGN == 0
        end = s.meta_offset + s.size
    assert end == params.file_size()


def test_tensor_blocks_follow_the_arena_tables() -> None:
    params = rl.GOLDEN_PARAMS
    section = params.sections()[0]  # rows 3, width 2
    values = [v for _, v in section.tensor_blocks(params.strides)]
    per = [p for _, _, p in TENSORS]
    for v, stride, p in zip(values, params.strides, per, strict=True):
        assert v == 3 * stride * (2 if p == "candidate" else 1)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.__setitem__(0, 0x41 ^ b[0]),  # magic
        lambda b: struct.pack_into("<I", b, rl.H_FORMAT, 2),  # format
        lambda b: struct.pack_into("<I", b, rl.H_ENCODER_FORMAT, 9),  # hash covers it
        lambda b: b.__setitem__(rl.H_ENCODER_DIGEST, b[rl.H_ENCODER_DIGEST] ^ 1),
        lambda b: struct.pack_into("<I", b, rl.H_STRIDES, 7),
        lambda b: b.__setitem__(rl.H_DTYPES, 2),
        lambda b: struct.pack_into("<I", b, rl.H_ROLES, 3),
        lambda b: struct.pack_into("<Q", b, rl.H_FILE_SIZE, 1),
        lambda b: struct.pack_into("<I", b, rl.H_BUCKETS, 9999),
        lambda b: struct.pack_into("<I", b, rl.HEADER_SIZE, 99),  # a section's rows
        lambda b: b.__setitem__(rl.H_LAYOUT_HASH, b[rl.H_LAYOUT_HASH] ^ 1),
    ],
)
def test_parse_refuses_a_damaged_header(mutate: object) -> None:
    buf = rl.golden_image()
    mutate(buf)  # type: ignore[operator]
    with pytest.raises(rl.RingFormatError):
        rl.parse_ring(buf)


def test_parse_refuses_short_and_truncated() -> None:
    with pytest.raises(rl.RingFormatError):
        rl.parse_ring(b"")
    with pytest.raises(rl.RingFormatError):
        rl.parse_ring(bytes(rl.golden_image())[:-64])


def test_parse_refuses_unexpected_parameters() -> None:
    other = replace(rl.GOLDEN_PARAMS, halves=1)
    with pytest.raises(rl.RingFormatError, match="expects"):
        rl.parse_ring(rl.golden_image(), other)


def _rehash(buf: bytearray) -> None:
    static_end = rl.HEADER_SIZE + rl.SECTION_ENTRY_SIZE * rl.GOLDEN_PARAMS.n_sections
    buf[rl.H_LAYOUT_HASH : rl.H_LAYOUT_HASH + 32] = rl.layout_hash(buf, static_end)


@pytest.mark.parametrize(
    ("mutate", "rule"),
    [
        (lambda b: b.__setitem__(rl.H_DTYPES, 2), "dtypes"),
        (lambda b: struct.pack_into("<I", b, rl.H_STATIC_END, 300), "static region"),
        (lambda b: struct.pack_into("<I", b, rl.H_STATIC_END, 10**9), "static region"),
        (lambda b: struct.pack_into("<I", b, rl.H_BUCKETS, 65), "out of range"),
        (lambda b: struct.pack_into("<Q", b, rl.H_CONTROL_OFFSET, 64), "offsets"),
    ],
)
def test_refusals_behind_a_valid_hash(mutate: object, rule: str) -> None:
    buf = rl.golden_image()
    mutate(buf)  # type: ignore[operator]
    if rule == "out of range":
        struct.pack_into("<I", buf, rl.H_SECTIONS, 2 * 2 * 65)
    _rehash(buf)
    with pytest.raises(rl.RingFormatError, match=rule):
        rl.parse_ring(buf)


def test_section_table_must_rebuild() -> None:
    buf = rl.golden_image()
    # a consistent-looking hash over a table whose offsets are wrong
    struct.pack_into("<Q", buf, rl.HEADER_SIZE + 8, 64)
    static_end = rl.HEADER_SIZE + rl.SECTION_ENTRY_SIZE * rl.GOLDEN_PARAMS.n_sections
    buf[rl.H_LAYOUT_HASH : rl.H_LAYOUT_HASH + 32] = rl.layout_hash(buf, static_end)
    with pytest.raises(rl.RingFormatError, match="section table"):
        rl.parse_ring(buf)


@pytest.mark.parametrize(
    "bad",
    [
        {"encoder_digest": b"x"},
        {"halves": 0},
        {"buckets": ()},
        {"buckets": ((0, 1),)},
        {"max_rows": 0},
        {"strides": (1,) * 7},
        {"strides": (0,) + (1,) * 7},
    ],
)
def test_params_refuse_nonsense(bad: dict[str, object]) -> None:
    with pytest.raises(rl.RingFormatError):
        replace(rl.GOLDEN_PARAMS, **bad)  # type: ignore[arg-type]


def test_main_writes_the_files(tmp_path: Path) -> None:
    assert rl.main([str(tmp_path / "ring")]) == 0
    assert bytes.fromhex((tmp_path / "ring.hex").read_text()) == bytes(rl.golden_image())
    assert rl.main(["--features", str(tmp_path / "two")]) == 0
    for kind in (".hex", ".json"):
        committed = GOLDEN_FEATURES.with_suffix(kind).read_text()
        assert (tmp_path / "two").with_suffix(kind).read_text() == committed
    with pytest.raises(SystemExit):
        rl.main([])


# -- the allowlist, the Rust source, the spec ------------------------------------------------


def test_ring_carries_only_arena_and_protocol_fields() -> None:
    names = rl.ring_fields()
    rl.check_allowlist(names)
    buffers = {n for n, _, _ in (*TENSORS, FEATURE_TENSOR)}
    assert buffers <= set(names)
    assert set(names) - buffers == rl.STRUCTURE_FIELDS | {"probabilities"}
    assert len(names) == len(set(names))


@pytest.mark.parametrize("fake", ["opponent_team", "seed", "log", "foe_cat", "thr_num"])
def test_allowlist_negative_control(fake: str) -> None:
    with pytest.raises(rl.RingFormatError, match="allowlist"):
        rl.check_allowlist([*rl.ring_fields(), fake])


def _rust_tensors() -> str:
    text = (REPO / "crates" / "areneon-loop" / "src" / "encode.rs").read_text(encoding="utf-8")
    body = text[text.index("pub fn tensors(&self)") :]
    return body[: body.index("    /// The row's slices")]


def test_ring_tensors_match_the_rust_source() -> None:
    body = _rust_tensors()
    found = re.findall(
        r'(int|float)\(\s*"(\w+)",\s*&self\.\w+,\s*([^,]+?),\s*Per::(Row|Candidate)', body
    )
    dtype = {"int": "int64", "float": "float32"}
    assert [(n, dtype[d], p.lower()) for d, n, _, p in found] == [*TENSORS, FEATURE_TENSOR]
    expected = {
        "mon_cat": "MAX_ROWS * l.mon_cat",
        "mon_num": "MAX_ROWS * l.mon_num",
        "field_cat": "l.field_cat",
        "field_num": "l.field_num",
        "cand_cat": "SLOTS * l.cand_cat",
        "cand_tok": "SLOTS * l.cand_tok",
        "team_tok": "self.picks",
        "pending": "1",
        "cand_num": "SLOTS * l.cand_num",
    }
    assert {n: e for _, n, e, _ in found} == expected
    assert re.search(
        r"pub const MAX_ROWS: usize = 2\s*\*\s*crate::capacity::ROSTER\s*;",
        (REPO / "crates/areneon-observe-core/src/encoder/mod.rs").read_text(),
    )


def test_the_arena_row_capacity_is_the_rust_one() -> None:
    capacity = (REPO / "crates/areneon-observe-core/src/capacity.rs").read_text()
    found = re.search(r"pub const ROSTER: usize = (\d+);", capacity)
    assert found is not None
    assert int(found.group(1)) == rl.ROSTER
    assert rl.MAX_ROWS == 2 * rl.ROSTER


def test_params_for_a_layout_use_the_arena_strides() -> None:
    encoder = Encoder(game(), TINY_ENCODER)
    version = "enc1:" + "ab" * 32
    params = rl.RingParams.for_layout(encoder.layout, version, 2, ((16, 4),), 12, 4)
    strides = expected_strides(encoder.layout, 4, 12)
    assert params.strides == tuple(strides[n] for n, _, _ in TENSORS)
    assert (params.max_rows, params.max_picks, params.encoder_format) == (12, 4, 1)
    assert rl.parse_ring(params.image(), params) == params
    for bad in ("enc1:ab", "x1:" + "ab" * 32, "encx:" + "ab" * 32):
        with pytest.raises(rl.RingFormatError):
            rl.RingParams.for_layout(encoder.layout, bad, 2, ((16, 4),), 12, 4)


def test_a_feature_set_makes_a_ring_of_the_second_format() -> None:
    layout = replace(Encoder(game(), TINY_ENCODER).layout, cand_num=("mean", "max"))
    version = "enc1:" + "ab" * 32
    two = rl.RingParams.for_layout(layout, version, 2, ((16, 4),), 12, 4)
    one = replace(two, strides=two.strides[:-1])
    assert (one.format, two.format) == (1, 2)
    assert two.strides[-1] == 2 * 2
    image = two.image()
    assert rl.parse_ring(image, two) == two
    assert rl.parse_ring(one.image(), one) == one
    # The earlier buffers stand where a ring/1 has them; the numbers come before the probabilities.
    (a, b) = (one.sections()[0], two.sections()[0])
    assert a.tensor_blocks(one.strides) == b.tensor_blocks(two.strides)[:-1]
    assert b.tensor_blocks(two.strides)[-1][0] == a.probs_offset
    assert b.probs_offset == a.probs_offset + rl.align(4 * 16 * 4 * 4)
    with pytest.raises(rl.RingFormatError):
        rl.parse_ring(image, one)
    with pytest.raises(rl.RingFormatError):
        replace(one, strides=one.strides[:-1])


def _spec() -> str:
    return (REPO / "docs" / "architecture" / "native-inference-ring.md").read_text(encoding="utf-8")


def _table(heading: str) -> list[list[str]]:
    text = _spec()
    part = text[text.index(heading) :]
    rows: list[list[str]] = []
    for line in part.splitlines()[1:]:
        if line.startswith("## ") and rows:
            break
        if line.startswith("|") and not line.startswith("|---") and "Offset" not in line:
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def test_spec_header_table_matches_the_layout_constants() -> None:
    rows = _table("## Static header")
    offsets = {r[2]: (int(r[0]), int(r[1])) for r in rows}
    expected = {
        "format": rl.H_FORMAT,
        "static_end": rl.H_STATIC_END,
        "encoder_format": rl.H_ENCODER_FORMAT,
        "encoder_digest": rl.H_ENCODER_DIGEST,
        "layout_hash": rl.H_LAYOUT_HASH,
        "halves": rl.H_HALVES,
        "roles": rl.H_ROLES,
        "buckets": rl.H_BUCKETS,
        "n_sections": rl.H_SECTIONS,
        "max_picks": rl.H_MAX_PICKS,
        "max_rows": rl.H_MAX_ROWS,
        "slots": rl.H_SLOTS,
        "file_size": rl.H_FILE_SIZE,
        "control_offset": rl.H_CONTROL_OFFSET,
        "sections_offset": rl.H_SECTIONS_OFFSET,
        "strides": rl.H_STRIDES,
        "dtypes": rl.H_DTYPES,
    }
    for name, offset in expected.items():
        assert offsets[name][0] == offset
    assert offsets["magic"] == (0, 8)
    assert offsets["strides"][1] == 4 * rl.N_TENSORS
    assert offsets["dtypes"][1] == rl.N_TENSORS
    # the table tiles the 256 bytes without overlap
    end = 0
    for _, (o, size) in sorted(offsets.items(), key=lambda kv: kv[1][0]):
        assert o >= end
        end = o + size
    assert rl.HEADER_SIZE == 256


def test_spec_control_table_matches_the_layout_constants() -> None:
    rows = _table("## Control block")
    offsets = {r[2]: int(r[0]) for r in rows}
    assert offsets == {
        "req_seq": rl.C_REQ_SEQ,
        "done_seq": rl.C_DONE_SEQ,
        "live_rows": rl.C_LIVE_ROWS,
        "status": rl.C_STATUS,
    }
    assert f"`service_state` u32 at {rl.G_SERVICE_STATE}" in _spec()
    assert f"`worker_state` u32 at {rl.G_WORKER_STATE}" in _spec()


def test_golden_json_offsets_follow_the_spec_rules() -> None:
    """Recompute the golden offsets from the spec's rules alone, not from ring_layout."""
    expected = json.loads(GOLDEN.with_suffix(".json").read_text())
    strides = expected["strides"]

    def al(n: int) -> int:
        return -(-n // 64) * 64

    n_sections = len(expected["sections"])
    assert n_sections == expected["halves"] * 2 * len(expected["buckets"])
    control = al(256 + 64 * n_sections)
    assert expected["control_offset"] == control
    cursor = control + 64 * (1 + n_sections)
    sizes = [8, 4, 8, 4, 8, 8, 8, 4]
    per = [r for _, _, r in TENSORS]
    for i, s in enumerate(expected["sections"]):
        assert s["control_offset"] == control + 64 * (1 + i)
        assert s["meta_offset"] == cursor
        at = al(cursor + 16 * s["rows"])
        for t in range(8):
            assert s["tensor_offsets"][t] == at
            values = s["rows"] * strides[t] * (s["max_candidates"] if per[t] == "candidate" else 1)
            at = al(at + values * sizes[t])
        assert s["probs_offset"] == at
        cursor = al(at + s["rows"] * s["max_candidates"] * 4)
        assert s["size"] == cursor - s["meta_offset"]
    assert expected["file_size"] == cursor
