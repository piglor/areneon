"""The ring/1 byte layout: golden image, parse and the fail-closed refusals (#1682)."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play.arena import TENSORS

REPO = Path(__file__).resolve().parents[3]
GOLDEN = REPO / "fixtures" / "native-loop" / "ring-v1-tiny"


def test_golden_image_is_the_checked_in_fixture() -> None:
    text = GOLDEN.with_suffix(".hex").read_text()
    assert text == rl.golden_hex()
    assert bytes.fromhex(text) == bytes(rl.golden_image())
    expected = json.loads(GOLDEN.with_suffix(".json").read_text())
    assert expected == json.loads(json.dumps(rl.golden_description()))


def test_golden_parses_and_matches_expectation() -> None:
    assert rl.parse_ring(rl.golden_image(), rl.GOLDEN_PARAMS) == rl.GOLDEN_PARAMS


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
    with pytest.raises(SystemExit):
        rl.main([])
