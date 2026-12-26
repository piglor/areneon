"""The byte layout of the ``ring/1`` and ``ring/2`` shared-memory objects (ADR-034 §2, #1682).

One ring per Rust game worker carries encoder rows to the inference service and float32
probabilities back. The spec is ``docs/architecture/native-inference-ring.md``; this module is its
executable twin: ``RingParams.image()`` builds the bytes, ``parse_ring`` reads them back and fails
closed. The Rust worker codes against the document and the golden images
``fixtures/native-loop/ring-v1-tiny.hex`` and ``ring-v2-tiny.hex`` (checked by both languages).

The row buffers are those of ``RowArena::tensors`` (``arena.TENSORS``: names, dtypes, order and
strides); nothing else is in the ring but the per-row index, the control words and the
probabilities. Integers are little-endian, every block starts on a 64-byte boundary.

``ring/2`` is ``ring/1`` with one more buffer at the end, ``cand_num``, for an encoder with a
feature set. An encoder without one has a ``ring/1``, byte for byte as before; the number of strides
says which.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass, replace

from areneon_ml.model.candidates import SLOTS
from areneon_ml.model.encoder import Layout
from areneon_ml.native_play.arena import (
    FEATURE_TENSOR,
    TENSORS,
    ArenaError,
    expected_strides,
    tensors_for,
)

RING_FORMAT = 1
RING_FORMAT_FEATURES = 2  # with cand_num
MAGIC = b"ARNRING\x00"
ALIGN = 64
HEADER_SIZE = 256
SECTION_ENTRY_SIZE = 64
CONTROL_SIZE = 64
ROW_META_SIZE = 16
DTYPE_CODES = {"int64": 1, "float32": 2}
DIGEST_BYTES = 32
MAX_BUCKETS = 64
MAX_HALVES = 64
DTYPE_BYTES = {"int64": 8, "float32": 4}
ROLE_ORDER = ("battle", "preview")  # a section's role index; the order of network.ROLES
N_TENSORS = len(TENSORS)
ALL_TENSORS = (*TENSORS, FEATURE_TENSOR)
STRIDES_OF_FORMAT = {RING_FORMAT: N_TENSORS, RING_FORMAT_FEATURES: len(ALL_TENSORS)}

# header fields (offsets)
H_FORMAT, H_STATIC_END, H_ENCODER_FORMAT = 8, 12, 16
H_ENCODER_DIGEST, H_LAYOUT_HASH = 24, 56
H_HALVES, H_ROLES, H_BUCKETS, H_SECTIONS = 88, 92, 96, 100
H_MAX_PICKS, H_MAX_ROWS, H_SLOTS = 104, 108, 112
# The arena's token rows per row: `MAX_ROWS = 2 * ROSTER` of crates/areneon-observe-core (the roster
# capacity of both sides), not the networks' own token rows. A test holds both to the Rust.
ROSTER = 12
MAX_ROWS = 2 * ROSTER
H_FILE_SIZE, H_CONTROL_OFFSET, H_SECTIONS_OFFSET = 120, 128, 136
H_STRIDES, H_DTYPES = 144, 176  # H_DTYPES of a ring/1; see dtypes_offset
# global control (offset ``control_offset``) and per-section control (``+ 64 * (1 + section)``)
G_SERVICE_STATE, G_WORKER_STATE = 0, 4
C_REQ_SEQ, C_DONE_SEQ, C_LIVE_ROWS, C_STATUS = 0, 8, 16, 20
SERVICE_STARTING, SERVICE_READY, SERVICE_STOPPED = 0, 1, 2
STATUS_OK, STATUS_ERROR = 0, 1


class RingFormatError(ArenaError):
    """The bytes are not a ring/1 image this build can use (the message states a rule)."""


# Every field the layout names: the protocol's own structure, then the arena's buffers and the
# probabilities. Nothing else may be in a ring (ADR-034 §4: no field outside RowArena).
HEADER_FIELDS = (
    "magic", "format", "static_end", "encoder_format", "encoder_digest", "layout_hash",
    "halves", "roles", "buckets", "n_sections", "max_picks", "max_rows", "slots",
    "file_size", "control_offset", "sections_offset", "strides", "dtypes",
)  # fmt: skip
SECTION_FIELDS = (
    "rows", "max_candidates", "meta_offset", "tensors_offset", "probs_offset", "size",
)  # fmt: skip
CONTROL_FIELDS = (
    "service_state", "worker_state", "req_seq", "done_seq", "live_rows", "status",
)  # fmt: skip
ROW_META_FIELDS = ("candidates", "mon_rows", "n_own", "flags")
STRUCTURE_FIELDS = frozenset(HEADER_FIELDS + SECTION_FIELDS + CONTROL_FIELDS + ROW_META_FIELDS)
PROBABILITIES_FIELD = "probabilities"


def ring_fields() -> list[str]:
    """Every named field this build lays out in a ring (``cand_num`` in a ``ring/2`` only)."""
    return [
        *HEADER_FIELDS,
        *SECTION_FIELDS,
        *CONTROL_FIELDS,
        *ROW_META_FIELDS,
        *(name for name, _, _ in ALL_TENSORS),
        PROBABILITIES_FIELD,
    ]


def allowed_fields() -> frozenset[str]:
    """The structural names plus the names of the arena's buffers and the probabilities."""
    return STRUCTURE_FIELDS | {name for name, _, _ in ALL_TENSORS} | {PROBABILITIES_FIELD}


def check_allowlist(names: Sequence[str]) -> None:
    """Fail closed when a ring would carry a field outside the row arena and the protocol."""
    if set(names) - allowed_fields():
        raise RingFormatError("a ring field is outside the row arena allowlist")


def align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def dtypes_offset(tensors: int) -> int:
    """Where the dtype codes stand: after the strides, on the next multiple of eight."""
    return H_STRIDES + -(-4 * tensors // 8) * 8


def table_of(strides: Sequence[int]) -> tuple[tuple[str, str, str], ...]:
    """The buffers of a ring with these strides."""
    return ALL_TENSORS[: len(strides)]


@dataclass(frozen=True)
class Section:
    """One (half, role, bucket) region: its shape and where its blocks start."""

    half: int
    role: int
    bucket: int
    rows: int
    max_candidates: int
    meta_offset: int
    tensors_offset: int
    probs_offset: int
    size: int

    def tensor_blocks(self, strides: tuple[int, ...]) -> list[tuple[int, int]]:
        """``(offset, values)`` of each tensor, in ``TENSORS`` order."""
        out: list[tuple[int, int]] = []
        cursor = self.tensors_offset
        for (_, dtype, per), stride in zip(table_of(strides), strides, strict=True):
            values = self.rows * stride * (self.max_candidates if per == "candidate" else 1)
            out.append((cursor, values))
            cursor = align(cursor + values * DTYPE_BYTES[dtype])
        return out


@dataclass(frozen=True)
class RingParams:
    """Everything the static header states. ``buckets`` are ``(max_candidates, rows)``."""

    encoder_format: int
    encoder_digest: bytes  # 32 bytes: the SHA-256 of the encoder version's body
    halves: int
    buckets: tuple[tuple[int, int], ...]
    max_rows: int
    slots: int
    max_picks: int
    strides: tuple[int, ...]  # values per block, in TENSORS order (``arena.expected_strides``)

    @classmethod
    def for_layout(  # noqa: PLR0913, PLR0917
        cls,
        layout: Layout,
        encoder_version: str,
        halves: int,
        buckets: tuple[tuple[int, int], ...],
        max_rows: int,
        max_picks: int,
    ) -> RingParams:
        """The params of an encoder layout: strides as ``RowArena::tensors`` computes them.

        ``encoder_version`` is ``enc<format>:<64 hex>``; ``max_rows`` and ``max_picks`` are the
        arena's ``MAX_ROWS`` and the encoder's ``max_picks``.
        """
        head, _, digest = encoder_version.partition(":")
        if not head.startswith("enc") or not head[3:].isdigit() or len(digest) != 2 * DIGEST_BYTES:
            raise RingFormatError("the encoder version is not enc<format>:<sha256 hex>")
        strides = expected_strides(layout, max_picks, max_rows)
        return cls(
            int(head[3:]),
            bytes.fromhex(digest),
            halves,
            buckets,
            max_rows,
            SLOTS,
            max_picks,
            tuple(strides[name] for name, _, _ in tensors_for(layout)),
        )

    def __post_init__(self) -> None:
        if len(self.encoder_digest) != DIGEST_BYTES or (
            len(self.strides) not in STRIDES_OF_FORMAT.values()
        ):
            raise RingFormatError("the ring parameters have the wrong shape")
        if self.halves < 1 or not self.buckets or min(self.strides) < 1:
            raise RingFormatError("a ring needs a half-wave, a bucket and positive strides")
        if any(c < 1 or r < 1 for c, r in self.buckets) or self.max_rows < 1:
            raise RingFormatError("bucket widths, rows and token rows must be positive")

    @property
    def format(self) -> int:
        return RING_FORMAT if len(self.strides) == N_TENSORS else RING_FORMAT_FEATURES

    @property
    def n_sections(self) -> int:
        return self.halves * len(ROLE_ORDER) * len(self.buckets)

    def section_index(self, half: int, role: int, bucket: int) -> int:
        return (half * len(ROLE_ORDER) + role) * len(self.buckets) + bucket

    def control_offset(self) -> int:
        return align(HEADER_SIZE + SECTION_ENTRY_SIZE * self.n_sections)

    def section_control(self, section: int) -> int:
        return self.control_offset() + CONTROL_SIZE * (1 + section)

    def sections(self) -> list[Section]:
        cursor = self.control_offset() + CONTROL_SIZE * (1 + self.n_sections)
        out: list[Section] = []
        for half in range(self.halves):
            for role in range(len(ROLE_ORDER)):
                for bucket, (width, rows) in enumerate(self.buckets):
                    meta = cursor
                    tensors = align(meta + ROW_META_SIZE * rows)
                    shell = Section(half, role, bucket, rows, width, meta, tensors, 0, 0)
                    last, values = shell.tensor_blocks(self.strides)[-1]
                    probs = align(last + values * DTYPE_BYTES["float32"])
                    end = align(probs + rows * width * 4)
                    out.append(
                        Section(half, role, bucket, rows, width, meta, tensors, probs, end - meta)
                    )
                    cursor = end
        return out

    def file_size(self) -> int:
        sections = self.sections()
        last = sections[-1]
        return last.meta_offset + last.size

    def image(self) -> bytearray:
        """A fresh ring: the static region written and hashed, control and data zero."""
        sections = self.sections()
        buf = bytearray(self.file_size())
        buf[0:8] = MAGIC
        static_end = HEADER_SIZE + SECTION_ENTRY_SIZE * self.n_sections
        struct.pack_into("<III", buf, H_FORMAT, self.format, static_end, self.encoder_format)
        buf[H_ENCODER_DIGEST : H_ENCODER_DIGEST + 32] = self.encoder_digest
        struct.pack_into(
            "<IIII", buf, H_HALVES, self.halves, len(ROLE_ORDER), len(self.buckets), self.n_sections
        )
        struct.pack_into("<III", buf, H_MAX_PICKS, self.max_picks, self.max_rows, self.slots)
        struct.pack_into("<QQQ", buf, H_FILE_SIZE, len(buf), self.control_offset(), HEADER_SIZE)
        count = len(self.strides)
        struct.pack_into(f"<{count}I", buf, H_STRIDES, *self.strides)
        for i, (_, dtype, _) in enumerate(table_of(self.strides)):
            buf[dtypes_offset(count) + i] = DTYPE_CODES[dtype]
        for i, s in enumerate(sections):
            struct.pack_into(
                "<IIQQQQ",
                buf,
                HEADER_SIZE + SECTION_ENTRY_SIZE * i,
                s.rows,
                s.max_candidates,
                s.meta_offset,
                s.tensors_offset,
                s.probs_offset,
                s.size,
            )
        buf[H_LAYOUT_HASH : H_LAYOUT_HASH + 32] = layout_hash(buf, static_end)
        return buf


def layout_hash(buf: bytes | bytearray | memoryview, static_end: int) -> bytes:
    """SHA-256 of the static region (header and section table) with the hash field zeroed."""
    static = bytearray(buf[:static_end])
    static[H_LAYOUT_HASH : H_LAYOUT_HASH + 32] = bytes(32)
    return hashlib.sha256(static).digest()


def parse_ring(buf: bytes | bytearray | memoryview, expect: RingParams | None = None) -> RingParams:
    """The parameters a ring states, after every consistency check; ``expect`` must equal them.

    Fails closed (``RingFormatError``) on a wrong magic, format, size, hash, a count that does not
    rebuild the same section table, or a difference from ``expect``.
    """
    if len(buf) < HEADER_SIZE or bytes(buf[0:8]) != MAGIC:
        raise RingFormatError("the object is not a ring")
    (fmt, static_end, enc_format) = struct.unpack_from("<III", buf, H_FORMAT)
    count = STRIDES_OF_FORMAT.get(fmt)
    if count is None:
        raise RingFormatError("the ring format is not the one this build reads")
    halves, roles, n_buckets, n_sections = struct.unpack_from("<IIII", buf, H_HALVES)
    max_picks, max_rows, slots = struct.unpack_from("<III", buf, H_MAX_PICKS)
    size, control, sections_at = struct.unpack_from("<QQQ", buf, H_FILE_SIZE)
    strides = struct.unpack_from(f"<{count}I", buf, H_STRIDES)
    if roles != len(ROLE_ORDER) or n_sections != halves * roles * n_buckets or halves < 1:
        raise RingFormatError("the ring's section counts are inconsistent")
    if not 0 < n_buckets <= MAX_BUCKETS or halves > MAX_HALVES:
        raise RingFormatError("the ring's section counts are out of range")
    if size != len(buf) or sections_at != HEADER_SIZE:
        raise RingFormatError("the ring's size or section table is not where it should be")
    if static_end != HEADER_SIZE + SECTION_ENTRY_SIZE * n_sections or static_end > len(buf):
        raise RingFormatError("the ring's static region does not fit")
    if bytes(buf[H_LAYOUT_HASH : H_LAYOUT_HASH + 32]) != layout_hash(buf, static_end):
        raise RingFormatError("the ring's layout hash does not match its static region")
    codes = [buf[dtypes_offset(count) + i] for i in range(count)]
    if codes != [DTYPE_CODES[d] for _, d, _ in table_of(strides)]:
        raise RingFormatError("the ring's buffer dtypes are not those of the row arena")
    buckets = tuple(
        struct.unpack_from("<II", buf, HEADER_SIZE + SECTION_ENTRY_SIZE * b)[::-1]
        for b in range(n_buckets)
    )
    params = RingParams(
        enc_format,
        bytes(buf[H_ENCODER_DIGEST : H_ENCODER_DIGEST + 32]),
        halves,
        buckets,
        max_rows,
        slots,
        max_picks,
        tuple(strides),
    )
    rebuilt = params.image()
    if len(rebuilt) != size or control != params.control_offset():
        raise RingFormatError("the ring's offsets are not those its parameters imply")
    if bytes(rebuilt[:static_end]) != bytes(buf[:static_end]):
        raise RingFormatError("the ring's section table is not the one its parameters imply")
    if expect is not None and expect != params:
        raise RingFormatError("the ring does not state the parameters the peer expects")
    return params


GOLDEN_PARAMS = RingParams(
    encoder_format=1,
    encoder_digest=hashlib.sha256(b"areneon ring/1 golden").digest(),
    halves=2,
    buckets=((2, 3), (4, 2)),
    max_rows=3,
    slots=2,
    max_picks=2,
    strides=(6, 3, 2, 1, 2, 4, 2, 1),
)


#: The golden ring of an encoder with a feature set: a ``ring/2``.
GOLDEN_FEATURE_PARAMS = replace(GOLDEN_PARAMS, strides=(*GOLDEN_PARAMS.strides, 10))


def golden_image(params: RingParams = GOLDEN_PARAMS) -> bytearray:
    """The golden ring of ``params``, with one answered request in half 0, (battle, bucket 0).

    Row 0 has 2 candidates, 2 token rows, 1 own; tensor ``t`` holds ``(t + 1) * 100 + p`` at value
    ``p`` of the row's used extent; the probabilities are 0.25 and 0.75; the service is ready.
    """
    buf = params.image()
    section = params.sections()[params.section_index(0, 0, 0)]
    struct.pack_into("<IIII", buf, section.meta_offset, 2, 2, 1, 0)
    for t, ((offset, _), (_, dtype, per), stride) in enumerate(
        zip(
            section.tensor_blocks(params.strides),
            ALL_TENSORS[: len(params.strides)],
            params.strides,
            strict=True,
        )
    ):
        used = stride * (2 if per == "candidate" else 1)
        code = "<q" if dtype == "int64" else "<f"
        for p in range(used):
            struct.pack_into(code, buf, offset + p * DTYPE_BYTES[dtype], (t + 1) * 100 + p)
    struct.pack_into("<ff", buf, section.probs_offset, 0.25, 0.75)
    control = params.section_control(params.section_index(0, 0, 0))
    struct.pack_into("<QQII", buf, control, 1, 1, 1, STATUS_OK)
    struct.pack_into("<I", buf, params.control_offset() + G_SERVICE_STATE, SERVICE_READY)
    return buf


def golden_hex(params: RingParams = GOLDEN_PARAMS) -> str:
    """The golden image as lowercase hex, 64 bytes per line (binary files are not committed)."""
    raw = bytes(golden_image(params))
    return "".join(raw[i : i + 64].hex() + "\n" for i in range(0, len(raw), 64))


def golden_description(params: RingParams = GOLDEN_PARAMS) -> dict[str, object]:
    """The numbers a reader of ``golden_image`` must find (the Rust test asserts the same)."""
    image = golden_image(params)
    return {
        "ring_format": params.format,
        "file_size": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "layout_hash": bytes(image[H_LAYOUT_HASH : H_LAYOUT_HASH + 32]).hex(),
        "encoder_digest": params.encoder_digest.hex(),
        "halves": params.halves,
        "buckets": [{"max_candidates": c, "rows": r} for c, r in params.buckets],
        "max_rows": params.max_rows,
        "slots": params.slots,
        "max_picks": params.max_picks,
        "strides": list(params.strides),
        "control_offset": params.control_offset(),
        "sections": [
            {
                "half": s.half,
                "role": s.role,
                "bucket": s.bucket,
                "rows": s.rows,
                "max_candidates": s.max_candidates,
                "control_offset": params.section_control(
                    params.section_index(s.half, s.role, s.bucket)
                ),
                "meta_offset": s.meta_offset,
                "tensor_offsets": [o for o, _ in s.tensor_blocks(params.strides)],
                "probs_offset": s.probs_offset,
                "size": s.size,
            }
            for s in params.sections()
        ],
        "answered": {
            "half": 0,
            "role": 0,
            "bucket": 0,
            "row": 0,
            "candidates": 2,
            "mon_rows": 2,
            "n_own": 1,
            "req_seq": 1,
            "done_seq": 1,
            "probabilities": [0.25, 0.75],
        },
    }


def main(argv: list[str]) -> int:
    """``ring_layout [--features] <stem>`` writes the golden ring as ``.hex`` and ``.json``."""
    params = GOLDEN_FEATURE_PARAMS if argv[:1] == ["--features"] else GOLDEN_PARAMS
    argv = argv[1:] if params is GOLDEN_FEATURE_PARAMS else argv
    if len(argv) != 1:
        raise SystemExit("usage: ring_layout [--features] <path stem>")
    with open(argv[0] + ".hex", "w", encoding="utf-8") as out:
        out.write(golden_hex(params))
    with open(argv[0] + ".json", "w", encoding="utf-8") as out:
        out.write(json.dumps(golden_description(params), indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))
