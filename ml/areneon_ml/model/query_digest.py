"""The whole-query digest of an unpadded ``EncodedQuery`` (ADR-033 section 5.4, ADR-032 5.4).

SHA-256 over the query's tensors in name order. Each tensor contributes, all integers little
endian: the length (``u32``) and bytes of its name, the length and bytes of its dtype name
(``int64`` or ``float32``), the number of dimensions (``u32``) and each dimension (``u64``), the
byte count (``u64``) and the raw little-endian bytes. Lengths are prefixed so no name can borrow
from its neighbour, and padding never enters because the tensors are the query's own rows.

A ``float32`` value is its exact bit pattern, so ``-0.0`` differs from ``0.0`` and one unit in the
last place differs from its neighbour. A NaN in any column is a typed refusal: the encoder gives
none, so one means a bug. The Rust twin (``crates/areneon-observe/src/query_digest.rs``) writes the
same bytes; ``fixtures/native-observation/encoder-view/digest-vectors.json`` holds them equal.
"""

from __future__ import annotations

import ctypes
import hashlib
import struct
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from areneon_ml.model.encoder import EncodedQuery

DTYPE_NAMES = {torch.int64: "int64", torch.float32: "float32"}


class DigestError(ValueError):
    """A tensor the digest cannot take (a NaN, or a dtype outside the pinned rows)."""


def _bytes_of(tensor: torch.Tensor) -> bytes:
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    size = flat.numel() * flat.element_size()
    return ctypes.string_at(flat.data_ptr(), size) if size else b""


def _text(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def tensors_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    """The digest (lowercase hex) of ``tensors`` in name order."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name]
        dtype = DTYPE_NAMES.get(tensor.dtype)
        if dtype is None:
            raise DigestError(f"tensor '{name}' has a dtype outside the pinned rows")
        if tensor.dtype == torch.float32 and bool(torch.isnan(tensor).any()):
            raise DigestError(f"tensor '{name}' holds a NaN")
        raw = _bytes_of(tensor)
        digest.update(_text(name))
        digest.update(_text(dtype))
        digest.update(struct.pack("<I", tensor.dim()))
        for size in tensor.shape:
            digest.update(struct.pack("<Q", size))
        digest.update(struct.pack("<Q", len(raw)))
        digest.update(raw)
    return digest.hexdigest()


def query_digest(encoded: EncodedQuery) -> str:
    """The digest of an encoded query's tensors (the optional ones only when it has them)."""
    return tensors_digest(encoded.tensors())
