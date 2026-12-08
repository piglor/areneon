"""The whole-query digest (ADR-033 section 5.4, ADR-032 section 5.4 item 4)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model.query_digest import DigestError, tensors_digest

VECTORS = (
    Path(__file__).resolve().parents[3]
    / "fixtures/native-observation/encoder-view/digest-vectors.json"
)
DTYPES = {"int64": torch.int64, "float32": torch.float32}


def tensor_of(entry: dict[str, Any]) -> torch.Tensor:
    raw = bytearray(bytes.fromhex(entry["hex"]))
    flat = torch.frombuffer(raw, dtype=DTYPES[entry["dtype"]]) if raw else torch.empty(0)
    flat = flat.to(DTYPES[entry["dtype"]])
    return flat.reshape(entry["shape"])


def float_tensor(bits: list[int], shape: list[int] | None = None) -> torch.Tensor:
    raw = bytearray(struct.pack(f"<{len(bits)}I", *bits))
    return torch.frombuffer(raw, dtype=torch.float32).reshape(shape or [len(bits)])


def test_the_committed_vectors_are_what_the_reference_gives() -> None:
    document = json.loads(VECTORS.read_text(encoding="utf-8"))
    assert document["data_class"] == "synthetic"
    assert len(document["vectors"]) >= 8
    for vector in document["vectors"]:
        tensors = {t["name"]: tensor_of(t) for t in vector["tensors"]}
        if "refusal" in vector:
            with pytest.raises(DigestError) as raised:
                tensors_digest(tensors)
            assert str(raised.value) == vector["refusal"], vector["name"]
        else:
            assert tensors_digest(tensors) == vector["digest"], vector["name"]


def test_the_name_order_is_the_digest_order() -> None:
    a = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    b = torch.tensor([1.5, -2.0], dtype=torch.float32)
    assert tensors_digest({"b": b, "a": a}) == tensors_digest({"a": a, "b": b})


def test_a_planted_nan_is_a_typed_refusal() -> None:
    for pattern in (0x7FC00000, 0xFFC00000, 0x7FC00001, 0x7F800001):
        tensor = float_tensor([0x3F800000, pattern])
        with pytest.raises(DigestError, match="tensor 'x' holds a NaN"):
            tensors_digest({"x": tensor})


def test_a_signed_zero_is_its_bit_pattern() -> None:
    positive = float_tensor([0x00000000])
    negative = float_tensor([0x80000000])
    assert tensors_digest({"x": positive}) != tensors_digest({"x": negative})


def test_one_ulp_changes_the_digest() -> None:
    one = float_tensor([0x3F800000, 0x40000000])
    next_up = float_tensor([0x3F800001, 0x40000000])
    assert tensors_digest({"x": one}) != tensors_digest({"x": next_up})


def test_shape_and_dtype_are_part_of_the_digest() -> None:
    flat = torch.arange(6, dtype=torch.int64)
    assert tensors_digest({"x": flat}) != tensors_digest({"x": flat.reshape(2, 3)})
    assert tensors_digest({"x": flat.reshape(2, 3)}) != tensors_digest({"x": flat.reshape(3, 2)})
    assert tensors_digest({"x": torch.zeros(2, dtype=torch.int64)}) != tensors_digest(
        {"x": torch.zeros(4, dtype=torch.float32)}
    )


def test_a_name_cannot_borrow_from_its_neighbour() -> None:
    one = torch.zeros(1, dtype=torch.int64)
    assert tensors_digest({"a": one, "bb": one}) != tensors_digest({"aa": one, "b": one})


def test_a_dtype_outside_the_pinned_rows_is_refused() -> None:
    with pytest.raises(DigestError, match="dtype"):
        tensors_digest({"x": torch.zeros(1, dtype=torch.float64)})
