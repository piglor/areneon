"""``collate`` copies the rows of a batch in one go and is byte-for-byte the per-query padding it
replaces: the same dtypes, shapes, values and contiguity for every field, whatever the queries,
widths and fixed shapes; and ``pad_stack`` falls back to one copy per tensor whenever the rows
cannot go in at once."""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Sequence

import pytest
import torch
from areneon_ml.model import batch
from areneon_ml.model.batch import Batch, collate, pad_stack, pad_stack_each
from areneon_ml.model.encoder import EncodedQuery

from tests.ml.model.test_resident import queries, with_rows


def each_mask(counts: Sequence[int], width: int) -> torch.Tensor:
    """The masks as the per-query loop wrote them: row ``b`` set on the slice ``[:counts[b]]``."""
    out = torch.zeros(len(counts), width, dtype=torch.bool)
    for b, n in enumerate(counts):
        out[b, :n] = True
    return out


def reference(
    found: Sequence[EncodedQuery], token_rows: int | None, candidates: int | None
) -> Batch:
    """``collate`` with every field padded one query at a time (the implementation before)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(batch, "pad_stack", pad_stack_each)
        patch.setattr(batch, "_prefix_mask", each_mask)
        return collate(found, token_rows, candidates)


def same(a: Batch, b: Batch) -> None:
    for field in dataclasses.fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor):
            assert isinstance(y, torch.Tensor), field.name
            assert (x.dtype, x.shape, x.is_contiguous()) == (
                y.dtype,
                y.shape,
                y.is_contiguous(),
            ), field.name
            assert torch.equal(x, y), field.name
        else:
            assert x == y, field.name


@pytest.mark.parametrize("role", ["battle", "preview"])
@pytest.mark.parametrize("fixed", [(None, None), (40, 300)], ids=["own-widths", "fixed-shapes"])
def test_a_batch_is_the_per_query_padding(role: str, fixed: tuple[int | None, int | None]) -> None:
    found = queries(role)
    rng = random.Random(3)
    for size in (1, 2, 7, len(found)):
        for _ in range(4):
            picked = [found[rng.randrange(len(found))] for _ in range(size)]
            same(collate(picked, *fixed), reference(picked, *fixed))


def test_threat_foe_and_number_rows_are_the_per_query_padding() -> None:
    found = [
        dataclasses.replace(q, cand_num=torch.full((q.pending.shape[0], 2, 3), i / 5))
        for i, q in enumerate(with_rows(queries("battle")))
    ]
    rng = random.Random(5)
    for size in (1, 3, len(found)):
        picked = rng.sample(found, size)
        same(collate(picked), reference(picked, None, None))
        same(collate(picked, 50, 400), reference(picked, 50, 400))


def test_rows_go_in_at_once_when_they_can() -> None:
    tensors = [torch.arange(n * 2, dtype=torch.int64).reshape(n, 2) for n in (3, 0, 1, 2)]
    out = pad_stack(tensors, (4, 2), -1)
    assert torch.equal(out, pad_stack_each(tensors, (4, 2), -1))
    assert out[1].eq(-1).all()
    # an int32 tensor among int64 ones is widened, as a copy into the int64 output widens it
    mixed = [tensors[0], tensors[3].to(torch.int32)]
    assert torch.equal(pad_stack(mixed, (5, 2), 0), pad_stack_each(mixed, (5, 2), 0))


@pytest.mark.parametrize(
    "tensors",
    [
        [torch.ones(2, 3), torch.ones(1, 2)],  # trailing shapes differ
        [torch.ones(2, 2), torch.ones(1, 2, dtype=torch.float64)],  # widens past the output's
        [torch.tensor(1.0), torch.tensor(2.0)],  # no rows axis
        [torch.ones(1, 1), torch.ones(1, 1)],  # narrower than the padding's trailing width
    ],
    ids=["trailing-shapes", "wider-dtype", "zero-dim", "narrow-trailing"],
)
def test_anything_else_is_copied_one_tensor_at_a_time(tensors: list[torch.Tensor]) -> None:
    pad_to = (3, 3) if tensors[0].dim() else ()
    out = pad_stack(tensors, pad_to, 0.5)
    assert out.dtype == tensors[0].dtype
    assert torch.equal(out, pad_stack_each(tensors, pad_to, 0.5))


def test_more_rows_than_the_padding_are_refused_as_before() -> None:
    tensors = [torch.ones(4, 2)]
    with pytest.raises(RuntimeError):
        pad_stack_each(tensors, (3, 2), 0.0)
    with pytest.raises(RuntimeError):
        pad_stack(tensors, (3, 2), 0.0)


def test_masks_follow_the_slice_rules() -> None:
    counts = [0, 2, 5, 9, -1, -7]
    assert torch.equal(batch._prefix_mask(counts, 5), each_mask(counts, 5))
