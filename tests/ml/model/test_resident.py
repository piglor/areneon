"""``ResidentQueries``: a minibatch gathered from the device-resident store is byte-for-byte the
batch ``collate`` pads from the same queries, whatever the rows (the padding the store holds is
the padding ``collate`` writes, and the slice keeps exactly the width ``collate`` would pick)."""

from __future__ import annotations

import dataclasses
import random

import pytest
import torch
from areneon_ml.model import batch
from areneon_ml.model.batch import ResidentQueries, collate

from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_trainer import trajs

CPU = torch.device("cpu")


def queries(role: str) -> list:
    return [s.query for t in trajs(tiny_config()) if t.role == role for s in t.steps]


def same(a: object, b: object) -> None:
    for field in dataclasses.fields(a):  # type: ignore[arg-type]
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor):
            assert isinstance(y, torch.Tensor), field.name
            assert (x.dtype, x.shape) == (y.dtype, y.shape), field.name
            assert torch.equal(x, y), field.name
        else:
            assert x == y, field.name


@pytest.fixture(params=[3, 256], ids=["built-in-chunks-of-3", "built-whole"])
def chunk(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(batch, "BUILD_CHUNK", request.param)
    return int(request.param)


@pytest.mark.parametrize("role", ["battle", "preview"])
def test_a_gathered_batch_is_the_collated_batch(role: str, chunk: int) -> None:
    found = queries(role)
    store = ResidentQueries(found, CPU)
    assert len(store) == len(found)
    rng = random.Random(7)
    for size in (1, 3, 8, len(found)):
        for _ in range(5):
            index = rng.sample(range(len(found)), min(size, len(found)))
            same(store.gather(index), collate([found[i] for i in index]))


def test_an_empty_gather_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        ResidentQueries(queries("battle"), CPU).gather([])
    with pytest.raises(ValueError, match="at least one"):
        ResidentQueries([], CPU)


def with_rows(found: list) -> list:
    """The queries given threat and foe rows of their own lengths, as probe-damage/2 has."""
    out = []
    for i, q in enumerate(found):
        r, p = i % 4, (i * 3) % 5  # lengths from zero up: padding and empty rows both occur
        out.append(
            dataclasses.replace(
                q,
                thr_idx=torch.full((r, 3), i, dtype=torch.int64),
                thr_cat=torch.full((r, 2), i + 1, dtype=torch.int64),
                thr_num=torch.full((r, 2), i / 7, dtype=torch.float32),
                foe_idx=torch.full((p, 1), i + 2, dtype=torch.int64),
                foe_cat=torch.full((p, 2), i + 3, dtype=torch.int64),
                foe_num=torch.full((p, 1), i / 3, dtype=torch.float32),
            )
        )
    return out


def test_threat_and_foe_rows_are_cut_to_the_width_collate_pads_to(chunk: int) -> None:
    found = with_rows(queries("battle"))
    store = ResidentQueries(found, CPU)
    rng = random.Random(11)
    for size in (1, 2, 5, len(found)):
        for _ in range(5):
            index = rng.sample(range(len(found)), size)
            same(store.gather(index), collate([found[i] for i in index]))


def test_the_store_says_how_many_bytes_it_holds() -> None:
    found = queries("battle")
    store = ResidentQueries(found, CPU)
    whole = collate(found)
    expected = sum(
        getattr(whole, f.name).numel() * getattr(whole, f.name).element_size()
        for f in dataclasses.fields(whole)
        if isinstance(getattr(whole, f.name), torch.Tensor)
    )
    assert store.nbytes == expected
