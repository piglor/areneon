"""``ResidentQueries``: a minibatch gathered from the device-resident store is byte-for-byte the
batch ``collate`` pads from the same queries, whatever the rows (the store holds no padding; the
gather writes the padding ``collate`` writes, to exactly the width ``collate`` would pick)."""

from __future__ import annotations

import dataclasses
import random
from typing import Any

import pytest
import torch
from areneon_ml.model import batch
from areneon_ml.model.batch import ResidentBudgetError, ResidentQueries, collate
from areneon_ml.model.encoder import EncodedQuery

from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_trainer import trajs

CPU = torch.device("cpu")


def queries(role: str) -> list[EncodedQuery]:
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


def with_rows(found: list[EncodedQuery]) -> list[EncodedQuery]:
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


def test_the_store_holds_the_rows_of_the_queries_and_no_padding() -> None:
    found = with_rows(queries("battle"))
    rows = sum(t.numel() * t.element_size() for q in found for t in q.tensors().values())
    # beside them, where each query's rows begin and how many it has (four groups), and n_own
    assert ResidentQueries(found, CPU).nbytes == rows + len(found) * (2 * 4 + 1) * 8


def wider(query: EncodedQuery, times: int) -> EncodedQuery:
    """The query with its candidates ``times`` times over."""
    names = ("cand_cat", "cand_tok", "team_tok", "pending", "cand_num")
    parts: dict[str, Any] = {name: getattr(query, name) for name in names}
    longer: dict[str, Any] = {
        name: torch.cat([t] * times) for name, t in parts.items() if t is not None
    }
    return dataclasses.replace(query, **longer)


def test_one_wide_query_costs_its_own_rows_only(chunk: int) -> None:
    found = queries("battle")
    wide = [*found, wider(found[0], 50)]
    grown = ResidentQueries.estimate(wide) - ResidentQueries.estimate(found)
    own = sum(t.numel() * t.element_size() for t in wide[-1].tensors().values())
    assert grown == own + (2 * 2 + 1) * 8
    store = ResidentQueries(wide, CPU)
    for index in ([0, 1], [len(found), 0], [len(found)]):
        same(store.gather(index), collate([wide[i] for i in index]))


def test_the_estimate_is_the_size_of_the_store_it_builds() -> None:
    for found in (queries("battle"), queries("preview"), with_rows(queries("battle"))):
        assert ResidentQueries.estimate(found) == ResidentQueries(found, CPU).nbytes


def test_a_store_over_its_budget_is_refused_before_anything_is_allocated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = queries("battle")
    size = ResidentQueries.estimate(found)

    def allocated(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the store allocated before the budget check")

    monkeypatch.setattr(torch, "empty", allocated)
    with pytest.raises(ResidentBudgetError, match="does not fit the budget"):
        ResidentQueries(found, CPU, max_bytes=size - 1)
    monkeypatch.undo()
    assert ResidentQueries(found, CPU, max_bytes=size).nbytes == size


def mixed(first: list[EncodedQuery], later: list[EncodedQuery]) -> list[EncodedQuery]:
    return [*first[:3], *later[:3]]


@pytest.mark.parametrize("how", ["kind", "numbers", "rows", "token layout"])
def test_a_set_that_is_mixed_across_chunk_boundaries_is_refused_as_collate_refuses(
    how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(batch, "BUILD_CHUNK", 3)  # the first chunk alone is uniform
    found = queries("battle")
    odd = {
        "kind": queries("preview"),
        "numbers": [dataclasses.replace(q, cand_num=torch.zeros(1, 1, 1)) for q in found],
        "rows": with_rows(found),
        "token layout": [
            dataclasses.replace(
                q, cand_tok=torch.zeros(*q.cand_tok.shape[:2], 5, dtype=torch.int64)
            )
            for q in found
        ],
    }[how]
    # ``cand_num`` is None throughout the plain queries, so `numbers` mixes absent with present
    both = mixed(found, odd)
    with pytest.raises(ValueError, match="a batch holds") as built:
        ResidentQueries(both, CPU)
    with pytest.raises(ValueError, match="a batch holds") as collated:
        collate(both)
    assert str(built.value) == str(collated.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_on_cuda_the_gathered_batch_is_the_collated_batch_copied() -> None:
    device = torch.device("cuda")
    found = with_rows(queries("battle"))
    store = ResidentQueries(found, device)
    rng = random.Random(3)
    for size in (1, 4, len(found)):
        index = rng.sample(range(len(found)), size)
        got = store.gather(index)
        want = collate([found[i] for i in index])
        for field in dataclasses.fields(got):
            x, y = getattr(got, field.name), getattr(want, field.name)
            if isinstance(x, torch.Tensor):
                assert x.device.type == "cuda"
                assert torch.equal(x.cpu(), y), field.name
