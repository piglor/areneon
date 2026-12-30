"""The forwards of the row-invariance checks: which ones run, in which order, and that the next
batch is built while the card still computes the one before."""

from __future__ import annotations

import random
import threading
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.native_play import inference as inference_module
from areneon_ml.native_play import rinv
from areneon_ml.native_play import startup_cache as cache
from areneon_ml.native_play.inference import InferenceError

from .support import inference, pool

ROWS = 4
Forward = tuple[str, int, list[int]]
#: The checks as they are today, one hash per check over (graph, queries by their place in the
#: pool) of every forward in order. A change here is a change of what is checked.
TODAY = {
    "rinv": "7eadbd96a2569763f13ab271850e799a357de10ff3e78f24eef0ca01839ae10d",
    "cross": "95f43f0d87468b33ff3a18b4e1aabb866e5efc4d813fee8209d3db8221e083de",
    "probe": "c2d0b69fee86711ac3ada75709705df187aac318d83e18e4618222741f41ef83",
}


def answer(role: str, index: int, queries: Sequence[EncodedQuery], width: int) -> Any:
    """An answer that depends on nothing but the query, so every check passes to its end."""
    logits = torch.stack([torch.full((width,), float(q.pending.shape[0])) for q in queries])
    return logits, logits[:, 0].clone(), logits


def forwards_of(check: str, monkeypatch: pytest.MonkeyPatch) -> list[Forward]:
    """Every forward of one check, whichever method of the inference it goes through."""
    inf = inference(rows=ROWS)
    queries = pool()
    place = {id(q): n for n, q in enumerate(queries)}
    seen: list[Forward] = []

    def forward_rows(role: str, index: int, batch: Sequence[EncodedQuery]) -> Any:
        seen.append((role, index, [place.get(id(q), -1) for q in batch]))  # -1: the filler
        inf.replays += 1
        return answer(role, index, batch, inf.buckets[index].max_candidates)

    def forward_each(batches: Any) -> Any:
        for batch in batches:
            yield forward_rows(*batch)

    monkeypatch.setattr(inf, "forward_rows", forward_rows)
    monkeypatch.setattr(inf, "forward_each", forward_each, raising=False)
    if check == "rinv":
        assert rinv.run_rinv(inf, queries, 120, 5).passed
    elif check == "cross":
        graphs = rinv.by_graph(inf, queries)
        rng = random.Random(5)
        for role, index in sorted(graphs) * 3:
            assert rinv.mixed_placement(inf, role, index, graphs[(role, index)], rng)
    else:
        plan = cache.gate_plan(inf, {}, queries, ("battle", "preview"))
        assert cache.gate_probe(inf, plan, 5) is not None
    return seen


@pytest.mark.parametrize("check", sorted(TODAY))
def test_the_checks_run_the_same_forwards_in_the_same_order(
    check: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = forwards_of(check, monkeypatch)
    assert len(seen) > ROWS
    assert sha256_hex(jcs([[role, index, places] for role, index, places in seen])) == TODAY[check]


def batches_of(count: int) -> list[tuple[str, int, list[EncodedQuery]]]:
    """Batches of several graphs and sizes, a short one after a long one included."""
    inf = inference(rows=ROWS)
    graphs = sorted(rinv.by_graph(inf, pool()).items())
    sizes = (ROWS, 1, 3, 2)
    return [
        (role, index, (queries * ROWS)[: sizes[n % len(sizes)]])
        for n, ((role, index), queries) in enumerate((graphs * count)[:count])
    ]


def test_forward_each_gives_the_bits_of_one_forward_after_the_other() -> None:
    batches = batches_of(9)
    alone, each = inference(rows=ROWS), inference(rows=ROWS)
    want = [alone.forward_rows(*batch) for batch in batches]
    got = list(each.forward_each(batches))
    assert len(got) == len(want)
    for one, other in zip(got, want, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(one, other, strict=True))
    assert each.replays == alone.replays


def test_the_next_batch_is_built_while_the_one_before_is_computed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inf = inference(rows=ROWS)
    built, real = [0], inference_module.collate
    second = threading.Event()

    def collate(*args: Any, **words: Any) -> Any:
        found = real(*args, **words)
        built[0] += 1
        if built[0] == 2:
            second.set()
        return found

    monkeypatch.setattr(inference_module, "collate", collate)
    forward, waited = inf._forward, []

    def slow(role: str, batch: Any) -> Any:
        waited.append(second.wait(10))
        return forward(role, batch)

    monkeypatch.setattr(inf, "_forward", slow)
    assert len(list(inf.forward_each(batches_of(2)))) == 2
    assert waited == [True, True]


def test_a_batch_that_does_not_fit_is_refused_in_its_turn() -> None:
    inf = inference(rows=ROWS)
    good = batches_of(1)[0]
    found = inf.forward_each([good, (good[0], good[1], good[2] * (ROWS + 1)), good])
    next(found)
    with pytest.raises(InferenceError, match="rows"):
        next(found)
    assert inf.replays == 1


def test_a_check_that_ends_early_leaves_nothing_running() -> None:
    inf = inference(rows=ROWS)
    before = threading.active_count()
    found = inf.forward_each(batches_of(6))
    next(found)
    found.close()
    assert threading.active_count() == before
    batch = batches_of(1)[0]
    fresh = inference(rows=ROWS).forward_rows(*batch)
    assert all(torch.equal(a, b) for a, b in zip(inf.forward_rows(*batch), fresh, strict=True))
