"""The bucketed forward on the CPU twin: shapes, padding, refusals, agreement with the scorer."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from areneon_ml.model.batch import collate
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.scorer import NetworkScorer
from areneon_ml.native_play import setup
from areneon_ml.native_play.inference import (
    BucketedInference,
    InferenceError,
    configure_native_inference,
)

from tests.ml.model.support import game

from .support import ROLES, inference, networks, pool, views


def test_the_setup_turns_tf32_off_and_asks_for_deterministic_kernels() -> None:
    configure_native_inference(torch.device("cpu"))
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"
    assert torch.are_deterministic_algorithms_enabled()


def test_cuda_is_refused_where_there_is_none() -> None:
    if torch.cuda.is_available():
        pytest.skip("this torch has a CUDA device")
    with pytest.raises(InferenceError, match="no usable CUDA device"):
        configure_native_inference(torch.device("cuda"))


def test_graphs_need_a_cuda_device() -> None:
    with pytest.raises(InferenceError, match="CUDA graphs"):
        BucketedInference(
            networks(), setup.fillers(networks(), game()), torch.device("cpu"), graphs=True
        )


def test_one_network_and_one_filler_per_role() -> None:
    fillers = setup.fillers(networks(), game())
    with pytest.raises(InferenceError, match="one network and one filler"):
        BucketedInference({"battle": networks()["battle"]}, fillers, torch.device("cpu"))
    big = dataclasses.replace(
        fillers["battle"],
        pending=torch.zeros(40),
    )
    with pytest.raises(InferenceError, match="smallest bucket"):
        BucketedInference(networks(), {**fillers, "battle": big}, torch.device("cpu"))


def test_every_committed_query_gets_the_scorers_probabilities_up_to_rounding() -> None:
    scorer = NetworkScorer(game(), networks())
    inf = inference(rows=4)
    items = []
    expected = []
    for view in views():
        role = view["observation"]["kind"]
        encoded = Encoder(game(), networks()[role].config.encoder).encode(view)
        items.append((role, encoded))
        expected.append(scorer.evaluate(view))
    answers = inf.score(items)
    assert len(answers) == len(items)
    for (_, encoded), answer, (probabilities, value) in zip(items, answers, expected, strict=True):
        assert answer.probabilities.shape == (encoded.pending.shape[0],)
        assert torch.allclose(answer.probabilities, torch.tensor(probabilities), atol=1e-6)
        assert answer.value == pytest.approx(value, abs=1e-5)
        assert answer.probabilities.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_a_query_alone_in_a_one_row_bucket_is_the_batch_of_one_exactly() -> None:
    inf = inference(rows=1)
    for role in ROLES:
        query = next(q for q in pool() if q.kind == role)
        with torch.inference_mode():
            reference = networks()[role](collate([query]))
        n = query.pending.shape[0]
        # the fixed shape widens the padding, which may change the bits; the values stay close
        answer = inf.score([(role, query)])[0]
        assert torch.allclose(
            torch.log(answer.probabilities),
            torch.log_softmax(reference.logits[0, :n], dim=-1),
            atol=1e-5,
        )


def test_the_replay_count_follows_the_plan() -> None:
    inf = inference(rows=2)
    queries = [q for q in pool() if q.kind == "preview"][:5]
    widths = (16, 32, 64, 128, 384)
    per_bucket: dict[int, int] = {}
    for query in queries:
        width = next(w for w in widths if query.pending.shape[0] <= w)
        per_bucket[width] = per_bucket.get(width, 0) + 1
    expected = sum(-(-count // 2) for count in per_bucket.values())  # ceil(count / rows)
    before = inf.replays
    inf.score([("preview", q) for q in queries])
    assert inf.replays - before == expected
    assert expected >= 3  # five queries on two rows need at least three replays


def test_the_refusals() -> None:
    inf = inference(rows=2)
    preview = next(q for q in pool() if q.kind == "preview")
    battle = next(q for q in pool() if q.kind == "battle")
    with pytest.raises(InferenceError, match="for the battle network"):
        inf.forward_rows("battle", 4, [preview])
    with pytest.raises(InferenceError, match="2 rows"):
        inf.forward_rows("battle", 4, [battle] * 3)
    with pytest.raises(InferenceError, match="more candidates"):
        inf.forward_rows("battle", 0, [battle] if battle.pending.shape[0] > 16 else [preview])
    with pytest.raises(InferenceError, match="Pokémon rows"):
        inf.forward_rows(
            "battle", 4, [dataclasses.replace(battle, mon_cat=battle.mon_cat.repeat(3, 1))]
        )
    with pytest.raises(InferenceError, match="probe-damage/2"):
        inf.forward_rows(
            "battle", 4, [dataclasses.replace(battle, thr_idx=torch.zeros(0, 3, dtype=torch.long))]
        )


def test_the_default_collate_is_unchanged_and_the_fixed_one_widens() -> None:
    query = next(q for q in pool() if q.kind == "battle")
    plain = collate([query])
    wide = collate([query], 12, 384)
    assert plain.cand_mask.shape[1] == query.pending.shape[0]
    assert wide.cand_mask.shape[1] == 384
    assert wide.token_mask.shape[1] == 12
    assert wide.cand_mask[0, : query.pending.shape[0]].all()
    assert not wide.cand_mask[0, query.pending.shape[0] :].any()


def test_a_forward_returns_only_its_own_rows_and_equals_the_full_padded_replay() -> None:
    """The live-rows path (copy and read back the queries' rows only) against the full path.

    The sequence shrinks and grows the row count so that stale rows of a larger earlier forward
    must be reset to the filler: the answers are bit-equal to ``prepare`` and ``replay`` of the
    whole padded batch, which is what every forward used to be.
    """
    inf = inference(rows=4)
    small = [q for q in pool() if q.kind == "battle" and q.pending.shape[0] <= 16]
    assert len(small) >= 3
    first, second, third = small[:3]
    for queries in (
        [first, second, third],
        [first],
        [third, first, second, second],
        [second, third],
        [first, second, third, first],
        [third],
    ):
        logits, value, probabilities = inf.forward_rows("battle", 0, queries)
        n = len(queries)
        want = inf.replay("battle", 0, inf.prepare("battle", 0, queries))
        assert logits.shape[0] == value.shape[0] == probabilities.shape[0] == n
        assert torch.equal(logits, want[0][:n])
        assert torch.equal(value, want[1][:n])
        assert torch.equal(probabilities, want[2][:n])


def test_a_forward_of_no_query_is_refused() -> None:
    with pytest.raises(InferenceError, match="at least one query"):
        inference(rows=2).forward_rows("battle", 0, [])


def test_collate_equals_padding_each_query_and_stacking() -> None:
    """The single allocation per field against the pad-then-stack it replaced, bit for bit."""

    def padded(tensor: torch.Tensor, shape: tuple[int, ...], value: float) -> torch.Tensor:
        out = torch.full(shape, value, dtype=tensor.dtype)
        out[tuple(slice(0, n) for n in tensor.shape)] = tensor
        return out

    queries = [q for q in pool() if q.kind == "battle"][:7]
    rows, count = 14, max(q.pending.shape[0] for q in queries) + 5
    batch = collate(queries, rows, count)
    slots, parts = queries[0].cand_cat.shape[1], queries[0].cand_cat.shape[2]
    tok = queries[0].cand_tok.shape[2]
    picks = queries[0].team_tok.shape[1]
    want = {
        "mon_cat": ("mon_cat", (rows, queries[0].mon_cat.shape[1]), 0),
        "mon_num": ("mon_num", (rows, queries[0].mon_num.shape[1]), 0.0),
        "cand_cat": ("cand_cat", (count, slots, parts), 0),
        "cand_tok": ("cand_tok", (count, slots, tok), -1),
        "team_tok": ("team_tok", (count, picks), -1),
        "pending": ("pending", (count,), 0.0),
    }
    for name in ("field_cat", "field_num"):
        assert torch.equal(getattr(batch, name), torch.stack([getattr(q, name) for q in queries]))
    assert batch.cand_num is None
    numbers = [
        dataclasses.replace(
            q, cand_num=torch.full((q.pending.shape[0], q.cand_cat.shape[1], 2), 3.0)
        )
        for q in queries
    ]
    with_numbers = collate(numbers, rows, count).cand_num
    assert with_numbers is not None
    wide = (count, queries[0].cand_cat.shape[1], 2)
    stacked_numbers = torch.stack([padded(q.cand_num, wide, 0.0) for q in numbers])  # type: ignore[arg-type]
    assert torch.equal(with_numbers, stacked_numbers)
    for field, (name, shape, fill) in want.items():
        stacked = torch.stack([padded(getattr(q, name), shape, fill) for q in queries])
        assert getattr(batch, field).dtype == stacked.dtype
        assert torch.equal(getattr(batch, field), stacked)


def _leaky(inf: BucketedInference) -> None:
    """A forward whose every row also reads the batch's values: stale rows then change answers."""
    real = inf._forward

    def leaky(role: str, batch: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, probabilities = real(role, batch)  # type: ignore[arg-type]
        return logits + value.sum() * 1e-2, value, probabilities

    inf._forward = leaky  # type: ignore[method-assign]


def _carried_sequence(
    inf: BucketedInference, reference: BucketedInference, queries: list[object]
) -> list[bool]:
    """Equality of each consecutive forward (grow, shrink, shrink, grow) with the full replay."""
    first, second, third = queries[:3]
    equal = []
    for batch in (
        [first],
        [second, third, first, second],
        [third, first],
        [second],
        [first, third, second],
    ):
        got = inf.forward_rows("battle", 0, batch)  # type: ignore[arg-type]
        n = len(batch)
        want = reference.replay(
            "battle",
            0,
            reference.prepare("battle", 0, batch),  # type: ignore[arg-type]
        )
        equal.append(all(torch.equal(g, w[:n]) for g, w in zip(got, want, strict=True)))
    return equal


def _small_battle_queries() -> list[object]:
    small = [q for q in pool() if q.kind == "battle" and q.pending.shape[0] <= 16]
    assert len(small) >= 3
    return list(small[:3])


def test_consecutive_forwards_carry_their_live_rows_and_match_a_separate_full_replay() -> None:
    inf, reference = inference(rows=4), inference(rows=4)
    _leaky(inf)
    _leaky(reference)
    assert all(_carried_sequence(inf, reference, _small_battle_queries()))


def test_a_broken_stale_row_reset_is_caught_by_the_same_sequence() -> None:
    """The negative control: forgetting the stale rows changes a row-coupled forward's answers."""
    inf, reference = inference(rows=4), inference(rows=4)
    _leaky(inf)
    _leaky(reference)
    real_load = inf._load

    def forgetful(slot: object, host: object, count: int, stale: int) -> None:
        real_load(slot, host, count, 0)  # type: ignore[arg-type]  # nothing is ever stale

    inf._load = forgetful  # type: ignore[method-assign]
    assert not all(_carried_sequence(inf, reference, _small_battle_queries()))


def test_queries_whose_layout_differs_from_the_static_buffers_are_refused() -> None:
    inf = inference(rows=2)
    battle = next(q for q in pool() if q.kind == "battle" and q.pending.shape[0] <= 16)
    numbers = torch.zeros(battle.pending.shape[0], battle.cand_cat.shape[1], 2)
    with pytest.raises(InferenceError, match="layout"):
        inf.forward_rows("battle", 0, [dataclasses.replace(battle, cand_num=numbers)])
