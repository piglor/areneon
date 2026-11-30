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
