"""The ``value`` sampling kind (ADR-026 erratum E2 decision 7): value-only leaf queries."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from areneon_ml.model.encoder import Encoder, EncodingError, Layout
from areneon_ml.model.network import ModelConfig
from areneon_ml.model.options import (
    CANDIDATE_FEATURES,
    CANDIDATE_MATCHUP,
    CANDIDATE_TARGET,
    OPPONENT_SHEET,
    read_options,
)
from areneon_ml.model.scorer import NetworkScorer
from areneon_ml.worker.__main__ import build
from areneon_ml.worker.protocol import QueryError, check
from areneon_ml.worker.serve import EXIT_FRAME, EXIT_OK, FeatureSupport, Worker, read_query
from areneon_ml.worker.view import encoder_input

from tests.ml.helpers import (
    ENGINE_DATA,
    MAX_LINE,
    battle_query,
    game,
    hello,
    line,
    make_run_dir,
    make_worker,
    preview_query,
    sample,
    session,
)
from tests.ml.model.support import TINY_ENCODER, TINY_MODEL
from tests.ml.test_worker_features import DAMAGING, feature_model, featured, stated

HASH = "a" * 64


def valued(query: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """The value-only form of a query: no candidates, no rows, no sheet."""
    plain = {
        k: v
        for k, v in query.items()
        if k not in ("candidates", "candidate_features", "opponent_sheet")
    }
    return {**plain, "candidates": [], "sampling": {"kind": "value"}, **changes}


def evaluating(query: dict[str, Any]) -> dict[str, Any]:
    return {**query, "sampling": {"kind": "evaluate"}}


def encoder_with(**options: Any) -> ModelConfig:
    encoder = replace(TINY_ENCODER, options=read_options("encoder", options))
    return replace(TINY_MODEL, encoder=encoder)


def scorer_of(worker: Worker) -> NetworkScorer:
    return cast(NetworkScorer, worker._scorer)


def serving(plain: Worker, features: dict[str, str] | None = None) -> Worker:
    """``plain`` with the value scorer on, as ``__main__`` builds it for an eligible pair."""
    scorer = scorer_of(plain)
    message = plain._ready["message"]
    return Worker(
        scorer,
        message["engine_data_hash"],
        message["checkpoints"],
        MAX_LINE,
        None if features is None else FeatureSupport(features, DAMAGING),
        value_scorer=scorer if scorer.value_query else None,
    )


def answers(worker: Worker, *queries: dict[str, Any]) -> list[dict[str, Any]]:
    code, frames = session(worker, line(hello()), *(line(q) for q in queries))
    assert code == EXIT_OK
    for reply in frames[1:]:
        if reply["reply"]["kind"] != "recommendation":
            check("evaluation-reply", reply)
    return frames[1:]


# -- eligibility comes from the encoder's layout ----------------------------------------------


@pytest.mark.parametrize(
    ("options", "reads"),
    [
        ({}, False),
        ({CANDIDATE_MATCHUP: True}, False),
        ({CANDIDATE_TARGET: True}, False),
        ({CANDIDATE_FEATURES: {"feature_set": "probe-damage/1", "feature_set_hash": HASH}}, False),
        (
            {
                CANDIDATE_FEATURES: {
                    "feature_set": "probe-damage-belief/1",
                    "feature_set_hash": HASH,
                }
            },
            False,
        ),
        ({CANDIDATE_FEATURES: {"feature_set": "probe-damage/2", "feature_set_hash": HASH}}, True),
        ({CANDIDATE_FEATURES: {"feature_set": "probe-damage/3", "feature_set_hash": HASH}}, True),
        ({OPPONENT_SHEET: {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}}, True),
    ],
)
def test_the_layout_says_whether_the_value_reads_candidate_rows(
    options: dict[str, Any], reads: bool
) -> None:
    config = replace(TINY_ENCODER, options=read_options("encoder", options))
    layout = Layout.of(config, game())
    assert layout.value_reads_candidates is reads
    assert "value_reads_candidates" not in layout.as_dict()  # encoder versions are untouched


@pytest.mark.parametrize(
    "options",
    [
        {CANDIDATE_FEATURES: {"feature_set": "probe-damage/2", "feature_set_hash": HASH}},
        {OPPONENT_SHEET: {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}},
    ],
)
def test_the_encoder_refuses_a_value_only_query_when_the_value_reads_rows(
    options: dict[str, Any],
) -> None:
    encoder = Encoder(game(), encoder_with(**options).encoder)
    with pytest.raises(EncodingError, match="value-only"):
        encoder.encode(encoder_input(valued(battle_query())), value_only=True)
    with pytest.raises(EncodingError, match="value-only"):
        encoder.session().encode(encoder_input(valued(battle_query())), value_only=True)


def test_the_encoder_refuses_candidates_or_rows_in_a_value_only_query() -> None:
    encoder = Encoder(game(), TINY_ENCODER)
    with pytest.raises(EncodingError, match="no candidates"):
        encoder.encode(encoder_input(battle_query()), value_only=True)
    with pytest.raises(EncodingError, match="no candidates"):
        encoder.encode({**encoder_input(valued(battle_query())), "candidate_features": {}}, True)


@pytest.mark.parametrize("matchup_and_target", [False, True])
def test_a_value_only_encoding_has_no_candidate_parts(matchup_and_target: bool) -> None:
    options = {CANDIDATE_MATCHUP: True, CANDIDATE_TARGET: True} if matchup_and_target else {}
    config = replace(TINY_ENCODER, options=read_options("encoder", options))
    encoder = Encoder(game(), config)
    full = encoder.encode(encoder_input(battle_query()))
    bare = encoder.encode(encoder_input(valued(battle_query())), value_only=True)
    assert bare.cand_cat.shape[0] == bare.cand_tok.shape[0] == bare.pending.shape[0] == 0
    assert bare.cand_cat.shape[1:] == full.cand_cat.shape[1:]
    assert bare.cand_tok.shape[1:] == full.cand_tok.shape[1:]
    # the state is the same tensors; the session gives the same result as encode
    for name in ("mon_cat", "mon_num", "field_cat", "field_num"):
        assert getattr(bare, name).equal(getattr(full, name))
    session_bare = encoder.session().encode(encoder_input(valued(battle_query())), value_only=True)
    assert session_bare.mon_num.equal(bare.mon_num)


# -- the value is bit-identical with and without the rows -------------------------------------


@pytest.mark.parametrize("with_options", [False, True])
def test_the_value_is_bit_identical_with_and_without_the_rows_of_a_first_set_pair(
    tmp_path: Path, with_options: bool
) -> None:
    query = featured()
    model = feature_model(stated(query))
    if with_options:  # candidate_matchup and candidate_target add candidate columns, not rows
        options = read_options(
            "encoder",
            {
                CANDIDATE_FEATURES: stated(query),
                CANDIDATE_MATCHUP: True,
                CANDIDATE_TARGET: True,
            },
        )
        model = replace(model, encoder=replace(TINY_ENCODER, options=options))
    worker = make_worker(tmp_path, model=model)
    scorer = scorer_of(worker)
    assert scorer.value_query is True
    full = scorer.evaluate(encoder_input(evaluating(query)))[1]
    alone = scorer.value(encoder_input(valued(query)))
    assert alone == full  # bit for bit, not within a tolerance
    # ... and after other queries, and for the plain query without rows under a plain pair
    scorer.probabilities(encoder_input(query))
    assert scorer.value(encoder_input(valued(query))) == full


def test_the_value_of_a_plain_pair_equals_the_evaluation_value(tmp_path: Path) -> None:
    worker = make_worker(tmp_path)
    scorer = scorer_of(worker)
    assert (
        scorer.value(encoder_input(valued(battle_query())))
        == scorer.evaluate(encoder_input(evaluating(battle_query())))[1]
    )


# -- the worker --------------------------------------------------------------------------------


def test_the_worker_answers_a_value_query_with_the_evaluation_value(tmp_path: Path) -> None:
    worker = serving(make_worker(tmp_path))
    assert worker._ready["message"]["value_query"] is True
    query = valued(battle_query(), query_id=4)
    value, evaluation = answers(worker, query, evaluating(battle_query()))
    assert value["query_id"] == 4
    assert value["reply"]["kind"] == "value"
    assert value["reply"]["value"]["identity"] == query["identity"]
    assert value["reply"]["value"]["value_ppm"] == evaluation["reply"]["evaluation"]["value_ppm"]
    # repeated and after others: the same bytes
    again = answers(worker, evaluating(battle_query()), query, query)
    assert again[1] == again[2] == value


def test_the_a1_and_a2_forms_of_a_decision_give_equal_values(tmp_path: Path) -> None:
    worker = serving(make_worker(tmp_path))
    one = valued(battle_query(), query_id=1)
    two = valued(sample("policy-query/valid/battle-a2.json"), query_id=1)
    first, second = answers(worker, one, two)
    assert first["reply"]["value"]["value_ppm"] == second["reply"]["value"]["value_ppm"]


def test_a_pair_with_rows_in_the_trunk_does_not_state_value_query(tmp_path: Path) -> None:
    plain = make_worker(tmp_path)
    assert "value_query" not in plain._ready["message"]
    [refused] = answers(plain, valued(battle_query()))
    assert refused["reply"]["error"] == "invalid_query"
    for options in (
        {CANDIDATE_FEATURES: {"feature_set": "probe-damage/2", "feature_set_hash": HASH}},
        {CANDIDATE_FEATURES: {"feature_set": "probe-damage/3", "feature_set_hash": HASH}},
        {OPPONENT_SHEET: {"feature_set": "opponent-sheet/1", "feature_set_hash": HASH}},
    ):
        (tmp_path / "x").mkdir(exist_ok=True)
        worker = make_worker(tmp_path / "x", model=encoder_with(**options))
        assert scorer_of(worker).value_query is False
        assert "value_query" not in serving(worker)._ready["message"]


def test_the_real_worker_states_value_query_from_its_checkpoints(tmp_path: Path) -> None:
    query = featured()
    for name in ("on", "off"):
        (tmp_path / name).mkdir()
    run_dir, preview, battle_id = make_run_dir(tmp_path / "on", feature_model(stated(query)))
    argv = [
        "--run-dir", str(run_dir), "--preview", preview, "--battle", battle_id,
        "--engine-data", str(ENGINE_DATA), "--max-line-bytes", str(MAX_LINE),
    ]  # fmt: skip
    worker = build(argv)
    assert worker._ready["message"]["value_query"] is True
    code, frames = session(worker, line(hello()), line(valued(query)), line(query))
    assert code == EXIT_OK
    assert frames[1]["reply"]["kind"] == "value"
    # the root query keeps its rows and its candidates
    assert frames[2]["reply"]["kind"] == "recommendation"
    # a value query that carries the rows is refused: it is value-only
    [refused] = answers(
        worker, {**valued(query), "candidate_features": query["candidate_features"]}
    )
    assert refused["reply"]["error"] == "invalid_query"
    other = sample("policy-query/valid/battle-features-2.json")
    run_dir, preview, battle_id = make_run_dir(tmp_path / "off", feature_model(stated(other)))
    argv[1], argv[3], argv[5] = str(run_dir), preview, battle_id
    assert "value_query" not in build(argv)._ready["message"]


def test_a_failing_state_gets_the_error_reply(tmp_path: Path) -> None:
    worker = serving(make_worker(tmp_path))
    broken = valued(battle_query())
    broken["observation"] = copy.deepcopy(broken["observation"])
    broken["observation"]["log"] = [*broken["observation"]["log"], "|nonsense|"]
    [reply] = answers(worker, broken)
    assert reply["reply"]["error"] == "invalid_query"


# -- reader rules ------------------------------------------------------------------------------


def test_the_reader_rules_of_a_value_query() -> None:
    query = valued(battle_query())
    assert read_query(query, value_query=True) is query
    with pytest.raises(QueryError, match="no value_query"):
        read_query(query)
    with pytest.raises(QueryError, match="no candidates"):
        read_query({**query, "candidates": battle_query()["candidates"]}, value_query=True)
    rows = featured()["candidate_features"]
    with pytest.raises(QueryError, match="no candidate_features"):
        read_query({**query, "candidate_features": rows}, value_query=True)
    sheet = sample("policy-query/valid/battle-opponent-sheet.json")["opponent_sheet"]
    with pytest.raises(QueryError, match="no candidate_features"):
        read_query({**query, "opponent_sheet": sheet}, value_query=True)
    other = copy.deepcopy(query)
    other["identity"] = {**other["identity"], "request_seq": other["identity"]["request_seq"] + 1}
    with pytest.raises(QueryError, match="identity differs"):
        read_query(other, value_query=True)
    # every other kind needs a candidate
    with pytest.raises(QueryError, match="only a value query"):
        read_query({**battle_query(), "candidates": []})


# -- a stated batch of value queries -----------------------------------------------------------


def batch_of(*queries: dict[str, Any]) -> list[dict[str, Any]]:
    """The queries as one stated batch, numbered in order."""
    sampling = {"kind": "value", "batch": len(queries)}
    return [{**q, "sampling": sampling, "query_id": i + 1} for i, q in enumerate(queries)]


def states() -> list[dict[str, Any]]:
    """Value queries of a battle: both forms of one decision, and one with a hurt opponent."""
    first = valued(battle_query())
    hurt = copy.deepcopy(first)
    log = hurt["observation"]["log"]
    foe = "p2a" if hurt["observation"]["player"] == "p1" else "p1a"
    at = next(i for i, entry in enumerate(log) if entry.startswith(f"|switch|{foe}"))
    log[at] = log[at].replace("100/100", "40/100")
    return [first, valued(sample("policy-query/valid/battle-a2.json")), hurt]


def test_a_stated_batch_is_answered_in_one_pass_and_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = serving(make_worker(tmp_path))
    alone = answers(worker, *({**q, "query_id": i + 1} for i, q in enumerate(states())))
    network = scorer_of(worker)._networks["battle"]
    rows: list[int] = []
    real = network.value_output

    def counted(batch: Any) -> Any:
        rows.append(batch.own_mask.shape[0])
        return real(batch)

    monkeypatch.setattr(network, "value_output", counted)
    together = answers(worker, *batch_of(*states()))
    assert rows == [3]
    assert [reply["query_id"] for reply in together] == [1, 2, 3]
    values = [reply["reply"]["value"]["value_ppm"] for reply in alone]
    assert values[0] == values[1] != values[2]  # the states differ, so an order mistake shows
    for one, other in zip(alone, together, strict=True):
        assert other["reply"]["value"]["identity"] == one["reply"]["value"]["identity"]
        gap = other["reply"]["value"]["value_ppm"] - one["reply"]["value"]["value_ppm"]
        assert abs(gap) <= 2
    # the same batch again, between other queries: the same bytes
    mixed = answers(worker, valued(battle_query()), *batch_of(*states()), battle_query())
    assert mixed[1:4] == together


def test_the_states_of_each_phase_get_their_own_pass(tmp_path: Path) -> None:
    worker = serving(make_worker(tmp_path))
    preview = valued(preview_query())
    alone = answers(worker, *({**q, "query_id": 1} for q in (preview, states()[2])))
    mixed = answers(worker, *batch_of(states()[2], preview))
    for one, other in zip(alone, reversed(mixed), strict=True):
        assert one["reply"]["value"]["value_ppm"] == other["reply"]["value"]["value_ppm"]


def test_a_refused_state_of_a_batch_is_refused_alone(tmp_path: Path) -> None:
    worker = serving(make_worker(tmp_path))
    first, second, third = states()
    second = copy.deepcopy(second)
    second["observation"]["log"] = [*second["observation"]["log"], "|nonsense|"]
    third = {**third, "candidates": battle_query()["candidates"]}
    replies = answers(worker, *batch_of(first, second, third))
    assert [r["reply"]["kind"] for r in replies] == ["value", "error", "error"]
    assert "no candidates" in replies[2]["reply"]["detail"]


def test_a_batch_whose_every_state_is_refused_needs_no_pass(tmp_path: Path) -> None:
    plain = make_worker(tmp_path)  # states no value_query
    replies = answers(plain, *batch_of(*states()))
    assert [r["reply"]["error"] for r in replies] == ["invalid_query"] * 3


def test_the_scorer_returns_the_refusal_of_one_state_beside_the_values(tmp_path: Path) -> None:
    scorer = scorer_of(make_worker(tmp_path))
    good = encoder_input(valued(battle_query()))
    found = scorer.values([good, encoder_input(battle_query()), good])
    assert found[0] == found[2]
    assert isinstance(found[0], float)
    assert isinstance(found[1], EncodingError)


def test_an_encoder_refusal_in_a_batch_is_an_error_reply(tmp_path: Path) -> None:
    class Refusing:
        def values(self, views: Any) -> list[Any]:
            return [0.5, EncodingError("no place")]

    plain = make_worker(tmp_path)
    worker = serving(plain)
    worker._value_scorer = cast(Any, Refusing())
    replies = answers(worker, *batch_of(*states()[:2]))
    assert replies[0]["reply"]["value"]["value_ppm"] == 500_000
    assert replies[1]["reply"]["detail"] == "EncodingError: no place"


@pytest.mark.parametrize("case", ["ends early", "another kind", "another size"])
def test_a_broken_batch_ends_the_session(tmp_path: Path, case: str) -> None:
    worker = serving(make_worker(tmp_path))
    sent = batch_of(*states())
    if case == "ends early":
        sent = sent[:2]
    elif case == "another kind":
        sent[1] = battle_query()
    else:
        sent[1] = {**sent[1], "sampling": {"kind": "value", "batch": 2}}
    code, frames = session(worker, line(hello()), *(line(q) for q in sent))
    assert code == EXIT_FRAME
    assert len(frames) == 1  # the ready message: no state of a broken batch is answered


@pytest.mark.parametrize("batch", [0, 1, 1025, True])
def test_a_batch_size_outside_the_contract_is_refused_as_one_query(
    tmp_path: Path, batch: Any
) -> None:
    worker = serving(make_worker(tmp_path))
    query = valued(battle_query(), sampling={"kind": "value", "batch": batch})
    [reply] = answers(worker, query)
    assert reply["reply"]["error"] == "invalid_query"


def test_a_self_play_batching_worker_refuses_a_stated_batch(tmp_path: Path) -> None:
    worker = serving(make_worker(tmp_path))
    replies = worker.answer_batch(batch_of(*states()))
    assert [r["reply"]["error"] for r in replies] == ["invalid_query"] * 3
    assert "stated batch" in replies[0]["reply"]["detail"]
