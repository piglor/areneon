"""The committed queries, the pair loader and the command line (CPU twin)."""

from __future__ import annotations

import dataclasses
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model.encoder import EncodedQuery, Encoder, EncodingError
from areneon_ml.model.network import ModelConfig, PolicyNetwork, init_network
from areneon_ml.model.options import FeatureSetOption
from areneon_ml.native_play import __main__ as cli
from areneon_ml.native_play import gates, queries, rinv, setup
from areneon_ml.native_play.__main__ import main
from areneon_ml.native_play.buckets import DEFAULT_CANDIDATE_BUCKETS
from areneon_ml.native_play.inference import BucketedInference
from areneon_ml.reducer.reducer import reduce_channel

from tests.ml.model.support import game
from tests.ml.model.test_sheet import ON as SHEET_ENCODER
from tests.ml.model.test_sheet import ON_MODEL as SHEET_MODEL

from .support import ROLES, networks, tiny_config


def test_team_preview_has_its_360_orders_and_the_samples_are_read() -> None:
    assert len(queries.PREVIEW_ORDERS) == 360
    assert len(set(queries.PREVIEW_ORDERS)) == 360
    kinds = {v["observation"]["kind"] for v in queries.sample_views()}
    assert kinds == {"preview", "battle"}
    views = queries.corpus_views(25)
    assert len(views) == 25
    assert all("rqid" not in line for view in views for line in view["observation"]["log"][:0])
    preview = next(v for v in views if v["observation"]["kind"] == "preview")
    assert len(preview["candidates"]) == 360


def test_fresh_queries_vary_the_candidate_counts_and_are_seeded() -> None:
    encoder = Encoder(game(), networks()["battle"].config.encoder)
    views = [v for v in queries.corpus_views(40) if v["observation"]["kind"] == "battle"][:6]
    first = queries.encode_pool(encoder, views, seed=4, fresh_per_view=3)
    again = queries.encode_pool(encoder, views, seed=4, fresh_per_view=3)
    assert [q.pending.shape[0] for q in first] == [q.pending.shape[0] for q in again]
    assert len({q.pending.shape[0] for q in first}) > 3
    assert len(first) == 4 * len(views)


@pytest.mark.parametrize("role", ["battle", "preview"])
def test_the_pool_equals_one_full_encode_per_query_exactly(role: str) -> None:
    """The pool reduces each view's log once; every query is what ``Encoder.encode`` makes."""
    encoder = Encoder(game(), networks()[role].config.encoder)
    views = [v for v in queries.corpus_views(40) if v["observation"]["kind"] == role][:5]
    assert views
    rng = random.Random(4)
    expected = []
    for view in views:
        expected.append(encoder.encode(view))
        candidates = view["candidates"]
        for _ in range(2):
            size = rng.randint(1, len(candidates))
            chosen = sorted(rng.sample(range(len(candidates)), size))
            expected.append(encoder.encode({**view, "candidates": [candidates[i] for i in chosen]}))
    found = queries.encode_pool(encoder, views, seed=4, fresh_per_view=2)
    assert len(found) == len(expected)
    for got, want in zip(found, expected, strict=True):
        assert got.kind == want.kind
        assert got.n_own == want.n_own
        assert got.tensors().keys() == want.tensors().keys()
        for name, tensor in want.tensors().items():
            assert torch.equal(got.tensors()[name], tensor)


def test_the_pair_loads_through_the_id_checked_path_and_fillers_fit(tmp_path: Path) -> None:
    pair = setup.seeded_pair(tiny_config(tmp_path / "c.json"), game())
    assert set(pair) == {"preview", "battle"}
    fill = setup.fillers(pair, game())
    assert all(f.pending.shape[0] == 1 for f in fill.values())
    assert {f.kind for f in fill.values()} == {"preview", "battle"}


def sheet_pair() -> dict[str, PolicyNetwork]:
    """A tiny seeded pair whose encoder reads the opponent sheet."""
    return {
        role: init_network(role, game(), SHEET_MODEL, seed=11 + n) for n, role in enumerate(ROLES)
    }


def test_the_start_up_queries_of_an_encoder_that_reads_the_opponent_sheet_carry_a_block() -> None:
    pair = sheet_pair()
    fill = setup.fillers(pair, game())
    layout = Encoder(game(), SHEET_ENCODER).layout
    columns = [i for i, (name, _) in enumerate(layout.mon_cat) if name.startswith("sheet_item")]
    pool = list(fill.values())
    for role in ROLES:
        encoder = Encoder(game(), pair[role].config.encoder)
        views = [v for v in queries.corpus_views(40) if v["observation"]["kind"] == role][:4]
        pool += queries.encode_pool(encoder, views, seed=4)
        assert torch.equal(
            queries.encode_view(encoder, views[0]).mon_cat,
            queries.encode_pool(encoder, views[:1], seed=4)[0].mon_cat,
        )
    # Every opponent token holds ids of its own; an own token has none.
    for query in pool:
        foes = query.mon_cat[query.n_own :, columns]
        assert (foes[:, 0] != query.mon_cat[0, columns[0]]).all()
        assert len({tuple(row) for row in foes.tolist()}) == foes.shape[0]
    # The start-up check runs over them (one row, as the CPU twin does in test_rinv).
    inference = BucketedInference(
        pair, fill, torch.device("cpu"), candidate_widths=(16, 384), rows=1
    )
    assert rinv.run_rinv(inference, pool, checks=12, seed=5).passed


def rows_model(feature_set: str) -> ModelConfig:
    """The sheet pair's model whose encoder also reads a feature set."""
    named = ("candidate_features", FeatureSetOption(feature_set, "c" * 64))
    encoder = dataclasses.replace(
        SHEET_ENCODER, options=tuple(sorted((*SHEET_ENCODER.options, named)))
    )
    return dataclasses.replace(SHEET_MODEL, encoder=encoder)


def test_the_start_up_queries_of_an_encoder_that_reads_damage_rows_carry_some() -> None:
    model = rows_model("probe-damage/4")
    pair = {role: init_network(role, game(), model, seed=3 + n) for n, role in enumerate(ROLES)}
    fill = setup.fillers(pair, game())
    encoder = Encoder(game(), model.encoder)
    views = [v for v in queries.corpus_views(40) if v["observation"]["kind"] == "battle"][:4]
    rows = [queries.rows_probe(encoder, view)["rows"] for view in views]
    assert all(rows)
    # Every move at an opposing slot has a row, in the contract's order, some without a number.
    for view, found in zip(views, rows, strict=True):
        keys = [(r["slot"], r["move"], r["target"], r["mega"]) for r in found]
        assert keys == sorted(set(keys))
        parts = [c["choice"].split(", ") for c in view["candidates"]]
        moves = {
            (slot, p.split()[1]) for pair in parts for slot, p in enumerate(pair) if "move" in p
        }
        assert {(slot, str(move)) for slot, move, _, _ in keys} == moves
    assert {r["kind"] for found in rows for r in found} == {"computed", "unsupported"}
    # Team Preview has none, and is encoded all the same.
    preview = next(v for v in queries.corpus_views(40) if v["observation"]["kind"] == "preview")
    assert queries.rows_probe(encoder, preview)["rows"] == []
    pool = [*fill.values(), *queries.encode_pool(encoder, [*views, preview], seed=4)]
    # The rows reach the tensors: other numbers are another query, and no rows are refused.
    read, state = queries._reduced(encoder, views[0])
    sent = read["candidate_features"]
    changed = [row | {"ohko_rolls": 16} if "ohko_rolls" in row else row for row in sent["rows"]]
    other = {**read, "candidate_features": {**sent, "rows": changed}}
    tensors = [encoder.encode_reduced(q, state).tensors() for q in (read, other)]
    with pytest.raises(EncodingError, match="no candidate_features row"):
        encoder.encode_reduced({**read, "candidate_features": {**sent, "rows": []}}, state)
    assert any(not torch.equal(tensors[0][name], tensors[1][name]) for name in tensors[0])
    inference = BucketedInference(
        pair, fill, torch.device("cpu"), candidate_widths=(16, 384), rows=1
    )
    assert rinv.run_rinv(inference, pool, checks=12, seed=5).passed


@pytest.mark.parametrize("feature_set", ["probe-damage/2", None])
def test_rows_are_made_only_for_a_set_of_damage_rows_alone(feature_set: str | None) -> None:
    config = SHEET_ENCODER if feature_set is None else rows_model(feature_set).encoder
    with pytest.raises(ValueError, match="no set of damage rows alone"):
        queries.rows_probe(Encoder(game(), config), queries.corpus_views(1)[0])


def test_a_probe_block_is_refused_for_an_encoder_that_reads_none() -> None:
    encoder = Encoder(game(), networks()["battle"].config.encoder)
    view = queries.corpus_views(1)[0]
    with pytest.raises(ValueError, match="reads no opponent_sheet"):
        queries.sheet_probe(encoder, reduce_channel("p1", [], [], game().vocabulary))
    # and its own queries are the very views, as ever
    found, plain = queries.encode_view(encoder, view).tensors(), encoder.encode(view).tensors()
    assert found.keys() == plain.keys()
    assert all(torch.equal(found[name], plain[name]) for name in plain)


def test_the_cli_runs_r_inv_twice_and_compares(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tiny_config(tmp_path / "c.json")
    outs = []
    for name in ("a", "b"):
        out = tmp_path / f"{name}.json"
        code = main(
            [
                "rinv",
                "--device",
                "cpu",
                "--config",
                str(config),
                "--rows",
                "1",
                "--checks",
                "120",
                "--views",
                "6",
                "--out",
                str(out),
            ]
        )
        assert code == 0
        outs.append(out)
    document = json.loads(outs[0].read_text())
    assert document["passed"]
    assert document["fingerprint"]["r_inv"]["result"] == "passed"
    assert document["report_sha256"] == document["fingerprint"]["r_inv"]["report_sha256"]
    capsys.readouterr()
    assert main(["rinv-compare", str(outs[0]), str(outs[1])]) == 0
    assert json.loads(capsys.readouterr().out)["identical_across_runs"] is True
    document["digests"] = {k: "0" * 64 for k in document["digests"]}
    outs[0].write_text(json.dumps(document))
    assert main(["rinv-compare", str(outs[0]), str(outs[1])]) == 1


def graph_queries(seed: int = 3, per_graph: int = 2) -> list[EncodedQuery]:
    encoders = {role: Encoder(game(), networks()[role].config.encoder) for role in ROLES}
    return queries.graph_queries(encoders, DEFAULT_CANDIDATE_BUCKETS, per_graph, seed)


def test_every_graph_gets_its_queries_and_they_are_a_function_of_the_seed() -> None:
    found = graph_queries()
    graphs: Counter[tuple[str, int]] = Counter()
    for query in found:
        size = query.pending.shape[0]
        graphs[(query.kind, min(w for w in DEFAULT_CANDIDATE_BUCKETS if w >= size))] += 1
        assert query.mon_cat.shape[0] <= 12
    assert graphs == {(role, w): 2 for role in ROLES for w in DEFAULT_CANDIDATE_BUCKETS}
    keys = [rinv.query_key(q) for q in found]
    assert len(set(keys)) == len(keys)
    assert keys == [rinv.query_key(q) for q in graph_queries()]
    assert keys != [rinv.query_key(q) for q in graph_queries(seed=4)]


def test_a_graph_that_no_request_can_fill_is_refused() -> None:
    encoders = {"preview": Encoder(game(), networks()["preview"].config.encoder)}
    with pytest.raises(ValueError, match="fills no preview graph of 2048"):
        queries.graph_queries(encoders, (1024, 2048), 1, seed=1)


def test_a_request_with_more_pokemon_rows_than_two_teams_is_passed_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = queries.encode_view
    seen: list[EncodedQuery] = []

    def first_too_wide(encoder: Encoder, view: dict[str, Any]) -> EncodedQuery:
        query = real(encoder, view)
        if not seen:
            query = dataclasses.replace(query, mon_cat=query.mon_cat[:1].repeat(13, 1))
        seen.append(query)
        return query

    monkeypatch.setattr(queries, "encode_view", first_too_wide)
    encoders = {"battle": Encoder(game(), networks()["battle"].config.encoder)}
    found = queries.graph_queries(encoders, (16,), 2, seed=1)
    assert len(seen) == 3
    assert [id(q) for q in found] == [id(q) for q in seen[1:]]


def every_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str | None
) -> tuple[int, dict[str, Any]]:
    """The one-time check of all graphs, on a forward whose rows cannot differ but in ``wrong``."""
    make = cli._inference

    def exact(args: Any) -> Any:
        inference, pair, data = make(args)
        real = inference.forward_rows

        def forward(role: str, index: int, asked: Any) -> Any:
            rows = [real(role, index, [query]) for query in asked]
            out = [torch.cat([row[n][:1] for row in rows]) for n in range(3)]
            if rinv.graph_name(inference, role, index) == wrong and len(asked) > 1:
                out[1] = out[1] + 1
            return tuple(out)

        monkeypatch.setattr(inference, "forward_rows", forward)
        return inference, pair, data

    monkeypatch.setattr(cli, "_inference", exact)
    out = tmp_path / "answer.json"
    code = main(
        [
            "rinv",
            "--device",
            "cpu",
            "--config",
            str(tiny_config(tmp_path / "c.json")),
            "--rows",
            "3",
            "--checks",
            "150",
            "--views",
            "2",
            "--graph-queries",
            "2",
            "--mixed-checks",
            "4",
            "--out",
            str(out),
        ]
    )
    return code, json.loads(out.read_text())


def test_the_check_of_every_graph_says_yes_when_no_bit_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, answer = every_graph(tmp_path, monkeypatch, wrong=None)
    assert (code, answer["answer"], answer["no_in"], answer["not_checked"]) == (0, "yes", [], [])
    names = {f"{role}:{width}" for role in ROLES for width in DEFAULT_CANDIDATE_BUCKETS}
    assert set(answer["graphs"]) == names == set(answer["mixed_workers"])
    assert sum(g["checks"] for g in answer["graphs"].values()) == answer["queries"]
    assert all(g == {"checks": 4, "mismatches": 0} for g in answer["mixed_workers"].values())


def test_one_graph_that_differs_makes_the_answer_no_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, answer = every_graph(tmp_path, monkeypatch, wrong="battle:1024")
    assert (code, answer["answer"], answer["no_in"]) == (1, "no", ["battle:1024"])
    assert answer["graphs"]["battle:1024"]["mismatches"] > 0
    assert answer["mixed_workers"]["battle:1024"]["mismatches"] > 0
    assert {m["graph"] for m in answer["mismatches"]} == {"battle:1024"}


def test_a_graph_that_was_not_checked_makes_the_answer_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = queries.graph_queries

    def without_one(*args: Any) -> list[EncodedQuery]:
        return [q for q in real(*args) if q.pending.shape[0] <= 384]

    monkeypatch.setattr(queries, "graph_queries", without_one)
    code, answer = every_graph(tmp_path, monkeypatch, wrong=None)
    assert (code, answer["answer"], answer["no_in"]) == (1, "no", [])
    assert answer["not_checked"] == ["battle:1024", "preview:1024"]


def test_median_mix_is_battle_heavy_with_a_few_previews() -> None:
    mix = gates.median_mix()
    previews = [m for m in mix if m[0] == "preview"]
    assert 0 < len(previews) / len(mix) < 0.15
    assert all(n == 360 for _, n in previews)
    assert sorted(n for r, n in mix if r == "battle")[len(mix) // 2 - 1] in range(46, 99)
