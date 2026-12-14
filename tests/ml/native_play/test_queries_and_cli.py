"""The committed queries, the pair loader and the command line (CPU twin)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from areneon_ml.model.encoder import Encoder
from areneon_ml.native_play import gates, queries, setup
from areneon_ml.native_play.__main__ import main

from tests.ml.model.support import game

from .support import networks, tiny_config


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


def test_the_pool_equals_one_full_encode_per_query_exactly() -> None:
    """The pool reduces each view's log once; every query is what ``Encoder.encode`` makes."""
    encoder = Encoder(game(), networks()["battle"].config.encoder)
    views = [v for v in queries.corpus_views(40) if v["observation"]["kind"] == "battle"][:5]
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
        for name in ("mon_cat", "mon_num", "field_cat", "field_num", "cand_cat", "cand_tok"):
            assert torch.equal(getattr(got, name), getattr(want, name))
        assert torch.equal(got.team_tok, want.team_tok)
        assert torch.equal(got.pending, want.pending)


def test_the_pair_loads_through_the_id_checked_path_and_fillers_fit(tmp_path: Path) -> None:
    pair = setup.seeded_pair(tiny_config(tmp_path / "c.json"), game())
    assert set(pair) == {"preview", "battle"}
    fill = setup.fillers(pair, game())
    assert all(f.pending.shape[0] == 1 for f in fill.values())
    assert {f.kind for f in fill.values()} == {"preview", "battle"}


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


def test_median_mix_is_battle_heavy_with_a_few_previews() -> None:
    mix = gates.median_mix()
    previews = [m for m in mix if m[0] == "preview"]
    assert 0 < len(previews) / len(mix) < 0.15
    assert all(n == 360 for _, n in previews)
    assert sorted(n for r, n in mix if r == "battle")[len(mix) // 2 - 1] in range(46, 99)
