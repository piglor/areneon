"""Bucket sets, the bucket of a count and the replay plan (ADR-032 §2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from areneon_ml.native_play.buckets import (
    DEFAULT_CANDIDATE_BUCKETS,
    BucketError,
    Replay,
    bucket_index,
    graph_config,
    graph_config_hash,
    make_buckets,
    plan_replays,
)


def test_the_default_buckets_are_the_adr_s_with_512_rows() -> None:
    buckets = make_buckets()
    assert [b.max_candidates for b in buckets] == [16, 32, 64, 128, 384, 1024]
    assert [b.rows for b in buckets] == [512, 512, 512, 512, 512, 128]
    assert DEFAULT_CANDIDATE_BUCKETS == (16, 32, 64, 128, 384, 1024)
    # The wave host and the re-score sample by these widths too.
    shared = Path(__file__).parents[3] / "fixtures/native-loop/graph-widths.json"
    assert list(DEFAULT_CANDIDATE_BUCKETS) == json.loads(shared.read_text())["widths"]
    assert {b.rows for b in make_buckets(rows=256)} == {256}  # an explicit row count is uniform


@pytest.mark.parametrize(
    ("widths", "rows"), [((), 4), ((0, 4), 4), ((8, 4), 4), ((4, 4), 4), ((4, 8), 0)]
)
def test_an_invalid_bucket_set_is_refused(widths: tuple[int, ...], rows: int) -> None:
    with pytest.raises(BucketError):
        make_buckets(widths, rows)


@pytest.mark.parametrize(
    ("count", "index"),
    [
        (1, 0),
        (16, 0),
        (17, 1),
        (64, 2),
        (65, 3),
        (128, 3),
        (129, 4),
        (360, 4),
        (384, 4),
        (385, 5),
        (450, 5),
    ],
)
def test_a_count_takes_the_smallest_bucket_that_holds_it(count: int, index: int) -> None:
    assert bucket_index(count, make_buckets()) == index


def test_a_doubles_request_above_384_candidates_has_a_bucket() -> None:
    # ADR-032 erratum A1 (E4, #1602): 450 candidates were observed in a doubles move request.
    assert bucket_index(450, make_buckets()) == 5
    assert bucket_index(1024, make_buckets()) == 5


def test_a_count_past_the_last_bucket_fits_none() -> None:
    with pytest.raises(BucketError, match="1025 candidates"):
        bucket_index(1025, make_buckets())


def test_the_plan_groups_by_role_and_bucket_keeps_order_and_cuts_at_the_rows() -> None:
    buckets = make_buckets((16, 64), rows=2)
    items = [
        ("battle", 10),
        ("preview", 40),
        ("battle", 50),
        ("battle", 3),
        ("battle", 7),
        ("battle", 9),
    ]
    plan = plan_replays(items, buckets)
    assert plan == [
        Replay("battle", 0, (0, 3)),
        Replay("battle", 0, (4, 5)),
        Replay("battle", 1, (2,)),
        Replay("preview", 1, (1,)),
    ]
    assert plan_replays(list(reversed(items)), buckets) != plan  # input order is the order
    assert sorted(p for r in plan for p in r.members) == list(range(len(items)))


def test_an_empty_input_has_an_empty_plan() -> None:
    assert plan_replays([], make_buckets()) == []


def test_the_graph_config_hash_covers_every_part() -> None:
    models = {"battle": {"d_model": 8}, "preview": {"d_model": 8}}
    base = graph_config(make_buckets(), 12, models, 1_000_000)
    hashes = {graph_config_hash(base)}
    hashes.add(graph_config_hash(graph_config(make_buckets((16, 32)), 12, models, 1_000_000)))
    hashes.add(graph_config_hash(graph_config(make_buckets(rows=256), 12, models, 1_000_000)))
    hashes.add(graph_config_hash(graph_config(make_buckets(), 10, models, 1_000_000)))
    hashes.add(graph_config_hash(graph_config(make_buckets(), 12, models, 500_000)))
    other = {"battle": {"d_model": 16}, "preview": {"d_model": 8}}
    hashes.add(graph_config_hash(graph_config(make_buckets(), 12, other, 1_000_000)))
    assert len(hashes) == 6
    assert base["precision"] == "float32"
    assert base["tf32"] is False
    assert graph_config_hash(base) == graph_config_hash(dict(reversed(list(base.items()))))
