"""The test of a frozen pair on public teams: the interval, the checks and the record."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import sha256_hex
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import EXIT_FAULT, EXIT_REFUSED, main
from areneon_ml.progress.public_test import (
    PublicTestRequest,
    node_child,
    results,
    run_public_test,
    score,
)
from areneon_ml.progress.run import ProgressError
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from tests.ml.learner.support import tiny_config
from tests.ml.loop.support import make_loop
from tests.ml.loop.test_private_class import PrivatePlayer
from tests.ml.model.support import SAMPLES
from tests.ml.progress.support import make_run

SNAPSHOT = "a" * 64
PAIRS = [(0, 1, 4), (2, 3, 1), (0, 0, 2), (1, 2, 3)]


def slow_half_width(pairs: list[tuple[int, int, int]]) -> float:
    """The interval's half width from its definition, two pairs at a time."""
    n = len(pairs)
    mean = sum(h for _, _, h in pairs) / n
    total = 0.0
    alone = 0.0
    for i, j in itertools.product(range(n), repeat=2):
        (a, b, x), (c, d, y) = pairs[i], pairs[j]
        product = (x - mean) * (y - mean)
        alone += product if i == j else 0.0
        total += product if {a, b} & {c, d} else 0.0
    groups = len({g for a, b, _ in pairs for g in (a, b)})
    variance = max(total, alone) / (4 * n) ** 2 * groups / (groups - 1)
    return 1.96 * math.sqrt(variance) * 1_000_000


@pytest.mark.parametrize(
    "pairs",
    [
        PAIRS,
        [(0, 1, 4), (1, 0, 4), (2, 3, 0), (4, 5, 1), (0, 1, 3)],
        [(k, k + 1, k % 5) for k in range(0, 60, 2)],
        [(k % 3, 3 + k % 4, (k * 7) % 5) for k in range(40)],
    ],
)
def test_the_interval_is_the_one_its_definition_gives(pairs: list[tuple[int, int, int]]) -> None:
    found = score(pairs)
    mean = sum(h for _, _, h in pairs) / (4 * len(pairs)) * 1_000_000
    half = slow_half_width(pairs)
    assert abs(found["score_ppm"] - mean) <= 1
    assert abs(found["low_ppm"] - max(0.0, mean - half)) <= 3
    assert abs(found["high_ppm"] - min(1_000_000.0, mean + half)) <= 3


def test_alike_teams_widen_the_interval_and_one_group_says_nothing() -> None:
    results_of = [4, 4, 4, 0, 0, 0]
    apart = score([(2 * k, 2 * k + 1, h) for k, h in enumerate(results_of)])
    alike = score([(k // 3, 10 + k, h) for k, h in enumerate(results_of)])
    assert alike["high_ppm"] - alike["low_ppm"] > apart["high_ppm"] - apart["low_ppm"]
    one = score([(0, 0, 4), (0, 0, 4)])
    assert (one["groups"], one["low_ppm"], one["high_ppm"]) == (1, 0, 1_000_000)


def answer(asked: dict[str, Any]) -> dict[str, Any]:
    names = ["actor-rule", "random-legal", *(["pair"] if asked["opponent"] else [])]
    wins, ties, losses = 4, 2, 2
    return {
        "format_id": ACTIVE_FORMAT,
        "snapshot_hash": asked["snapshot_hash"],
        "side": asked["side"],
        "teams": {"published": 8, "completed": 0, "excluded_ability": 0},
        "not_covered_by_holdout": {"groups": 0, "teams": 0, "share_ppm": 0},
        "matches": [
            {
                "match_id": f"{name}-{mode}", "spreads": "published", "opponent_policy_id": name,
                "wins": wins, "ties": ties, "losses": losses, "forfeits": 0,
                "pairs": [list(pair) for pair in PAIRS],
            }
            for name in sorted(names) for mode in ("argmax", "sample")
        ],
    }  # fmt: skip


class Runs:
    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path
        self.run_dir = tmp_path / "run"
        self.config = make_run(self.run_dir, generations=2)
        self.asked: list[dict[str, Any]] = []

    def request(self, **over: Any) -> PublicTestRequest:
        base: dict[str, Any] = {
            "run_dir": self.run_dir, "generation": 1,
            "engine_data": engine_data_path(ACTIVE_FORMAT),
            "snapshots_root": self.home, "snapshot_hash": SNAPSHOT, "out": self.home / "out",
        }  # fmt: skip
        return PublicTestRequest(**(base | over))

    def play(self, change: Any = None, **over: Any) -> dict[str, Any]:
        def child(_: PublicTestRequest, asked: dict[str, Any]) -> dict[str, Any]:
            self.asked.append(asked)
            made = answer(asked)
            if change is not None:
                change(made)
            return made

        return run_public_test(self.request(**over), child=child)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    return Runs(tmp_path_factory.mktemp("public-test"))


def test_it_writes_one_record_and_prints_a_score_per_opponent(runs: Runs) -> None:
    shown = runs.play(opponent_run_dir=runs.run_dir, opponent_generation=2)
    stored = Path(shown["record"]).read_bytes()
    record = json.loads(stored)
    assert sha256_hex(stored) == shown["record_hash"]
    assert (record["data_class"], record["run_id"]) == ("private", runs.config.run_key)
    assert record["checkpoints"] != record["opponent_checkpoints"]
    asked = runs.asked[-1]
    assert record["checkpoints"] == asked["pair"]["checkpoints"]
    assert asked["opponent"]["policy_ids"] != asked["pair"]["policy_ids"]
    assert [row["match_id"] for row in shown["results"]] == [
        f"{name}-{mode}"
        for name in ("actor-rule", "pair", "random-legal")
        for mode in ("argmax", "sample")
    ]
    assert shown["results"][0]["all_teams"] == shown["results"][0]["published_only"]
    assert runs.play(opponent_run_dir=runs.run_dir, opponent_generation=2) == shown
    assert runs.play()["record"] != shown["record"]


def test_published_and_completed_teams_are_scored_together_and_apart() -> None:
    parts = [("published", [(0, 1, 4), (2, 3, 4)]), ("completed", [(4, 5, 0), (6, 7, 0)])]
    (row,) = results([{"match_id": "m", "spreads": s, "pairs": p} for s, p in parts])
    assert row["published_only"]["score_ppm"] == 1_000_000
    assert (row["all_teams"]["score_ppm"], row["all_teams"]["pairs"]) == (500_000, 4)
    (alone,) = results([{"match_id": "m", "spreads": "completed", "pairs": parts[1][1]}])
    assert alone["published_only"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda a: a.update(snapshot_hash="b" * 64),
        lambda a: a.update(side="holdout"),
        lambda a: a.update(matches=[]),
        lambda a: a["matches"].pop(),
        lambda a: a["matches"][0].update(spreads="completed"),
        lambda a: a["matches"][0].update(wins=5, losses=1),
        lambda a: a["matches"][0]["pairs"].pop(),
    ],
)
def test_an_answer_about_other_games_is_refused(runs: Runs, change: Any) -> None:
    with pytest.raises(ProgressError, match="not the ones that were asked for"):
        runs.play(change)


def test_what_cannot_be_tested_is_refused_before_a_game(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = len(runs.asked)
    for over, words in (
        ({"side": "training"}, "all or holdout"),
        ({"opponent_generation": 1}, "go together"),
        ({"opponent_run_dir": runs.run_dir, "opponent_generation": 1}, "the same network"),
        ({"generation": 9}, "is not committed"),
    ):
        with pytest.raises(ProgressError, match=words):
            runs.play(**over)
    formats = iter([ACTIVE_FORMAT, "another-format"])

    def other(raw: dict[str, Any]) -> Any:
        return dataclasses.replace(read_run_config(raw), format_id=next(formats))

    monkeypatch.setattr("areneon_ml.progress.public_test.read_run_config", other)
    with pytest.raises(ProgressError, match="different formats"):
        runs.play(opponent_run_dir=runs.run_dir, opponent_generation=2)
    assert len(runs.asked) == before


def test_a_network_that_saw_public_teams_plays_the_held_out_ones_of_its_snapshot_only(
    runs: Runs, tmp_path: Path
) -> None:
    trained = json.loads((SAMPLES / "training-run-config/valid/public-teams.json").read_text())
    raw = json.loads(json.dumps(tiny_config().raw))
    raw |= {field: trained[field] for field in ("team_dataset", "public_teams")}
    config = read_run_config(raw)
    run_dir = tmp_path / "run"
    make_loop(run_dir, config, PrivatePlayer(config=config)).run(1)
    snapshot = raw["public_teams"]["snapshot_hash"]
    for over in ({"side": "all", "snapshot_hash": snapshot}, {"side": "holdout"}):
        for who in ({"run_dir": run_dir}, {"opponent_run_dir": run_dir, "opponent_generation": 1}):
            with pytest.raises(ProgressError, match="trained on public teams"):
                runs.play(**(who | over))
    shown = runs.play(run_dir=run_dir, side="holdout", snapshot_hash=snapshot)
    assert shown["side"] == "holdout"
    stored = layout.read_json(run_dir / layout.CONFIG)
    layout.write_json(run_dir / layout.CONFIG, stored | {
        "lineage_id": "private-x",
        "private_pool": {
            "data_class": "private", "snapshot_hash": SNAPSHOT, "pool_commitment": SNAPSHOT,
            "share_permille": 1,
        },
    })  # fmt: skip
    with pytest.raises(ProgressError, match="private-test"):
        runs.play(run_dir=run_dir, side="holdout", snapshot_hash=snapshot)


def test_the_child_gets_the_request_and_only_its_fixed_words_are_shown(
    runs: Runs, tmp_path: Path
) -> None:
    node = tmp_path / "node"

    def says(script: str) -> PublicTestRequest:
        node.write_text(f"#!/bin/sh\n{script}\n")
        node.chmod(0o755)
        return runs.request(node=str(node))

    assert node_child(says("cat"), {"side": "all"}) == {"side": "all"}
    for line, shown in (
        ("public-teams: a source is past its last day", "a source is past its last day"),
        ("private-test: too_few_teams", "too_few_teams"),
        ("Error: Pikachu", "public-test: failed"),
        ("", "public-test: failed"),
    ):
        with pytest.raises(ProgressError) as caught:
            node_child(says(f"echo noise >&2; echo '{line}' >&2; exit 1"), {})
        assert shown in str(caught.value)
        assert "Pikachu" not in str(caught.value)


def test_the_command(
    runs: Runs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[PublicTestRequest] = []

    def run(request: PublicTestRequest) -> dict[str, Any]:
        seen.append(request)
        return {"record": "x"}

    monkeypatch.setattr("areneon_ml.loop.__main__.run_public_test", run)
    argv = [
        "public-test", "--run-dir", str(runs.run_dir), "--generation", "1",
        "--engine-data", "data.json", "--snapshot-hash", SNAPSHOT, "--out", "out",
    ]  # fmt: skip
    assert main([*argv, "--side", "holdout", "--max-pairs", "3"]) == 0
    assert json.loads(capsys.readouterr().out) == {"record": "x"}
    assert (seen[0].side, seen[0].max_pairs, seen[0].generation) == ("holdout", 3, 1)

    def refuse(_: PublicTestRequest) -> dict[str, Any]:
        raise ProgressError("public-test: failed")

    monkeypatch.setattr("areneon_ml.loop.__main__.run_public_test", refuse)
    assert main(argv) in (EXIT_REFUSED, EXIT_FAULT)
