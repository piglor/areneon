"""``ppo.rounds_behind``: every round but the first is played by the pair before the newest one, and
everything the run writes says so."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.driver import ConfigRefusedError, LoopError, sources_registry
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.report.model import ReportError, read_train_report

from tests.ml.learner.support import tiny_config
from tests.ml.loop.support import FakePlayer, Killed, killer, make_loop, manifests
from tests.ml.loop.test_early_load import CheckedPlayer, beside_loop
from tests.ml.loop.test_early_start_check import Reloading
from tests.ml.loop.test_train_beside import ahead_loop, files

BEHIND = tiny_config(rounds_behind=1)


def manifest(run_dir: Path, generation: int) -> Any:
    return layout.read_json(layout.generation_dir(run_dir, generation) / layout.MANIFEST)


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("behind")
    make_loop(run_dir, BEHIND, FakePlayer(config=BEHIND)).run(4)
    return run_dir


def pairs(run_dir: Path, rounds: int) -> list[dict[str, str]]:
    return [manifest(run_dir, g)["checkpoints"] for g in range(rounds + 1)]


def test_a_round_is_played_by_the_pair_before_the_newest(tmp_path: Path) -> None:
    player = FakePlayer(config=BEHIND)
    make_loop(tmp_path, BEHIND, player).run(4)
    made = pairs(tmp_path, 4)
    asked = [{"preview": r.preview, "battle": r.battle} for r in player.requests]
    assert asked == [made[0], made[0], made[1], made[2]]
    for request in player.requests:
        record = layout.read_json(
            layout.generation_dir(tmp_path, request.generation) / "league-run.json"
        )
        assert record["pair_policy_id"] == request.policy_id


def test_the_first_round_is_the_one_of_a_run_without_the_setting(
    finished: Path, tmp_path: Path
) -> None:
    make_loop(tmp_path).run(2)
    plain, behind = pairs(tmp_path, 2), pairs(finished, 2)
    assert plain[:2] == behind[:2]
    assert plain[2] != behind[2]


def test_the_report_says_how_far_the_two_pairs_are_apart(finished: Path) -> None:
    for generation in (1, 2, 3):
        raw = layout.read_json(layout.generation_dir(finished, generation) / "train-report.json")
        read_train_report(raw)
        for role in raw.values():
            assert role["rounds_behind"] == (0 if generation == 1 else 1)
            assert 0 < role["behind_weight"] <= 1
            assert (role["behind_kl"] == 0.0) == (generation == 1)
    heavy = {**raw, "battle": {**raw["battle"], "behind_weight": 1.5}}
    with pytest.raises(ReportError, match="from 0 to 1"):
        read_train_report(heavy)
    del raw["battle"]["behind_kl"]
    with pytest.raises(ReportError, match="come together"):
        read_train_report(raw)


def test_the_sources_name_the_pair_that_played(finished: Path) -> None:
    made = pairs(finished, 4)
    registry = sources_registry(finished)
    played = [registry[manifest(finished, g)["training_set_hash"]] for g in range(1, 5)]
    assert played == [sorted(made[g].values()) for g in (0, 0, 1, 2)]


@pytest.mark.parametrize("generation", [1, 2, 3])
def test_a_run_killed_in_a_round_goes_on_with_the_same_pairs(
    finished: Path, tmp_path: Path, generation: int
) -> None:
    with pytest.raises(Killed):
        make_loop(tmp_path, BEHIND, FakePlayer(config=BEHIND), killer(generation, "played")).run(4)
    make_loop(tmp_path, BEHIND, FakePlayer(config=BEHIND)).run(4)
    assert manifests(tmp_path) == manifests(finished)


def test_the_pair_sent_ahead_is_the_one_that_plays(finished: Path, tmp_path: Path) -> None:
    class Player(Reloading):
        def __init__(self, run_dir: Path) -> None:
            super().__init__(run_dir)
            self.config = BEHIND

    player = Player(tmp_path)
    loop = make_loop(tmp_path, BEHIND, player)
    loop.early_start_check = True
    loop.run(4)
    sent, played = player.asked[::2], player.asked[1::2]
    assert [what[1:] for what in sent] == [what[1:] for what in played]
    assert manifests(tmp_path) == manifests(finished)


def test_trained_beside_the_checks_it_is_the_same_bytes(tmp_path: Path) -> None:
    plain, ahead = tmp_path / "plain", tmp_path / "ahead"
    for run_dir in (plain, ahead):
        loop = (
            ahead_loop(run_dir)
            if run_dir == ahead
            else beside_loop(run_dir, CheckedPlayer(lambda _out: None))
        )
        loop.config = BEHIND
        loop.player.config = BEHIND  # type: ignore[attr-defined]
        loop.run(3)
    assert files(plain) == files(ahead)


def test_an_older_pair_that_is_gone_or_changed_stops_the_run(
    finished: Path, tmp_path: Path
) -> None:
    make_loop(tmp_path, BEHIND, FakePlayer(config=BEHIND)).run(2)
    older = pairs(finished, 1)[1]["battle"]
    path = tmp_path / "checkpoints" / f"{older}.safetensors"
    good = path.read_bytes()
    path.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(LoopError, match="generation 1: its battle checkpoint"):
        make_loop(tmp_path, BEHIND, FakePlayer(config=BEHIND)).run(3)
    path.unlink()
    with pytest.raises(LoopError, match="generation 1: its battle checkpoint"):
        make_loop(tmp_path, BEHIND, FakePlayer(config=BEHIND)).run(3)


def test_several_play_units_are_refused(tmp_path: Path) -> None:
    loop = make_loop(tmp_path, BEHIND, FakePlayer(config=BEHIND))
    loop.native = NativeRun({}, {}, wave=True, units=2)
    with pytest.raises(ConfigRefusedError, match="play unit"):
        loop.run(1)
    assert json.dumps(BEHIND.raw["ppo"]["rounds_behind"]) == "1"
