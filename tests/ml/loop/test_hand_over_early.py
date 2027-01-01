"""``--hand-over-early``: the early load workers' results come over while games are still played.
What is trained and written is the same, whatever happens to a worker or an attempt meanwhile."""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner import early, parallel
from areneon_ml.learner.early import EarlyLoad
from areneon_ml.loop.driver import Loop, LoopError
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.play import PlayRequest
from areneon_ml.loop.start_point_import import import_start_point

from tests.ml.learner.test_early import bodies, spool
from tests.ml.loop import test_early_load
from tests.ml.loop import test_train_beside as beside
from tests.ml.loop.support import make_loop, manifests
from tests.ml.loop.test_early_load import scratch
from tests.ml.loop.test_native_run import NativePlayer
from tests.ml.loop.test_start_point import branch
from tests.ml.loop.test_train_before_stream import FinishedPlayer, early_loop, nothing, until
from tests.ml.loop.test_train_beside import files, threads

plain = beside.plain
trained_by = beside.trained_by


@pytest.fixture(autouse=True)
def often(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(early, "TAKE_SECONDS", 0.02)
    monkeypatch.setattr(early, "LOOK_SECONDS", 0.02)


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[EarlyLoad]:
    """Every ``EarlyLoad`` that takes results over, in order."""
    found: list[EarlyLoad] = []
    real = EarlyLoad.take_over

    def take_over(self: EarlyLoad, stop: threading.Event) -> None:
        found.append(self)
        real(self, stop)

    monkeypatch.setattr(EarlyLoad, "take_over", take_over)
    return found


class SlowPlayer(FinishedPlayer):
    """Its finished Episodes lie there for a while before it says that they are all."""

    def __init__(self, during: Any, **more: Any) -> None:
        super().__init__(**more)
        self.during = during

    def play(self, request: PlayRequest) -> None:
        real = NativePlayer.play

        def play(player: NativePlayer, asked: PlayRequest) -> None:
            real(player, asked)
            found = bodies((asked.out_dir / "stream.jsonl").read_text())
            for episode, body in found.items():
                spool(asked.out_dir, 1, episode, body)
            self.during(asked.out_dir, len(found))

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(NativePlayer, "play", play)
            super().play(request)


def over_loop(run_dir: Path, during: Any, **more: Any) -> Loop:
    loop = early_loop(run_dir, SlowPlayer(during, **more))
    loop.hand_over_early = True
    return loop


def test_rounds_whose_results_came_over_during_the_games_are_the_same_bytes(
    tmp_path: Path, plain: Path, trained_by: list[str], loads: list[EarlyLoad]
) -> None:
    niceness: list[int] = []
    own = os.getpriority(os.PRIO_PROCESS, 0)

    def during(_out: Path, games: int) -> None:
        until(lambda: loads and len(loads[-1]._taken) == games)
        (taker,) = threads("take-over")
        assert taker.native_id is not None
        niceness.append(os.getpriority(os.PRIO_PROCESS, taker.native_id))
        assert os.getpriority(os.PRIO_PROCESS, 0) == own  # the driver itself is as it was

    over_loop(tmp_path, during).run(3)
    assert niceness == [max(own, early.NICENESS)] * 3
    assert trained_by == ["train-beside"] * 3
    assert files(tmp_path) == files(plain)
    assert scratch(tmp_path) == []
    assert all(load._taken == {} for load in loads)


def test_a_run_from_a_stored_round_is_the_same_bytes_with_every_early_step(
    tmp_path: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch, loads: list[EarlyLoad]
) -> None:
    """Its first update begins with the earlier run's Adam state, before its stream is there."""
    earlier, usual, over = (tmp_path / name for name in ("earlier", "usual", "over"))
    make_loop(earlier).run(2)
    config = branch(earlier)
    for run_dir in (usual, over):
        import_start_point(earlier, run_dir, config)
    player = NativePlayer()
    player.config = config
    loop = make_loop(usual, config, player)
    loop.native = NativeRun({}, {}, wave=True, parallel_checks=True)
    loop.run(3)
    trained_by.clear()

    def during(_out: Path, games: int) -> None:
        until(lambda: loads and len(loads[-1]._taken) == games)

    monkeypatch.setattr(
        test_early_load, "make_loop", lambda run_dir, player: make_loop(run_dir, config, player)
    )

    def without_a_stream(out: Path) -> None:
        beside.wait_for_the_update(out)
        assert not (out / "attempts" / "1" / "stream.jsonl").exists()

    loop = over_loop(over, during, before=without_a_stream)
    vars(loop.player)["config"] = config
    loop.run(3)
    assert trained_by == ["train-beside"] * 3
    assert files(over) == files(usual)


def test_the_results_of_a_voided_attempt_are_dropped(
    tmp_path: Path, plain: Path, trained_by: list[str], loads: list[EarlyLoad]
) -> None:
    def during(out: Path, games: int) -> None:
        stream = out / "stream.jsonl"  # an attempt that is still played has none
        stream.rename(out / "later")
        shutil.move(out / "attempts" / "1", out / "attempts" / "0")
        until(lambda: loads and {key[0] for key in loads[-1]._taken} == {"0"})
        until(lambda: len(loads[-1]._taken) == games)
        shutil.rmtree(out / "attempts" / "0")
        until(lambda: loads[-1]._taken == {})
        (out / "later").rename(stream)

    over_loop(tmp_path, during).run(1)
    assert trained_by == ["train-beside"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


@pytest.mark.parametrize("when", ["before", "while"])
def test_a_worker_that_ends_during_the_games_costs_only_time(  # noqa: PLR0913, PLR0917
    tmp_path: Path,
    plain: Path,
    trained_by: list[str],
    loads: list[EarlyLoad],
    monkeypatch: pytest.MonkeyPatch,
    when: str,
) -> None:
    real = early._receive

    def lost(worker: Any, connection: Any) -> bytes | None:
        answer = real(worker, connection)
        during_games = threading.current_thread().name == "take-over"
        blob = during_games and answer is not None and not answer.startswith(b"{")
        return None if blob else answer

    if when == "while":
        monkeypatch.setattr(early, "_receive", lost)

    def during(_out: Path, _games: int) -> None:
        until(lambda: loads)
        if when == "before":
            for process in loads[-1].processes:
                process.kill()
        until(lambda: not threads("take-over"))

    over_loop(tmp_path, during, verdict=nothing).run(1)
    assert trained_by == ["MainThread"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_a_result_there_is_no_memory_for_costs_only_time(
    tmp_path: Path,
    plain: Path,
    trained_by: list[str],
    loads: list[EarlyLoad],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = parallel.unpack_piece
    failed: list[bool] = []

    def unpack(blob: bytes) -> Any:
        if threading.current_thread().name == "take-over" and not failed:
            failed.append(True)
            raise MemoryError
        return real(blob)

    monkeypatch.setattr(parallel, "unpack_piece", unpack)

    def during(_out: Path, _games: int) -> None:
        until(lambda: failed and not threads("take-over"))

    over_loop(tmp_path, during, verdict=nothing).run(1)
    assert trained_by == ["MainThread"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_one_missing_result_leaves_the_taken_ones_for_the_stream(
    tmp_path: Path,
    plain: Path,
    trained_by: list[str],
    loads: list[EarlyLoad],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = EarlyLoad._read_games
    monkeypatch.setattr(
        EarlyLoad, "_read_games", lambda self, episodes: real(self, [*episodes, "f" * 64])
    )

    def during(_out: Path, games: int) -> None:
        until(lambda: loads and len(loads[-1]._taken) == games)

    over_loop(tmp_path, during, verdict=beside.wait_for_the_update).run(1)
    assert trained_by == ["train-beside"]  # from the stream, with every early result
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_a_play_that_fails_ends_the_taking_over(tmp_path: Path, loads: list[EarlyLoad]) -> None:
    def fails(_out: Path, _games: int) -> None:
        until(lambda: loads and loads[-1]._taken)
        raise LoopError("the play failed")

    began = time.monotonic()
    with pytest.raises(LoopError, match="the play failed"):
        over_loop(tmp_path, fails).run(1)
    assert threads("take-over") == threads("load-beside") == []
    assert time.monotonic() - began < early.ANSWER_SECONDS


def test_the_option_is_off_by_default_and_needs_training_before_the_stream(tmp_path: Path) -> None:
    loop = early_loop(tmp_path)
    assert loop.hand_over_early is False
    loop.hand_over_early, loop.train_before_stream = True, False
    with pytest.raises(LoopError, match="needs --train-before-stream"):
        loop.run(1)
