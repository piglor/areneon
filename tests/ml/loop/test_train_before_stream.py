"""``--train-before-stream``: the update starts when the last game is finished. It counts only if
the stream then holds the very bytes it was made from and every check passes."""

from __future__ import annotations

import json
import os
import shutil
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.training import stream_episodes
from areneon_ml.learner import early
from areneon_ml.learner.early import EarlyLoad, _Keeper
from areneon_ml.learner.state import pack_state
from areneon_ml.learner.trainer import Learner
from areneon_ml.loop import layout
from areneon_ml.loop.driver import Loop, LoopError
from areneon_ml.loop.play import PlayRequest

from tests.ml.learner.test_early import WAIT, bodies, spool
from tests.ml.loop import test_train_beside as beside
from tests.ml.loop.support import manifests
from tests.ml.loop.test_early_load import scratch
from tests.ml.loop.test_native_run import NativePlayer
from tests.ml.loop.test_train_beside import files, threads, wait_for_the_reader

plain = beside.plain
trained_by = beside.trained_by


def nothing(_out: Path) -> None:
    return


def until(done: Callable[[], object]) -> None:
    deadline = time.monotonic() + WAIT
    while not done():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def wait_for_the_link(out: Path) -> None:
    """The shortest checks: they end when the update has only just begun and the reader has only
    just got hold of the stream."""
    native = out.parents[1] / "native"
    until(lambda: beside.UPDATES[-1]._thread and list(native.glob(".stream-*")))


def word(path: str, value: dict[str, Any]) -> None:
    marker = Path(path)
    part = marker.with_suffix(".tmp")
    part.write_text(json.dumps(value))
    part.rename(marker)


class FinishedPlayer(NativePlayer):
    """A native play that says when its games are finished, then writes the stream, then checks."""

    def __init__(
        self,
        before: Callable[[Path], None] = nothing,
        verdict: Callable[[Path], None] = wait_for_the_link,
    ) -> None:
        super().__init__()
        self.before, self.verdict = before, verdict
        #: What the stream becomes, and the Episodes that have no file of their own.
        self.written: Callable[[str], str] = lambda text: text
        self.unspooled = 0

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        out = request.out_dir
        text = (out / "stream.jsonl").read_text()
        (out / "stream.jsonl").unlink()
        found = bodies(text)
        for episode, body in list(found.items())[self.unspooled :]:
            spool(out, 1, episode, body)
        attempt = out / "attempts" / "1"
        games = {"attempt": 1, "spool": str(attempt.resolve() / "spool"), "episodes": list(found)}
        word(self.states[-1]["finished"], games)
        self.before(out)
        attempt.mkdir(parents=True, exist_ok=True)
        stream = attempt / "stream.jsonl"
        stream.write_text(self.written(text))
        training_set = json.loads((out / "training-set.json").read_text())
        name = {"attempt": 1, "stream_path": str(stream.resolve()), "training_set": training_set}
        word(self.states[-1]["played"], name)
        self.verdict(out)
        if self.written(text) != text:
            stream.write_text(text)
        stream.rename(out / "stream.jsonl")
        shutil.rmtree(out / "attempts")


def early_loop(run_dir: Path, player: FinishedPlayer | None = None) -> Loop:
    loop = beside.ahead_loop(run_dir)
    loop.train_before_stream = True
    loop.player = player or FinishedPlayer()
    return loop


def test_rounds_trained_before_their_stream_are_the_same_bytes(
    tmp_path: Path, plain: Path, trained_by: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    began: list[bool] = []

    def before(out: Path) -> None:
        beside.wait_for_the_update(out)  # it ends before there is a stream
        began.append((out / "attempts" / "1" / "stream.jsonl").exists())

    early_loop(tmp_path, FinishedPlayer(before)).run(3)
    assert began == [False] * 3
    assert trained_by == ["train-beside"] * 3
    assert files(tmp_path) == files(plain)
    said = capsys.readouterr().err
    assert all(f"generation {n}: trained beside the checks" in said for n in (1, 2, 3))
    assert said.count("loaded beside the checks") == 3
    assert "ended:" not in said
    assert scratch(tmp_path) == []
    metrics = layout.read_json(tmp_path / "metrics" / "g000002.json")["early_load"]
    assert metrics["used"] == metrics["episodes"] > 0
    assert set(metrics["loaded"].values()) == {0}


def readers(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Callable[[], set[int]]:
    """The processes that read a whole stream to compare it, by a file each of them leaves."""
    real = stream_episodes
    directory.mkdir()

    def read(*args: Any) -> Any:
        (directory / str(os.getpid())).touch()
        return real(*args)

    monkeypatch.setattr(early, "stream_episodes", read)
    return lambda: {int(path.name) for path in directory.iterdir()}


def test_the_stream_is_compared_outside_the_process_that_trains(
    tmp_path: Path, plain: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its reading would share the interpreter with the update, which then waits for its turns.
    found = readers(monkeypatch, tmp_path / "readers")
    log = tmp_path / "phases.jsonl"
    monkeypatch.setenv("ARENEON_PHASE_LOG", str(log))
    run = tmp_path / "run"
    early_loop(run).run(2)
    assert len(found()) == 2  # one a generation
    assert os.getpid() not in found()
    assert not any(Path(f"/proc/{pid}").exists() for pid in found())
    assert trained_by == ["train-beside"] * 2
    assert manifests(run)["g000002"] == manifests(plain)["g000002"]
    phases = [json.loads(line)["phase"] for line in log.read_text().splitlines()]
    assert phases.count("confirm_stream") == 2
    assert "load_beside" not in phases  # that is a stream the update waits for


@pytest.mark.parametrize("how", ["ended", "failed", "stopped"])
def test_a_comparing_process_that_does_not_answer_costs_only_time(
    tmp_path: Path, plain: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    driver, real = os.getpid(), stream_episodes

    def read(*args: Any) -> Any:
        if os.getpid() != driver:
            if how == "failed":
                raise MemoryError
            os.kill(os.getpid(), signal.SIGKILL if how == "ended" else signal.SIGSTOP)
        return real(*args)

    monkeypatch.setattr(early, "stream_episodes", read)
    monkeypatch.setattr(early, "CONFIRM_SECONDS", 0.5)
    early_loop(tmp_path).run(1)
    assert trained_by == ["train-beside"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_closing_ends_a_comparison_under_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver, real, began = os.getpid(), stream_episodes, tmp_path / "began"

    def read(*args: Any) -> Any:
        assert os.getpid() != driver  # nothing is read again for a play that has failed
        began.touch()
        time.sleep(WAIT)
        return real(*args)

    monkeypatch.setattr(early, "stream_episodes", read)

    def fails(_out: Path) -> None:
        until(began.exists)
        raise LoopError("the re-score differs")

    since = time.monotonic()
    with pytest.raises(LoopError, match="re-score differs"):
        early_loop(tmp_path / "run", FinishedPlayer(verdict=fails)).run(1)
    assert time.monotonic() - since < WAIT


def test_an_update_that_outlasts_the_checks_is_waited_for(
    tmp_path: Path, plain: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Learner._count_pass

    def slow(self: Learner, *args: Any) -> None:
        time.sleep(0.2)
        real(self, *args)

    monkeypatch.setattr(Learner, "_count_pass", slow)
    early_loop(tmp_path).run(2)
    assert trained_by == ["train-beside"] * 2
    assert manifests(tmp_path) == {k: v for k, v in manifests(plain).items() if k != "g000003"}


def changed_result(self: _Keeper, key: Any, body: bytes) -> None:
    """The worker made its result from other bytes than those it says it was given."""
    REAL_ENCODE(self, key, body)
    self.kept[key] = ("0" * 64, self.kept[key][1])


REAL_ENCODE = _Keeper._encode


def swapped(text: str) -> str:
    """The same Episodes in another order."""
    return "".join(reversed(list(bodies(text).values())))


@pytest.mark.parametrize("what", ["digest", "order", "manifest"])
def test_a_stream_of_other_bytes_undoes_the_update(
    tmp_path: Path,
    plain: Path,
    trained_by: list[str],
    monkeypatch: pytest.MonkeyPatch,
    what: str,
) -> None:
    states: list[str] = []
    player = FinishedPlayer(beside.wait_for_the_update, nothing)
    if what == "digest":
        monkeypatch.setattr(_Keeper, "_encode", changed_result)
    elif what == "manifest":
        player.written = swapped  # its hash is not the TrainingSet's
    else:
        real = EarlyLoad._read_games
        monkeypatch.setattr(
            EarlyLoad, "_read_games", lambda self, episodes: real(self, episodes[::-1])
        )
    loop = early_loop(tmp_path, player)

    def verdict(_out: Path) -> None:
        until(lambda: not threads("load-beside"))
        assert loop._learner is not None
        states.append(pack_state(loop._learner).hash)

    player.verdict = verdict
    loop.run(1)
    first = layout.read_json(layout.generation_dir(plain, 0) / layout.MANIFEST)
    assert states == [first["learner_state_hash"]]  # undone while the checks still run
    assert trained_by == ["train-beside", "MainThread"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_an_attempt_that_is_voided_before_its_stream_ends_its_update(
    tmp_path: Path, plain: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    began, halted = threading.Event(), threading.Event()
    real = Learner._count_pass

    def slow(self: Learner, *args: Any) -> None:
        if self.halt is not None:
            began.set()
            if not self.halt.wait(WAIT):
                raise RuntimeError("nobody ended the update")
            halted.set()
        real(self, *args)

    monkeypatch.setattr(Learner, "_count_pass", slow)

    def voided(out: Path) -> None:
        assert began.wait(WAIT)
        shutil.rmtree(out / "attempts" / "1")
        wait_for_the_reader()
        assert halted.is_set()

    early_loop(tmp_path, FinishedPlayer(voided, nothing)).run(1)
    assert trained_by == ["train-beside", "MainThread"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_a_failed_check_leaves_the_learner_and_the_run_as_they_were(
    tmp_path: Path, plain: Path
) -> None:
    def fails(out: Path) -> None:
        beside.wait_for_the_update(out)
        if "000002" in str(out):
            raise LoopError("the re-score differs")

    loop = early_loop(tmp_path, FinishedPlayer(verdict=fails))
    with pytest.raises(LoopError, match="re-score differs"):
        loop.run(3)
    assert loop._learner is not None
    last = layout.read_json(layout.generation_dir(plain, 1) / layout.MANIFEST)
    assert pack_state(loop._learner).hash == last["learner_state_hash"]
    assert not layout.generation_dir(tmp_path, 2).exists()
    early_loop(tmp_path).run(3)
    assert manifests(tmp_path) == manifests(plain)


@pytest.mark.parametrize("unspooled", [1, 2])
def test_an_episode_without_a_file_of_its_own_leaves_the_update_to_the_stream(
    tmp_path: Path, plain: Path, capsys: pytest.CaptureFixture[str], unspooled: int
) -> None:
    player = FinishedPlayer(verdict=lambda _out: wait_for_the_reader())
    player.unspooled = unspooled
    early_loop(tmp_path, player).run(1)
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]
    said = capsys.readouterr().err
    assert f"read as before: {unspooled} missing" in said
    assert "ended:" not in said


def test_one_missing_result_keeps_the_others_for_the_stream(
    tmp_path: Path, plain: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first Episode has its file, another has none: the workers still hold the rest."""
    real = EarlyLoad._read_games
    answers: list[Any] = []

    def ask(self: EarlyLoad, episodes: list[str]) -> Any:
        answers.append(real(self, [*episodes, "f" * 64]))
        return answers[-1]

    monkeypatch.setattr(EarlyLoad, "_read_games", ask)
    early_loop(tmp_path, FinishedPlayer(verdict=beside.wait_for_the_update)).run(1)
    assert answers == [None]
    assert trained_by == ["train-beside"]  # from the stream, with every early result
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_a_worker_that_ends_while_it_hands_over_costs_only_time(
    tmp_path: Path, plain: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = EarlyLoad._collect

    def collect(self: EarlyLoad, path: Path | None, *args: Any) -> Any:
        if path is None:
            self.processes[0].kill()
            self.processes[0].join()
        return real(self, path, *args)

    monkeypatch.setattr(EarlyLoad, "_collect", collect)
    early_loop(tmp_path, FinishedPlayer(verdict=nothing)).run(1)
    assert trained_by == ["MainThread"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_a_play_that_never_says_its_games_are_finished_trains_from_the_stream(
    tmp_path: Path, plain: Path, trained_by: list[str]
) -> None:
    loop = beside.ahead_loop(tmp_path)
    loop.train_before_stream = True
    loop.run(1)
    assert trained_by == ["train-beside"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_the_option_is_off_by_default_and_needs_training_beside_the_checks(tmp_path: Path) -> None:
    loop = beside.ahead_loop(tmp_path)
    assert loop.train_before_stream is False
    loop.train_before_stream, loop.train_beside_checks = True, False
    with pytest.raises(LoopError, match="needs --train-beside-checks"):
        loop.run(1)
