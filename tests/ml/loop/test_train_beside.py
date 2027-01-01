"""``--train-beside-checks``: the learner's update runs while the generation is still checked. With
the checks passed every file is the bytes of a run that trains afterwards; without, nothing of the
update is left anywhere.

Run as a program, this module is a run that dies between the update and the verdict."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.early import EarlyLoad
from areneon_ml.learner.state import pack_state
from areneon_ml.learner.trainer import Learner
from areneon_ml.loop import layout, train_ahead
from areneon_ml.loop.driver import Loop, LoopError
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.play import PlayRequest
from areneon_ml.loop.train_ahead import TrainAhead, TrainAheadError

from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_early import WAIT
from tests.ml.loop.support import make_loop, manifests
from tests.ml.loop.test_early_load import CheckedPlayer, beside_loop, scratch
from tests.ml.loop.test_native_run import NativePlayer

ROOT = Path(__file__).resolve().parents[3]
DIED = 9


def threads(name: str) -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == name]


#: The update of the generation in play.
UPDATES: list[TrainAhead] = []


def wait_for_the_update(_out: Path) -> None:
    """The checks take longer than the read and the update: both end while they still run."""
    deadline = time.monotonic() + WAIT
    while (thread := UPDATES[-1]._thread) is None or thread.is_alive():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def wait_for_the_reader() -> None:
    """It ends by itself only when it has seen that the attempt is voided."""
    for reader in threads("load-beside"):
        reader.join(WAIT)
        assert not reader.is_alive()


def ahead_loop(run_dir: Path, verdict: Callable[[Path], None] = wait_for_the_update) -> Loop:
    loop = beside_loop(run_dir, CheckedPlayer(verdict))
    loop.train_beside_checks = True
    real = loop._early_load

    def early_load(
        generation: int, ahead: TrainAhead | None = None, *, begun: bool = False
    ) -> EarlyLoad | None:
        assert ahead is not None
        UPDATES.append(ahead)
        return real(generation, ahead, begun=begun)

    vars(loop)["_early_load"] = early_load
    return loop


def files(run_dir: Path) -> dict[str, bytes]:
    """Every file of the run but the timings."""
    return {
        str(path.relative_to(run_dir)): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and "metrics" not in path.parts and path.name != "run.lock"
    }


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("plain")
    loop = make_loop(run_dir, player=NativePlayer())
    loop.native = NativeRun({}, {}, wave=True, parallel_checks=True)
    loop.run(3)
    return run_dir


@pytest.fixture
def trained_by(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of the thread of every update, in order."""
    names: list[str] = []
    real = Learner.train

    def train(self: Learner, *args: Any) -> Any:
        names.append(threading.current_thread().name)
        return real(self, *args)

    monkeypatch.setattr(Learner, "train", train)
    return names


def test_rounds_trained_beside_their_checks_are_the_same_bytes(
    tmp_path: Path, plain: Path, trained_by: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    ahead_loop(tmp_path).run(3)
    assert trained_by == ["train-beside"] * 3
    assert files(tmp_path) == files(plain)
    said = capsys.readouterr().err
    assert all(f"generation {n}: trained beside the checks" in said for n in (1, 2, 3))
    assert scratch(tmp_path) == []


def test_until_the_verdict_nothing_of_the_update_is_on_disk(tmp_path: Path) -> None:
    before: list[set[str]] = []
    seen: list[set[str]] = []

    def verdict(out: Path) -> None:
        wait_for_the_update(out)
        assert threads("train-beside") == []
        seen.append(set(files(tmp_path)))

    class Player(CheckedPlayer):
        def play(self, request: PlayRequest) -> None:
            before.append(set(files(tmp_path)))
            super().play(request)

    loop = ahead_loop(tmp_path)
    loop.player = Player(verdict)
    loop.run(2)
    for earlier, now in zip(before, seen, strict=True):
        new = {Path(name).name for name in now - earlier}
        assert not any(n.startswith("learner") or n.endswith(".safetensors") for n in new)
        assert not new & {"train-report.json", "manifest.json", "preview.json", "battle.json"}


def test_a_failed_check_leaves_the_learner_and_the_run_as_they_were(
    tmp_path: Path, plain: Path, trained_by: list[str]
) -> None:
    states: list[str] = []

    def verdict(out: Path) -> None:
        wait_for_the_update(out)
        if out.name.endswith("2") or "000002" in str(out):
            raise LoopError("the re-score differs")

    loop = ahead_loop(tmp_path, verdict)
    loop._on_stage = lambda _g, stage: (
        states.append(pack_state(loop._learner).hash)  # type: ignore[arg-type]
        if stage == "committed"
        else None
    )
    with pytest.raises(LoopError, match="re-score differs"):
        loop.run(3)
    assert trained_by == ["train-beside"] * 2
    assert loop._learner is not None
    assert pack_state(loop._learner).hash == states[-1]
    assert not layout.generation_dir(tmp_path, 2).exists()
    assert not (tmp_path / "metrics" / "g000002.json").exists()
    ahead_loop(tmp_path).run(3)
    assert manifests(tmp_path) == manifests(plain)


def test_a_failed_play_that_took_the_link_away_ends_the_update_quietly(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    def fails(out: Path) -> None:
        wait_for_the_update(out)
        for link in (tmp_path / "native").glob(".stream-*"):
            link.unlink()
        wait_for_the_reader()
        raise LoopError("the play failed")

    loop = ahead_loop(tmp_path, fails)
    with pytest.raises(LoopError, match="the play failed"):
        loop.run(1)
    assert loop._learner is not None
    assert loop._learner.generation == 0
    assert "Traceback" not in capfd.readouterr().err


def test_a_failed_check_ends_an_update_that_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    began = threading.Event()
    halted: list[bool] = []
    real = Learner._count_pass

    def slow(self: Learner, *args: Any) -> None:
        began.set()
        halt = self.halt
        assert halt is not None
        halted.append(halt.wait(WAIT))  # the checks fail while this minibatch is worked on
        if not halted[-1]:
            raise RuntimeError("nobody ended the update")
        real(self, *args)

    monkeypatch.setattr(Learner, "_count_pass", slow)

    def fails(_out: Path) -> None:
        assert began.wait(WAIT)
        raise LoopError("the shadow differs")

    loop = ahead_loop(tmp_path, fails)
    with pytest.raises(LoopError, match="shadow differs"):
        loop.run(1)
    assert halted == [True]
    assert threads("train-beside") == []


def test_an_update_that_ran_out_of_memory_is_made_after_the_checks(
    tmp_path: Path,
    plain: Path,
    trained_by: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real = Learner._count_pass
    steps: list[None] = []

    def full(self: Learner, *args: Any) -> None:
        real(self, *args)
        steps.append(None)
        if len(steps) == 3:  # after two steps have changed the weights
            raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(Learner, "_count_pass", full)
    ahead_loop(tmp_path).run(2)
    assert trained_by == ["train-beside", "MainThread", "train-beside"]
    two = {k: v for k, v in manifests(plain).items() if k != "g000003"}
    assert manifests(tmp_path) == two
    assert "training beside the checks ended: OutOfMemoryError" in capsys.readouterr().err


def test_a_new_attempt_with_other_games_is_trained_afresh(
    tmp_path: Path, plain: Path, trained_by: list[str]
) -> None:
    """The first attempt is voided after its update; the second one writes a stream of its own."""

    def replayed(out: Path) -> None:
        wait_for_the_update(out)
        stream = out / "attempts" / "1" / "stream.jsonl"
        text = stream.read_text()
        stream.unlink()
        stream.write_text(text)

    ahead_loop(tmp_path, replayed).run(3)
    assert trained_by == ["train-beside", "MainThread"] * 3
    assert manifests(tmp_path) == manifests(plain)


def test_a_voided_attempt_ends_its_update_before_the_next_one_has_played(
    tmp_path: Path, plain: Path, monkeypatch: pytest.MonkeyPatch, trained_by: list[str]
) -> None:
    """The play side deletes a voided attempt and plays again within the same call."""
    began, halted = threading.Event(), threading.Event()
    real = Learner._count_pass

    def slow(self: Learner, *args: Any) -> None:
        if self.halt is not None:
            began.set()
            if self.halt.wait(WAIT):
                halted.set()
            else:
                raise RuntimeError("nobody ended the update")
        real(self, *args)

    monkeypatch.setattr(Learner, "_count_pass", slow)
    seen: list[tuple[bool, str]] = []
    loop = ahead_loop(tmp_path)

    def replayed(out: Path) -> None:
        assert loop._learner is not None
        assert began.wait(WAIT)
        stream = out / "attempts" / "1" / "stream.jsonl"
        text = stream.read_text()
        stream.unlink()
        wait_for_the_reader()  # the second attempt plays
        seen.append((halted.is_set(), pack_state(loop._learner).hash))
        stream.write_text(text)

    loop.player = CheckedPlayer(replayed)
    loop.run(1)
    first = layout.read_json(layout.generation_dir(plain, 0) / layout.MANIFEST)
    assert seen == [(True, first["learner_state_hash"])]
    assert trained_by == ["train-beside", "MainThread"]
    assert manifests(tmp_path)["g000001"] == manifests(plain)["g000001"]


def test_an_attempt_that_is_voided_while_its_stream_is_read_is_not_trained(
    tmp_path: Path, trained_by: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    voided = threading.Event()
    real = EarlyLoad._join

    def join(self: EarlyLoad, *args: Any) -> Any:
        if threading.current_thread().name == "load-beside":
            assert voided.wait(WAIT)
        return real(self, *args)

    monkeypatch.setattr(EarlyLoad, "_join", join)

    def replayed(out: Path) -> None:
        stream = out / "attempts" / "1" / "stream.jsonl"
        while not list((tmp_path / "native").glob(".stream-*")):
            time.sleep(0.01)
        text = stream.read_text()
        stream.unlink()
        voided.set()
        wait_for_the_reader()
        stream.write_text(text)

    ahead_loop(tmp_path, replayed).run(1)
    assert trained_by == ["MainThread"]


def test_a_session_that_dies_before_the_verdict_goes_on_as_if_nothing_was_trained(
    tmp_path: Path, plain: Path
) -> None:
    died = subprocess.run(
        [sys.executable, "-m", "tests.ml.loop.test_train_beside", str(tmp_path)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        timeout=300,
        check=False,
        capture_output=True,
        text=True,
    )
    assert died.returncode == DIED, died.stderr
    assert "generation 2: the update has ended" in died.stdout
    assert layout.generation_dir(tmp_path, 1).exists()
    assert not layout.generation_dir(tmp_path, 2).exists()
    ahead_loop(tmp_path).run(3)
    assert manifests(tmp_path) == manifests(plain)


def test_the_option_is_off_by_default_and_refused_where_it_cannot_work(tmp_path: Path) -> None:
    loop = beside_loop(tmp_path, CheckedPlayer(wait_for_the_update))
    assert loop.train_beside_checks is False
    loop.train_beside_checks = True
    loop.load_beside_checks = False
    with pytest.raises(LoopError, match="needs --load-beside-checks"):
        loop.run(1)
    loop.load_beside_checks = True
    loop.learner_cuda_graphs, loop.learner_micro_batch = True, 4
    with pytest.raises(LoopError, match="CUDA graphs"):
        loop.run(1)


@pytest.mark.parametrize("block", ["imitation", "search_distill"])
def test_a_run_whose_update_needs_more_than_its_games_is_refused(
    tmp_path: Path, block: str
) -> None:
    loop = ahead_loop(tmp_path)
    object.__setattr__(loop.config.ppo, block, object())
    with pytest.raises(LoopError, match="labels or a teacher"):
        loop.run(1)


def an_update() -> tuple[TrainAhead, Learner, Sequence[Any]]:
    loop = make_loop(Path("unused"), tiny_config())
    learner = loop._new_learner()
    return TrainAhead(learner, 1), learner, []


def test_only_the_same_list_of_games_gets_the_update() -> None:
    ahead, learner, games = an_update()
    before = pack_state(learner).hash
    assert ahead.report(games) is None  # nothing was trained
    ahead.begin(games)
    with pytest.raises(TrainAheadError, match="once"):
        ahead.begin(games)
    assert ahead.report([]) is None  # an equal list is another one
    assert pack_state(learner).hash == before
    assert learner.halt is None
    again = TrainAhead(learner, 1)
    again.begin(games)
    assert again.report(games) is not None
    again.close()  # what was taken stays
    assert learner.generation == 1


def test_a_restore_that_failed_is_not_taken_for_done(monkeypatch: pytest.MonkeyPatch) -> None:
    ahead, learner, games = an_update()
    before = pack_state(learner).hash
    ahead.begin(games)
    while threads("train-beside"):
        time.sleep(0.01)
    with monkeypatch.context() as broken:
        broken.setattr(train_ahead, "restore_state", lambda *_: 1 / 0)
        for _ in range(2):
            with pytest.raises(ZeroDivisionError):
                ahead.close()
    ahead.close()
    assert pack_state(learner).hash == before


def _die(run_dir: Path) -> None:  # pragma: no cover - runs in a process of its own
    def verdict(out: Path) -> None:
        wait_for_the_update(out)
        if "000002" in str(out):
            print("generation 2: the update has ended", flush=True)
            os._exit(DIED)

    ahead_loop(run_dir, verdict).run(3)


if __name__ == "__main__":  # pragma: no cover
    _die(Path(sys.argv[1]))
