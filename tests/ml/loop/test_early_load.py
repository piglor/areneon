"""``--early-load-workers``: Episodes encoded while the generation plays. The generations are the
same bytes, the metrics say what became of every Episode, and no worker outlives its generation."""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.early import EarlyLoad
from areneon_ml.learner.trainer import Learner
from areneon_ml.loop import layout
from areneon_ml.loop.driver import Loop, LoopError
from areneon_ml.loop.metrics import read_run_metrics
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.play import PlayRequest

from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_early import WAIT, bodies, spool
from tests.ml.loop.support import FakePlayer, make_loop, manifests
from tests.ml.loop.test_native_run import NativePlayer


class SpoolingPlayer(FakePlayer):
    """Leaves each finished Episode in its attempt's directory before the stream is there."""

    def __init__(self, during: Callable[[Path, dict[str, str]], None]) -> None:
        super().__init__()
        self.during = during

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        out = request.out_dir
        text = (out / "stream.jsonl").read_text()
        (out / "stream.jsonl").unlink()
        self.during(out, bodies(text))
        (out / "stream.jsonl").write_text(text)
        shutil.rmtree(out / "attempts", ignore_errors=True)


def early_loop(
    run_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    during: Callable[[EarlyLoad, Path, dict[str, str]], None],
) -> tuple[Loop, list[EarlyLoad]]:
    """A loop with two early workers; ``during`` acts as the play side while it plays."""
    loads: list[EarlyLoad] = []
    real = EarlyLoad.start

    def start(*args: Any, **kwargs: Any) -> EarlyLoad | None:
        found = real(*args, **kwargs)
        assert found is not None
        loads.append(found)
        return found

    monkeypatch.setattr(EarlyLoad, "start", start)
    player = SpoolingPlayer(lambda out, parts: during(loads[-1], out, parts))
    loop = make_loop(run_dir, player=player)
    loop.early_load_workers = 2
    loop.early_load_mb = 64
    return loop, loads


def finish_all(load: EarlyLoad, out: Path, parts: dict[str, str]) -> None:
    for episode, body in parts.items():
        spool(out, 1, episode, body)
    deadline = time.monotonic() + WAIT
    while load.held().episodes < len(parts):
        assert time.monotonic() < deadline
        time.sleep(0.02)


def metrics(run_dir: Path, generation: int) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(
        (run_dir / "metrics" / f"g{generation:06d}.json").read_text()
    )
    return found


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("plain")
    make_loop(run_dir).run(2)
    return run_dir


def same_run(run_dir: Path, plain: Path) -> None:
    assert manifests(run_dir) == manifests(plain)
    state = "learner-2.safetensors"
    assert (layout.generation_dir(run_dir, 2) / state).read_bytes() == (
        layout.generation_dir(plain, 2) / state
    ).read_bytes()


def test_the_generations_are_the_same_bytes_and_the_metrics_count_the_episodes(
    tmp_path: Path,
    plain: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    loop, loads = early_loop(tmp_path, monkeypatch, finish_all)
    loop.run(2)
    same_run(tmp_path, plain)
    assert "early_load" not in metrics(plain, 1)
    for generation in (1, 2):
        record = read_run_metrics(metrics(tmp_path, generation), tiny_config(), generation)
        early = record["early_load"]
        assert (early["episodes"], early["used"], early["workers"]) == (2, 2, 2)
        assert set(early["loaded"].values()) == {0}
        assert early["limit_bytes"] == 64 << 20
        line = f"generation {generation}: early load: 2 of 2 Episodes were ready"
        assert line in capsys.readouterr().err or generation == 2
    assert len(loads) == 2  # one set of workers for each generation
    assert not any(p.is_alive() for load in loads for p in load.processes)


def test_a_play_that_leaves_nothing_early_is_counted_and_trains_the_same(
    tmp_path: Path, plain: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loop, _ = early_loop(tmp_path, monkeypatch, lambda *_: None)
    loop.run(2)
    same_run(tmp_path, plain)
    early = metrics(tmp_path, 1)["early_load"]
    assert (early["used"], early["loaded"]["missing"]) == (0, 2)
    assert "0 of 2 Episodes were ready; read as before: 2 missing" in capsys.readouterr().err


def test_no_worker_outlives_a_play_that_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(load: EarlyLoad, out: Path, parts: dict[str, str]) -> None:
        finish_all(load, out, parts)
        raise LoopError("the play side stopped")

    loop, loads = early_loop(tmp_path, monkeypatch, broken)
    with pytest.raises(LoopError, match="play side stopped"):
        loop.run(1)
    assert loads
    assert not any(p.is_alive() for load in loads for p in load.processes)


def test_asking_for_it_where_it_cannot_run_is_an_error_not_a_slow_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EarlyLoad, "start", lambda *_, **__: None)
    loop = make_loop(tmp_path)
    loop.early_load_workers = 1
    with pytest.raises(LoopError, match="fork"):
        loop.run(1)


class CheckedPlayer(NativePlayer):
    """A native play that leaves word of its stream and then checks it, with a verdict."""

    def __init__(self, verdict: Callable[[Path], None]) -> None:
        super().__init__()
        self.verdict = verdict

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        out = request.out_dir
        text = (out / "stream.jsonl").read_text()
        for episode, body in bodies(text).items():
            spool(out, 1, episode, body)
        stream = out / "attempts" / "1" / "stream.jsonl"
        (out / "stream.jsonl").rename(stream)
        marker = Path(self.states[-1]["played"])
        word = {
            "attempt": 1,
            "stream_path": str(stream.resolve()),
            "training_set": json.loads((out / "training-set.json").read_text()),
        }
        part = marker.with_suffix(".tmp")
        part.write_text(json.dumps(word))
        part.rename(marker)
        self.verdict(out)
        stream.rename(out / "stream.jsonl")
        shutil.rmtree(out / "attempts")


def beside_loop(run_dir: Path, player: NativePlayer) -> Loop:
    loop = make_loop(run_dir, player=player)
    loop.native = NativeRun({}, {}, wave=True, parallel_checks=True)
    loop.early_load_workers = 2
    loop.early_load_mb = 64
    loop.load_beside_checks = True
    return loop


def scratch(run_dir: Path) -> list[str]:
    return [path.name for path in (run_dir / "native").glob(".*")]


def test_a_stream_loaded_beside_the_checks_trains_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = tmp_path / "plain"
    ordinary = NativePlayer()
    loop = make_loop(plain, player=ordinary)
    loop.native = NativeRun({}, {}, wave=True, parallel_checks=True)
    loop.run(2)
    assert "played" not in ordinary.states[0]
    done: list[bool] = []

    def passes(_out: Path) -> None:
        # The checks take longer than the read: it ends while they still run.
        (reader,) = [t for t in threading.enumerate() if t.name == "load-beside"]
        reader.join(WAIT)
        done.append(not reader.is_alive())

    monkeypatch.chdir(tmp_path)
    beside_loop(Path("beside"), CheckedPlayer(passes)).run(2)  # a relative run directory too
    assert done == [True, True]
    same_run(tmp_path / "beside", plain)
    said = capsys.readouterr().err
    for generation in (1, 2):
        assert (
            f"generation {generation}: early load: 2 of 2 Episodes were ready, loaded beside "
            "the checks" in said
        )
    assert scratch(tmp_path / "beside") == []


def test_nothing_is_trained_when_a_check_fails_after_the_stream_was_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[bool] = []
    loads: list[EarlyLoad] = []
    real = EarlyLoad.start

    def start(*args: Any, **kwargs: Any) -> EarlyLoad | None:
        load = real(*args, **kwargs)
        assert load is not None
        loads.append(load)
        return load

    monkeypatch.setattr(EarlyLoad, "start", start)

    def fails(_out: Path) -> None:
        ahead = loads[-1]._ahead
        assert ahead is not None
        ahead._thread.join(WAIT)
        loaded.append(ahead._found is not None)
        raise LoopError("the re-score differs")

    loop = beside_loop(tmp_path, CheckedPlayer(fails))
    learner_steps: list[Any] = []
    monkeypatch.setattr(Learner, "train", lambda *args: learner_steps.append(args))
    with pytest.raises(LoopError, match="re-score differs"):
        loop.run(1)
    assert loaded == [True]
    assert learner_steps == []
    assert not layout.generation_dir(tmp_path, 1).exists()
    assert not any(path.name.startswith(".stream") for path in (tmp_path / "native").glob(".*"))
    assert not any(p.is_alive() for p in loads[-1].processes)


def test_a_start_without_the_option_removes_the_stream_a_killed_run_left(tmp_path: Path) -> None:
    def native(run_dir: Path) -> Loop:
        loop = make_loop(run_dir, player=NativePlayer())
        loop.native = NativeRun({}, {}, wave=True)
        return loop

    native(tmp_path).run(1)
    left = [tmp_path / "native" / f".{name}-g000002.jsonl" for name in ("stream", "episode")]
    for path in left:
        path.write_text("a whole generation or an Episode of it")
    native(tmp_path).run(1)
    assert not any(path.exists() for path in left)
