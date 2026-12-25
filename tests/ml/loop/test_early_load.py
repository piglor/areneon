"""``--early-load-workers``: Episodes encoded while the generation plays. The generations are the
same bytes, the metrics say what became of every Episode, and no worker outlives its generation."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.early import EarlyLoad
from areneon_ml.loop import layout
from areneon_ml.loop.driver import Loop, LoopError
from areneon_ml.loop.metrics import read_run_metrics
from areneon_ml.loop.play import PlayRequest

from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_early import WAIT, bodies, spool
from tests.ml.loop.support import FakePlayer, make_loop, manifests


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
