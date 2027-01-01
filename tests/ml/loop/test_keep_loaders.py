"""``--keep-loaders``: the early load workers are forked once for the run. What is trained and
written is the same, also when the generation before did not end well for them."""

from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner import early
from areneon_ml.learner.early import EarlyLoad
from areneon_ml.loop.driver import Loop, LoopError

from tests.ml.loop import test_train_beside as beside
from tests.ml.loop.test_early_load import scratch
from tests.ml.loop.test_train_before_stream import FinishedPlayer, early_loop
from tests.ml.loop.test_train_beside import files

plain = beside.plain
trained_by = beside.trained_by


@pytest.fixture
def crews(monkeypatch: pytest.MonkeyPatch) -> list[list[Any]]:
    """The processes each generation worked with: its workers, then the comparing process."""
    monkeypatch.setattr(early, "LOOK_SECONDS", 0.02)
    monkeypatch.setattr(early, "TAKE_SECONDS", 0.02)
    found: list[list[Any]] = []
    real = EarlyLoad.follow

    def follow(self: EarlyLoad, *args: Any, **kwargs: Any) -> None:
        real(self, *args, **kwargs)
        assert self._reader is not None
        found.append([*self.processes, self._reader[0]])

    monkeypatch.setattr(EarlyLoad, "follow", follow)
    return found


def kept_loop(run_dir: Path, player: FinishedPlayer | None = None) -> Loop:
    loop = early_loop(run_dir, player)
    loop.hand_over_early = True
    loop.keep_loaders = True
    return loop


def pids(processes: list[Any]) -> list[int]:
    return [process.pid for process in processes]


def test_rounds_with_kept_workers_are_the_same_bytes_and_start_no_others(
    tmp_path: Path, plain: Path, trained_by: list[str], crews: list[list[Any]]
) -> None:
    kept_loop(tmp_path).run(3)
    assert pids(crews[0]) == pids(crews[1]) == pids(crews[2])
    assert trained_by == ["train-beside"] * 3
    assert files(tmp_path) == files(plain)
    assert scratch(tmp_path) == []
    assert not any(process.is_alive() for process in crews[0])  # they end with the run


def test_without_the_option_every_round_has_its_own_workers(
    tmp_path: Path, plain: Path, crews: list[list[Any]]
) -> None:
    early_loop(tmp_path).run(3)
    assert len({pid for processes in crews for pid in pids(processes)}) == 9
    assert files(tmp_path) == files(plain)


def test_a_worker_killed_while_games_are_played_is_replaced_in_the_next_round(
    tmp_path: Path, plain: Path, crews: list[list[Any]]
) -> None:
    def kill(_out: Path) -> None:
        if len(crews) == 2:
            os.kill(crews[1][0].pid, signal.SIGKILL)
            crews[1][0].join()

    kept_loop(tmp_path, FinishedPlayer(verdict=kill)).run(3)
    assert pids(crews[0]) == pids(crews[1])
    assert not set(pids(crews[1])[:2]) & set(pids(crews[2])[:2])
    assert files(tmp_path) == files(plain)
    assert not any(process.is_alive() for processes in crews for process in processes)


def test_a_run_that_fails_leaves_no_worker_and_goes_on_from_its_last_round(
    tmp_path: Path, plain: Path, crews: list[list[Any]]
) -> None:
    def fails(_out: Path) -> None:
        if len(crews) == 2:
            raise LoopError("the play side stopped")

    with pytest.raises(LoopError, match="play side stopped"):
        kept_loop(tmp_path, FinishedPlayer(verdict=fails)).run(3)
    assert not any(process.is_alive() for processes in crews for process in processes)
    kept_loop(tmp_path).run(3)
    assert files(tmp_path) == files(plain)
