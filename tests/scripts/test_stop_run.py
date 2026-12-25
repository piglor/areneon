"""scripts/stop_run.py: a run stopped on purpose stays stopped, and what it finished is stored."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from scripts import continue_run as cr
from scripts import run_status, stop_run

KEY = "a-run"
RUN, PUSH, RESULTS, LAST = (
    f"areneon-{what}-{KEY}.service" for what in ("run", "push", "evaluations", "last-push")
)


class Systemd:
    def __init__(
        self, home: Path, *, state: str = "inactive", fails: str = "", code: int = 1
    ) -> None:
        self.home, self.state, self.fails, self.code = home, state, fails, code
        self.ran: list[list[str]] = []
        folder = home / cr.UNITS
        folder.mkdir(parents=True)
        (folder / RUN).write_text("")

    def run(self, argv: Sequence[str]) -> str:
        self.ran.append(list(argv[2:]))
        if self.fails in argv:
            raise cr.Failed
        if "--property=ExecMainStatus" in argv:
            return f"{self.code}\n"
        return f"{self.state}\n\ninactive\n" if "show" in argv else ""

    def stop(self) -> int:
        return stop_run.main(["--run-key", KEY], root=self.home, home=self.home, run=self.run)


def test_the_run_ends_for_good_before_the_rest_is_stored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = Systemd(tmp_path)
    assert systemd.stop() == 0
    assert systemd.ran[:2] == [
        ["disable", RUN, PUSH, RESULTS],
        ["stop", RUN, PUSH, RESULTS],
    ]
    assert systemd.ran[-1] == ["start", LAST]
    said = capsys.readouterr().err.splitlines()
    assert "every finished generation is in the bucket" in said[-2]
    assert "STILL COSTS MONEY" in said[-1]


@pytest.mark.parametrize("change", [{"fails": "disable"}, {"fails": "stop"}, {"state": "active"}])
def test_a_run_that_may_still_play_is_said_loudly(
    tmp_path: Path, change: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = Systemd(tmp_path, **change)
    assert systemd.stop() == 1
    said = capsys.readouterr().err
    assert "THE RUN MAY STILL PLAY" in said
    assert "STILL COSTS MONEY" in said.splitlines()[-1]
    assert ["start", LAST] not in systemd.ran


def test_a_run_started_by_hand_beside_the_services_is_not_called_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = Systemd(tmp_path)
    watch = tmp_path / run_status.RUNS / f"{KEY}.watch"
    watch.mkdir(parents=True)
    (watch / "watch.json").write_text('{"pid": 7}')
    monkeypatch.setattr(run_status, "watching", lambda pid: pid == 7)
    assert systemd.stop() == 1
    said = capsys.readouterr().err
    assert "THE RUN STILL PLAYS" in said
    assert "kill 7" in said
    assert "have ended" not in said
    assert ["start", LAST] not in systemd.ran


def test_results_that_could_not_be_stored_are_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert Systemd(tmp_path, fails=LAST).stop() == 1
    said = capsys.readouterr().err
    assert "the run and its push have ended" in said
    assert "NOT EVERYTHING IS IN THE BUCKET" in said
    assert "STILL COSTS MONEY" in said.splitlines()[-1]


def test_a_machine_that_was_replaced_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = Systemd(tmp_path, code=3)
    run = systemd.run

    def refused(argv: Sequence[str]) -> str:
        said = run(argv)
        if "start" in argv:
            raise cr.Failed
        return said

    monkeypatch.setattr(systemd, "run", refused)
    assert systemd.stop() == 0
    said = capsys.readouterr().err
    assert "another machine went on with this run" in said
    assert "keep the machine" not in said
    assert "every finished generation" not in said
    assert "STILL COSTS MONEY" in said.splitlines()[-1]


def test_a_run_without_a_service_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert stop_run.main(["--run-key", "../x"], home=tmp_path) == 2
    assert stop_run.main(["--run-key", KEY], home=tmp_path) == 2
    assert "no service of this run" in capsys.readouterr().err
