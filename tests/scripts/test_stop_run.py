"""scripts/stop_run.py: a run stopped on purpose stays stopped, and what it finished is stored."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts import continue_run as cr
from scripts import stop_run

KEY = "a-run"
RUN, PUSH, LAST = (f"areneon-{what}-{KEY}.service" for what in ("run", "push", "last-push"))


class Systemd:
    def __init__(self, home: Path, *, state: str = "inactive", fails: str = "") -> None:
        self.home, self.state, self.fails = home, state, fails
        self.ran: list[list[str]] = []
        folder = home / cr.UNITS
        folder.mkdir(parents=True)
        (folder / RUN).write_text("")

    def run(self, argv: Sequence[str]) -> str:
        self.ran.append(list(argv[2:]))
        if self.fails in argv:
            raise cr.Failed
        return f"{self.state}\n\ninactive\n" if "show" in argv else ""

    def stop(self) -> int:
        return stop_run.main(["--run-key", KEY], home=self.home, run=self.run)


def test_the_run_ends_for_good_before_the_rest_is_stored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = Systemd(tmp_path)
    assert systemd.stop() == 0
    assert systemd.ran[:2] == [["disable", RUN, PUSH], ["stop", RUN, PUSH]]
    assert systemd.ran[-1] == ["start", LAST]
    assert "every finished generation is in the bucket" in capsys.readouterr().err


@pytest.mark.parametrize("change", [{"fails": "disable"}, {"fails": "stop"}, {"state": "active"}])
def test_a_run_that_may_still_play_is_said_loudly(
    tmp_path: Path, change: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = Systemd(tmp_path, **change)
    assert systemd.stop() == 1
    assert "THE RUN MAY STILL PLAY" in capsys.readouterr().err
    assert ["start", LAST] not in systemd.ran


def test_results_that_could_not_be_stored_are_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert Systemd(tmp_path, fails=LAST).stop() == 1
    said = capsys.readouterr().err
    assert "the run and its push have ended" in said
    assert "NOT EVERYTHING IS IN THE BUCKET" in said


def test_a_run_without_a_service_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert stop_run.main(["--run-key", "../x"], home=tmp_path) == 2
    assert stop_run.main(["--run-key", KEY], home=tmp_path) == 2
    assert "no service of this run" in capsys.readouterr().err
