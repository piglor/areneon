"""scripts/run_status.py: what a person reads over ssh about the runs of a machine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts import run_status as rs

NOW = 1_000_000.0
FAULT = {"code": 4, "generation": 8, "said": "a helper hangs", "try": 1, "unix": NOW - 600}


def run(root: Path, *, stop: str | None = None, **state: Any) -> None:
    folder = root / rs.RUNS / "a.watch"
    folder.mkdir(parents=True)
    known = {"heartbeat_unix": NOW - 10, "pid": 7, "used_seconds": 5400, "exit_code": None}
    (folder / "watch.json").write_text(json.dumps(known | state))
    if stop is not None:
        (folder / "stop.json").write_text(json.dumps({"cause": stop}))
    for g in (0, 7):
        (root / rs.RUNS / f"a/generations/g{g:06d}").mkdir(parents=True)


def text(root: Path, *, alive: bool) -> tuple[str, bool]:
    lines, plays = rs.report(root, 0.5, NOW, lambda pid: alive and pid == 7)
    return "\n".join(lines), plays


def test_a_run_that_plays(tmp_path: Path) -> None:
    run(
        tmp_path,
        tries={"count": 2},
        last_fault=FAULT,
        push_silent="it is not running",
        refused_games={"wrong_list": 2, "refused_choice": 1, "wrong_list_since_accepted": 0},
    )
    found, plays = text(tmp_path, alive=True)
    assert plays
    assert found.splitlines() == [
        "a: RUNNING",
        "  generation 7, 1.5 h used",
        "  try 2 of the next generation",
        "  last fault 10 min ago, in generation 8: exit code 4: a helper hangs",
        "  ALERT: games with a wrong list from the native engine: 2 in the whole run "
        "(Showdown played them), "
        "0 of them since the last accepted stop for this; "
        "with a refused choice from its own list: 1 in the whole run (left out). "
        "Their records are in refused-games/ of the generations",
        "  no push takes its results away: it is not running",
    ]


@pytest.mark.parametrize(
    ("state", "stop", "alive", "wanted"),
    [
        ({}, "no_progress", False, "a: STOPPED: no_progress, 0 min ago"),
        ({"exit_code": 0}, None, False, "a: FINISHED 0 min ago"),
        ({"heartbeat_unix": NOW - 9000}, None, False, "a: NOT RUNNING, and no watchdog is there"),
        ({"heartbeat_unix": NOW - 9000}, None, True, "a: NOT SURE: the watchdog is there"),
    ],
)
def test_a_run_that_does_not_play_says_why_and_that_it_costs(
    tmp_path: Path, state: dict[str, Any], stop: str | None, alive: bool, wanted: str
) -> None:
    run(tmp_path, stop=stop, **state)
    found, plays = text(tmp_path, alive=alive)
    assert not plays
    assert found.startswith(wanted)
    assert found.endswith("NOTHING PLAYS HERE. The machine costs money until you destroy it.")


def test_a_stop_comes_with_the_command_that_accepts_it(tmp_path: Path) -> None:
    run(tmp_path, stop="no_progress", go_on="the command")
    assert "  the command\n" in text(tmp_path, alive=False)[0]


def test_a_run_whose_hours_are_used_up_gets_no_command(tmp_path: Path) -> None:
    run(tmp_path, stop="max_hours", go_on="the command")
    found, _ = text(tmp_path, alive=False)
    assert "it cannot go on" in found
    assert "the command" not in found


def test_the_money_counts_from_the_setup_not_only_while_a_run_plays(tmp_path: Path) -> None:
    made = tmp_path / ".git/description"
    made.parent.mkdir()
    made.touch()
    os.utime(made, (NOW - 36_000, NOW - 36_000))
    found, _ = text(tmp_path, alive=False)
    assert "no run was started here" in found
    assert "10.0 h since the setup began, so at least 5.00 USD at 0.5 an hour" in found


@pytest.mark.parametrize(
    ("booted", "wanted"),
    [
        (NOW - 43_200, "12.0 h since the machine started, so at least 6.00 USD"),
        (NOW - 7200, "10.0 h since the setup began, so at least 5.00 USD"),  # a reboot
        (None, "10.0 h since the setup began, so at least 5.00 USD"),
    ],
)
def test_the_money_counts_from_the_start_of_the_machine_when_that_was_earlier(
    tmp_path: Path, booted: float | None, wanted: str
) -> None:
    made = tmp_path / ".git/description"
    made.parent.mkdir()
    made.touch()
    os.utime(made, (NOW - 36_000, NOW - 36_000))
    lines, _ = rs.report(tmp_path, 0.5, NOW, lambda pid: False, booted)
    assert wanted in "\n".join(lines)


def test_a_container_does_not_know_when_its_machine_was_rented(tmp_path: Path) -> None:
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc/stat").write_text("cpu 1 2\nbtime 1234\n")
    assert rs.boot_time(tmp_path) is None  # no systemd: a container
    (tmp_path / "run/systemd/system").mkdir(parents=True)
    assert rs.boot_time(tmp_path) == 1234.0
    (tmp_path / "run/systemd/container").write_text("lxc")
    assert rs.boot_time(tmp_path) is None


def test_a_state_that_cannot_be_read_is_not_a_running_run(tmp_path: Path) -> None:
    run(tmp_path)
    for broken in ("{", "[]"):
        (tmp_path / rs.RUNS / "a.watch/watch.json").write_text(broken)
        assert "a: NOT RUNNING" in text(tmp_path, alive=True)[0]


def test_a_process_counts_only_when_it_is_a_watchdog() -> None:
    def watched(*words: str) -> bool:
        # it says a line first: a process that is just starting has no command line for a moment
        argv = [sys.executable, "-c", "print(flush=True); input()", *words]
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            assert child.stdout is not None
            child.stdout.readline()
            found = rs.watching(child.pid)
            child.communicate(b"\n")
        return found

    assert watched("-m", "areneon_ml.loop.watchdog")
    assert not watched("look-for=areneon_ml.loop.watchdog")
    assert not rs.watching(None)


def test_the_command_reads_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    assert rs.main([], root=tmp_path) == 1
    assert "a: NOT RUNNING" in capsys.readouterr().out
    assert sorted(tmp_path.rglob("*")) == before


def test_a_price_is_a_number_or_a_machine_that_was_looked_at() -> None:
    known = json.loads(rs.PRICES.read_text())
    for name, machine in known["machines"].items():
        assert rs.price(name) == machine["usd_per_hour"]
        assert date.fromisoformat(machine["read"])
    assert rs.price("") == known["machines"][known["default"]]["usd_per_hour"]
    assert rs.price("0.69") == 0.69
    for wrong in ("0", "-1", "inf", "nan", "a-machine"):
        with pytest.raises(argparse.ArgumentTypeError, match="google-g2-standard-12"):
            rs.price(wrong)
