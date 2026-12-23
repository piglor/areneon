"""The operator's switch between native and Showdown play, through the driver: what the play script
is given for the next generation, and what the event log keeps. The play script is a stand-in."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_event import line_hash
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import main
from areneon_ml.loop.backend_events import EVENT_LOG, append_aborted, read_run_log
from areneon_ml.loop.switch_backend import SwitchError, switch_backend

from tests.ml.loop.test_native_run import NativePlayer, loop, next_event


def played(run: Path, generations: int) -> NativePlayer:
    player = NativePlayer()
    loop(run, player).run(generations)
    return player


def native_run(run: Path, generations: int = 1) -> Path:
    """A run whose config declares a native backend, with committed generations."""
    played(run, generations)
    config = layout.read_json(run / layout.CONFIG)
    config["generation"]["backends"] = [
        {
            "kind": "battle-native",
            "backend_format": 1,
            "backend_commit": "b" * 40,
            "admission_hash": "a" * 64,
            "tier": "full",
            "routing_format": 2,
        }
    ]
    layout.write_json(run / layout.CONFIG, config)
    return run


def play_on(run: Path, generations: int) -> NativePlayer:
    """The next generations, on the config the stand-in loop is bound to."""
    config = layout.read_json(run / layout.CONFIG)
    del config["generation"]["backends"]
    layout.write_json(run / layout.CONFIG, config)
    return played(run, generations)


def logged_mode(run: Path, cause: str, *, kind: str = "mode", at: int = 1) -> None:
    fields: dict[str, Any] = (
        {"backend_mode": "showdown"} if kind == "mode" else {"admission_hash": "c" * 64}
    )
    with layout.run_lock(run):
        event = next_event(read_run_log(run), at, kind=kind, cause=cause, **fields)
        append_aborted(run, [event])


def test_the_operator_moves_the_next_generation_to_showdown_and_it_stays(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r")
    before = (run / EVENT_LOG).read_text()
    out = switch_backend(run, "showdown", None, now=lambda: 2_000.9)
    log = read_run_log(run)
    assert out == {"backend_mode": "showdown", "from_generation": 2, "head": line_hash(log[-1])}
    assert (run / EVENT_LOG).read_text().startswith(before)
    assert {key: log[-1][key] for key in ("at", "generation", "attempt", "cause")} == {
        "at": 2_000,
        "generation": 1,
        "attempt": 1,
        "cause": "operator_off",
    }
    # Both later generations are handed it, across a resume, and no attempt of theirs is used up.
    player = play_on(run, 2)
    assert player.states[-1]["events"][-1]["backend_mode"] == "showdown"
    assert all(event["generation"] < 2 for event in player.states[-1]["events"])
    assert played(run, 3).states[-1]["events"][-1]["backend_mode"] == "showdown"


def test_the_owner_brings_a_run_back_and_the_log_names_the_journal(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r")
    switch_backend(run, "showdown", 25100)
    switch_backend(run, "native", 25152)
    log = read_run_log(run)
    assert [(e["cause"], e["backend_mode"], e["journal"]) for e in log[-2:]] == [
        ("owner_decision", "showdown", 25100),
        ("owner_decision", "native", 25152),
    ]
    assert play_on(run, 2).states[-1]["events"][-1]["backend_mode"] == "native"


def test_a_run_without_a_generation_can_be_switched(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r", 0)
    assert switch_backend(run, "showdown", None)["from_generation"] == 1
    assert read_run_log(run)[0]["generation"] == 0


def test_the_clock_going_back_does_not_break_the_chain(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r")
    last = read_run_log(run)[-1]["at"]
    switch_backend(run, "showdown", None, now=lambda: 1.0)
    assert read_run_log(run)[-1]["at"] == last


def test_what_a_failed_generation_logged_stays_before_the_switch(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r")
    logged_mode(run, "canary_failure", at=2)
    switch_backend(run, "native", 25152)
    assert [e["generation"] for e in read_run_log(run)][-2:] == [2, 2]


@pytest.mark.parametrize(
    ("before", "to", "journal", "rule"),
    [
        ([], "native", 25152, "already plays in mode native"),
        (["operator_off"], "showdown", None, "already plays in mode showdown"),
        (["operator_off"], "native", None, "give --journal"),
        (["consecutive_differences"], "native", None, "give --journal"),
        (["check_overdue"], "native", 25152, "no pass is recorded"),
        (["check_overdue", "canary_failure"], "native", 25152, "no pass is recorded"),
        (["check_overdue", "operator_off"], "native", 25152, "no pass is recorded"),
        (["check_difference"], "native", 25152, "stays on Showdown"),
        (["check_difference", "operator_off"], "native", 25152, "stays on Showdown"),
    ],
)
def test_a_refused_switch_writes_no_event(
    tmp_path: Path, before: list[str], to: str, journal: int | None, rule: str
) -> None:
    run = native_run(tmp_path / "r")
    for cause in before:
        logged_mode(run, cause)
    log = (run / EVENT_LOG).read_text()
    with pytest.raises(SwitchError, match=rule):
        switch_backend(run, to, journal)
    assert (run / EVENT_LOG).read_text() == log


def test_a_directory_without_a_native_run_is_refused_and_left_alone(tmp_path: Path) -> None:
    with pytest.raises(SwitchError, match="holds no run"):
        switch_backend(tmp_path / "absent", "showdown", None)
    assert not (tmp_path / "absent").exists()
    played(tmp_path / "s", 1)
    with pytest.raises(SwitchError, match="declares no native backend"):
        switch_backend(tmp_path / "s", "showdown", None)


@pytest.mark.parametrize("go_on", ["the command", "the driver"])
def test_a_torn_first_line_is_cut_before_anything_reads_the_log(tmp_path: Path, go_on: str) -> None:
    run = native_run(tmp_path / "r", 0)  # no event yet, so nothing to append
    (run / EVENT_LOG).write_text('{"admission_hash":"aaaa')
    if go_on == "the command":
        assert switch_backend(run, "showdown", None)["from_generation"] == 1
        assert [event["cause"] for event in read_run_log(run)] == ["operator_off"]
    else:
        assert play_on(run, 1).states[0]["events"] == []


def test_the_missing_journal_is_asked_for_with_what_it_is_worth(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r")
    switch_backend(run, "showdown", None)
    with pytest.raises(SwitchError, match="does not prove who gave the command"):
        switch_backend(run, "native", None)


def test_a_way_back_after_an_overdue_check_closes_it(tmp_path: Path) -> None:
    run = native_run(tmp_path / "r")
    logged_mode(run, "check_overdue")
    with layout.run_lock(run):  # as the owner's switch after a recorded pass
        events = read_run_log(run)
        back = next_event(
            events,
            1,
            kind="mode",
            cause="owner_decision",
            backend_mode="native",
            journal=25152,
        )
        append_aborted(run, [back])
    switch_backend(run, "showdown", None)
    assert switch_backend(run, "native", 25153)["backend_mode"] == "native"


def test_the_command_prints_the_switch_and_waits_for_no_driver(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = native_run(tmp_path / "r")
    command = ["switch-backend", "--run-dir", str(run), "--to", "showdown"]
    with layout.run_lock(run):  # a driver is running
        assert main(command) != 0
    assert ".lock is held" in capsys.readouterr().err
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["backend_mode"] == "showdown"
    assert main([*command[:-1], "native"]) != 0
    assert "give --journal" in capsys.readouterr().err
