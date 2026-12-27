"""Start-up phase marks: one JSON line per phase in the file ``ARENEON_PHASE_LOG`` names (whole
milliseconds, durations only), nothing when it names none, never an error for a lost line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from areneon_ml import phase_log
from areneon_ml.loop.driver import Timing


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_phase_writes_one_line_even_when_it_raises(tmp_path: Path) -> None:
    path = tmp_path / "phases.jsonl"
    env = {phase_log.ENV: str(path)}
    with phase_log.phase("service", "init", env):
        sum(range(1000))
    with pytest.raises(RuntimeError), phase_log.phase("service", "gate", env):
        raise RuntimeError("boom")
    phase_log.record("service", "odd", -3, 7, env)
    got = lines(path)
    assert [(g["process"], g["phase"]) for g in got] == [
        ("service", "init"),
        ("service", "gate"),
        ("service", "odd"),
    ]
    assert got[2] == {"cpu_ms": 0, "phase": "odd", "process": "service", "wall_ms": 7}
    assert all(sorted(g) == ["cpu_ms", "phase", "process", "wall_ms"] for g in got)
    assert all(isinstance(g["cpu_ms"], int) and isinstance(g["wall_ms"], int) for g in got)


def test_marks_are_off_without_a_file_and_a_lost_line_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(phase_log.ENV, raising=False)
    with phase_log.phase("service", "init"):
        pass
    phase_log.record("service", "x", 1, 1, {phase_log.ENV: ""})
    phase_log.started("service", env={})
    assert list(tmp_path.iterdir()) == []
    phase_log.record("service", "x", 1, 1, {phase_log.ENV: str(tmp_path / "no" / "such" / "f")})
    monkeypatch.setenv(phase_log.ENV, str(tmp_path / "env.jsonl"))
    with phase_log.phase("standing", "build"):
        pass
    assert lines(tmp_path / "env.jsonl")[0]["phase"] == "build"


def test_the_start_is_the_process_cpu_so_far_and_the_wall_time_since_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "phases.jsonl"
    phase_log.started("standing", env={phase_log.ENV: str(path)})
    (got,) = lines(path)
    assert got["phase"] == "start"
    assert isinstance(got["cpu_ms"], int)
    assert got["cpu_ms"] > 0
    assert isinstance(got["wall_ms"], int)
    assert got["wall_ms"] > 0
    # field 22 of the stat line: started 250 ticks (2.5 s) after boot, now 4 s after boot
    stat = "42 (a b) c) S " + " ".join(["1"] * 18) + " 250 " + " ".join(["0"] * 30)
    assert phase_log.since_start_ms(stat, 4_000_000_000, 100) == 1500
    assert phase_log.since_start_ms(stat, 1_000_000_000, 100) == 0

    def unreadable(*_args: object, **_kwargs: object) -> object:
        raise OSError("no /proc")

    monkeypatch.setattr("builtins.open", unreadable)
    phase_log.started("standing", "again", env={phase_log.ENV: str(path)})
    assert lines(path)[1]["wall_ms"] == 0


def test_a_whole_says_how_much_of_it_no_phase_covers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "phases.jsonl"
    env = {phase_log.ENV: str(path)}
    now = [0]
    monkeypatch.setattr(phase_log, "_clocks", lambda: (now[0] * 500_000, now[0] * 1_000_000))
    with phase_log.phase("loop", "before", env):  # what ran before it is not in it
        now[0] += 5
    with phase_log.whole("loop", "generation", env):
        now[0] += 10
        with phase_log.phase("loop", "play", env):
            now[0] += 20
            with phase_log.phase("loop", "play_session", env):  # inside another: counted once
                now[0] += 40
        now[0] += 6
        with phase_log.phase("loop", "seal", env):
            now[0] += 2
    with pytest.raises(RuntimeError), phase_log.whole("loop", "generation", env):
        raise RuntimeError("boom")
    with phase_log.whole("loop", "generation", {}):  # off: nothing is written
        pass
    assert [(g["phase"], g["wall_ms"], g["cpu_ms"]) for g in lines(path)] == [
        ("before", 5, 2),
        ("play_session", 40, 20),
        ("play", 60, 30),
        ("seal", 2, 1),
        ("generation_unnamed", 16, 8),
        ("generation", 78, 39),
        ("generation_unnamed", 0, 0),
        ("generation", 0, 0),
    ]


def test_the_training_loops_phases_are_marked_and_timed_by_its_own_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "phases.jsonl"
    monkeypatch.setenv(phase_log.ENV, str(path))
    ticks = iter([1.0, 3.5, 4.0, 4.25])
    timing = Timing(lambda: next(ticks))
    for _ in range(2):
        with timing.phase("load"):
            pass
    assert timing.phase_ms == {"load": 2750}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["process"], row["phase"]) for row in rows] == [("loop", "load")] * 2
