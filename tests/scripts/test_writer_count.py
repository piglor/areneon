"""The number of writers: the declared steps, and the reading by the rule that was fixed before the run."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.native_profile import read_profile

from scripts import speed_test as st
from scripts import two_units as tu
from scripts import writer_count as wc

ROOT = Path(__file__).resolve().parents[2]
DECLARED = wc.declaration(ROOT)


def test_the_steps_play_the_same_games_and_differ_only_in_the_writers() -> None:
    assert sorted(DECLARED["order"]) == sorted(DECLARED["steps"])
    assert DECLARED["order"][0] == wc.FIRST
    first = st.read_json(ROOT / st.NATIVE_PROFILE)
    for name, step in DECLARED["steps"].items():
        [unit] = step["units"]
        assert (unit["games"], unit["run_key"]) == (768, "writer-count")
        profile = st.read_json(ROOT / unit["profile"])
        assert read_profile(ROOT / unit["profile"]).writers == wc.writers(name)
        assert unit["profile"] == f"config/native-play/{profile['name']}.json"
        same = {"name": first["name"], "basis": first["basis"], "writers": first["writers"]}
        assert profile | same == first
    small = wc.smoke(DECLARED)["steps"][wc.FIRST]["units"][0]
    assert small["games"] == 96 and small["profile"] == st.NATIVE_PROFILE


def _run(waits: tuple[float, ...], wall: float, cpu: float = 380.0, **more: Any) -> dict[str, Any]:
    unit = {
        "name": "a unit",
        "games": 2,
        "wall_ms": round(wall * 1000),
        "cpu_ms": round(cpu * 1000),
        "writing_after_the_games": list(waits),
        "check": {"passed": True, "environment": "e"},
        "episodes": {g: {"a": f"{g}a", "b": f"{g}b"} for g in ("g3", "g4")},
    }
    return {"units": [unit | more], "bad_phase_lines": 0}


@pytest.fixture
def read(tmp_path: Path) -> Callable[..., dict[str, Any]]:
    def result(small: bool = False, **steps: dict[str, Any]) -> dict[str, Any]:
        session = wc.Session(ROOT, DECLARED, st.Store(tmp_path / "results"), small=small)
        for name, done in steps.items():
            session.store.save(name.replace("_", "-"), done)
        return wc.block(session)

    return result


BEFORE = _run((15.0, 17.0), 203.0)


def test_the_fewest_writers_that_take_the_wait_away_are_taken(read: Callable[..., Any]) -> None:
    result = read(
        writers_2=BEFORE,
        writers_4=_run((2.0, 2.0), 189.0, 390.0),
        writers_6=_run((0.0, 0.0), 188.0, 450.0),
        writers_3=_run((7.0, 8.0), 194.0),
    )
    found = result["writers"]
    assert found["taken"] == 4 and found["reading"] == "Play with this many writers."
    assert list(found["settings"]) == ["writers-2", "writers-3", "writers-4", "writers-6"]
    assert found["settings"]["writers-4"]["added_cpu_permille"] == 26
    assert found["not_measured"] == [] and result["finished"]
    text = wc.headline(result)
    assert "4 writers: 2 and 2 s of waiting" in text and "processor time +2.6%" in text
    assert "Taken by the rule: 4 writers." in text and "SMOKE" not in text


def test_a_dear_setting_is_named_as_such(read: Callable[..., Any]) -> None:
    result = read(writers_2=BEFORE, writers_4=_run((0.0, 0.0), 188.0, 420.0))
    assert result["writers"]["taken"] == 4
    assert "clearly more processor time" in result["writers"]["reading"]
    assert result["writers"]["not_measured"] == [6, 3] and not result["finished"]
    assert "Without a result: 6, 3." in wc.headline(result)


@pytest.mark.parametrize(
    "other",
    [
        _run((11.0, 2.0), 189.0),  # not in both generations
        _run((2.0, 2.0), 204.0),  # the generation is not shorter
    ],
)
def test_without_a_clear_gain_two_writers_stay(read: Callable[..., Any], other: Any) -> None:
    found = read(writers_2=BEFORE, writers_4=other)["writers"]
    assert found["taken"] is None and found["reading"].startswith("Keep 2 writers")


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        ({"episodes": {"g3": {"a": "x", "b": "y"}, "g4": {}}}, "the same games"),
        ({"check": {"passed": False, "environment": "e"}}, "own check did not pass"),
        ({"check": {"passed": True, "environment": "f"}}, "the same environment"),
        ({"writing_after_the_games": []}, "lines of the phase log were lost"),
        ({"writing_after_the_games": [2.0]}, "lines of the phase log were lost"),
    ],
)
def test_nothing_is_decided_from_runs_that_cannot_be_compared(
    read: Callable[..., Any], changed: dict[str, Any], why: str
) -> None:
    found = read(writers_2=BEFORE, writers_4=_run((2.0, 2.0), 189.0, **changed))["writers"]
    assert found["taken"] is None and found["reading"].startswith("Not decided: ")
    assert why in found["reading"]


def test_a_lost_line_decides_nothing_and_games_that_are_missing_in_both_do_not_either(
    read: Callable[..., Any],
) -> None:
    lost = read(writers_2=BEFORE, writers_4=_run((2.0, 2.0), 189.0) | {"bad_phase_lines": 1})
    assert "lines of the phase log were lost" in lost["writers"]["reading"]
    gap: dict[str, Any] = {"episodes": {"g3": {"a": "x"}, "g4": {"a": "x"}}}
    both = read(writers_2=_run((15.0, 17.0), 203.0, **gap), writers_4=_run((2.0, 2.0), 9.0, **gap))
    assert "the same games" in both["writers"]["reading"]


def test_without_a_comparison_nothing_is_said(read: Callable[..., Any]) -> None:
    result = read(small=True, writers_4=BEFORE)
    assert result["writers"] is None and result["steps"].keys() == {"writers-4"}
    assert "not measured" in wc.headline(result) and "SMOKE" in wc.headline(result)
    json.dumps(result)


def test_every_step_is_played_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    played: list[Any] = []
    monkeypatch.setattr(tu.Session, "units", lambda _self, step: step)

    def play(step: Any, *_: Any) -> dict[str, Any]:
        played.append(step)
        return _run((1.0, 1.0), 200.0)

    session = wc.Session(ROOT, DECLARED, st.Store(tmp_path), play=play)
    session.run_all()
    session.run_all()
    assert played == DECLARED["order"] and session.finished
