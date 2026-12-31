"""An agent's start permit: only with the owner's word, and within the limits of their yes."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import __main__ as loop
from areneon_ml.private import agent_permission
from areneon_ml.private import session_limits as sl
from areneon_ml.private import start_permit as sp
from areneon_ml.private.agent_permission import OWN_TEAMS, RENTED_SESSION

from tests.ml.private.test_agent_permission import allowed
from tests.ml.private.test_owner_session import session
from tests.ml.private.test_start_permit import (
    HERE,
    MACHINE,
    NOW,
    OTHER,
    RAW,
    command,
    permit_file,
    run_dir,
    start,
)

__all__ = ["run_dir"]
AGENT = allowed(RENTED_SESSION)


def day(hours: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(NOW + hours * 3600))


def limits(**change: str) -> list[str]:
    """The options of the owner's yes, as an agent gives them."""
    given = {
        "gpu": "L4", "last-round": "300", "sessions": "2", "latest": day(40),
        "most-units": "60", "session-units": "30",
    } | {name.replace("_", "-"): value for name, value in change.items()}  # fmt: skip
    return [word for name, value in given.items() for word in (f"--{name}", value)]


def give(run_dir: Path, *more: str, machine: str = HERE, who: Any = AGENT, **change: str) -> int:
    """One more permit in place of the last one."""
    permit_file(run_dir).unlink(missing_ok=True)
    words = command(run_dir, *limits(**change), *more, machine=machine)
    return sp.main(words, session=who)


def record(run_dir: Path) -> Any:
    return json.loads((run_dir.parent / sl.FOLDER / "a-run.json").read_text())


@pytest.fixture(autouse=True)
def home(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The checkout's own ``private-data``, where the permission lies."""
    monkeypatch.setattr(agent_permission, "PLACE", run_dir.parent)
    return run_dir.parent


@pytest.fixture(autouse=True)
def card(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    names = ["NVIDIA L4"]
    monkeypatch.setattr(sl, "card_names", lambda: names)
    return names


def test_an_allowed_agent_writes_a_permit_that_starts_the_run(run_dir: Path) -> None:
    assert give(run_dir) == 0
    assert start(run_dir) == "ok"
    assert record(run_dir) == {
        "format": "agent-sessions/1",
        "run_key": "a-run",
        "yes": [
            {
                "given_unix": NOW,
                "limits": {
                    "gpu": "L4",
                    "last_round": 300,
                    "sessions": 2,
                    "latest_unix": NOW // 60 * 60 + 40 * 3600,
                    "most_units_milli": 60_000,
                },
                "sessions": [
                    {
                        "machine": HERE,
                        "made_unix": NOW,
                        "ends_unix": NOW + 14 * 3600,
                        "units_milli": 30_000,
                        "last_ended_well": False,
                    }
                ],
            }
        ],
    }


@pytest.mark.parametrize("who", [allowed(), allowed(OWN_TEAMS), MACHINE])
def test_the_word_for_the_own_teams_is_not_enough(run_dir: Path, who: Any) -> None:
    assert give(run_dir, who=who) == 2
    assert not permit_file(run_dir).exists()
    assert not (run_dir.parent / sl.FOLDER).exists()


@pytest.mark.parametrize(
    "left_out", ["gpu", "last-round", "sessions", "latest", "most-units", "session-units"]
)
def test_an_agent_without_all_limits_is_refused(
    run_dir: Path, capsys: pytest.CaptureFixture[str], left_out: str
) -> None:
    words = limits()
    at = words.index(f"--{left_out}")
    assert sp.main(command(run_dir, *words[:at], *words[at + 2 :]), session=AGENT) == 2
    assert f"--{left_out}" in capsys.readouterr().err
    for none in ([], ["--new-yes"], ["--last-ended-well"]):
        assert sp.main(command(run_dir, *none), session=AGENT) == 2
        assert "limits of the owner's yes" in capsys.readouterr().err
    assert not permit_file(run_dir).exists()


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"last_round": "0"}, "--last-round"),
        ({"sessions": "0"}, "--sessions"),
        ({"sessions": "11"}, "--sessions"),
        ({"latest": "tomorrow"}, "--latest"),
        ({"latest": day(-1)}, "--latest"),
        ({"latest": day(24 * 8)}, "--latest"),
        ({"latest": day(10)}, "fewer --hours"),
        ({"most_units": "0"}, "--most-units"),
        ({"most_units": "many"}, "--most-units"),
        ({"most_units": "Infinity"}, "--most-units"),
        ({"most_units": "NaN"}, "--most-units"),
        ({"session_units": "0.0001"}, "--session-units"),
        ({"session_units": "60.001"}, "could cost more"),
    ],
)
def test_limits_that_are_none_write_nothing(
    run_dir: Path, capsys: pytest.CaptureFixture[str], change: dict[str, str], words: str
) -> None:
    assert give(run_dir, **change) == 2
    assert words in capsys.readouterr().err
    assert not permit_file(run_dir).exists()
    assert not (run_dir.parent / sl.FOLDER / "a-run.json").exists()


def test_sessions_and_units_are_counted(run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert give(run_dir) == 0
    assert give(run_dir, "--last-ended-well", machine=OTHER, session_units="30.5") == 2
    assert "could cost more" in capsys.readouterr().err
    assert give(run_dir, "--last-ended-well", machine=OTHER) == 0
    assert give(run_dir, "--last-ended-well", session_units="0.001") == 2
    assert "all sessions" in capsys.readouterr().err
    assert [one["machine"] for one in record(run_dir)["yes"][0]["sessions"]] == [HERE, OTHER]


def elsewhere(run_dir: Path, tmp_path: Path, *more: str) -> tuple[Path, list[str]]:
    """The same command with its permit in another ``private-data``."""
    stage = tmp_path / "stage" / "private-data"
    stage.mkdir(parents=True, mode=0o700)
    words = command(run_dir, *limits(sessions="1"), *more, machine=OTHER)
    words[words.index("--out") + 1] = str(stage / "start-permit.json")
    return stage, words


def test_the_count_does_not_start_again_for_a_permit_written_elsewhere(
    run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert give(run_dir, sessions="1") == 0
    stage, words = elsewhere(run_dir, tmp_path, "--last-ended-well")
    assert sp.main(words, session=AGENT) == 2
    assert "all sessions" in capsys.readouterr().err
    assert list(stage.iterdir()) == []


def test_a_stop_in_this_checkout_counts_for_a_permit_written_elsewhere(
    run_dir: Path, tmp_path: Path
) -> None:
    watch = run_dir.parent / "runs" / "a-run.watch"
    watch.mkdir(parents=True)
    (watch / sp.STOP).write_text("{}")
    stage, words = elsewhere(run_dir, tmp_path)
    assert sp.main(words, session=AGENT) == 2
    assert list(stage.iterdir()) == []


def test_the_next_session_needs_the_last_one_to_have_ended_well(
    run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert give(run_dir) == 0
    assert give(run_dir, machine=OTHER) == 2
    assert "--last-ended-well" in capsys.readouterr().err
    assert len(record(run_dir)["yes"][0]["sessions"]) == 1


@pytest.mark.parametrize(
    "change",
    [{"gpu": "G4"}, {"last_round": "301"}, {"sessions": "3"}, {"most_units": "61"}],
)
def test_the_limits_change_only_with_another_yes(
    run_dir: Path, capsys: pytest.CaptureFixture[str], change: dict[str, str]
) -> None:
    assert give(run_dir) == 0
    assert give(run_dir, "--last-ended-well", **change) == 2
    assert "--new-yes" in capsys.readouterr().err
    assert give(run_dir, "--new-yes", **change) == 0
    assert [len(yes["sessions"]) for yes in record(run_dir)["yes"]] == [1, 1]


def test_a_new_yes_to_recorded_limits_does_not_set_the_counts_back(
    run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert give(run_dir) == 0
    assert give(run_dir, "--new-yes") == 2
    assert "recorded already" in capsys.readouterr().err
    # Nor by way of other limits in between.
    assert give(run_dir, "--new-yes", latest=day(41)) == 0
    assert give(run_dir, "--new-yes") == 2
    assert [len(yes["sessions"]) for yes in record(run_dir)["yes"]] == [1, 1]


def test_after_a_safety_stop_an_agent_gets_no_permit(run_dir: Path) -> None:
    assert give(run_dir, "--accept-stop", "1") == 2
    for run in (run_dir, run_dir.parent / "runs" / "a-run"):
        watch = run.with_name(f"{run.name}.watch")
        watch.mkdir(parents=True)
        (watch / sp.STOP).write_text("{}")
        assert give(run_dir) == 2
        assert give(run_dir, "--new-yes") == 2
        assert not (run_dir.parent / sl.FOLDER).exists()
        (watch / sp.STOP).rename(watch / "accepted-stop-1.json")
    assert give(run_dir) == 0


def test_an_existing_permit_costs_no_session(run_dir: Path) -> None:
    permit_file(run_dir).write_text("another")
    assert sp.main(command(run_dir, *limits()), session=AGENT) == 2
    assert not (run_dir.parent / sl.FOLDER).exists()


@pytest.mark.parametrize(
    "text", ["", "[]", "{}", '{"format":"agent-sessions/1","run_key":"b-run","yes":[]}']
)
def test_a_record_that_cannot_be_read_stops_every_start(
    run_dir: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    assert give(run_dir) == 0
    path = run_dir.parent / sl.FOLDER / "a-run.json"
    held = path.read_text()
    path.write_text(text)
    assert give(run_dir, "--new-yes") == 2
    assert "cannot be read" in capsys.readouterr().err
    path.write_text(held)
    path.chmod(0o644)
    assert give(run_dir, "--new-yes") == 2


def test_a_run_key_is_a_plain_name(run_dir: Path) -> None:
    want = sl.Asked(sl.Limits("L4", 1, 1, NOW + 9, 1), 1, new_yes=False, last_ended_well=False)
    with pytest.raises(sl.LimitsError, match="plain name"):
        sl.count(run_dir.parent, {"run_key": "../x"}, want, now=NOW)


def test_the_owner_may_give_the_limits_too_and_needs_none(run_dir: Path) -> None:
    assert sp.main(command(run_dir), session=session()) == 0
    assert "limits" not in json.loads(permit_file(run_dir).read_text())
    assert give(run_dir, who=session()) == 0
    assert "limits" in json.loads(permit_file(run_dir).read_text())


# ---- on the machine ----


def test_the_permit_counts_on_such_a_card_only(run_dir: Path, card: list[str]) -> None:
    assert give(run_dir, gpu="G4") == 0
    assert start(run_dir) == "other_card"
    assert give(run_dir, "--new-yes") == 0
    assert start(run_dir) == "ok"
    card.clear()
    assert start(run_dir) == "other_card"


def test_the_permit_ends_at_the_last_round(run_dir: Path) -> None:
    assert give(run_dir) == 0
    sp.assert_permitted(RAW, run_dir, {}, last_round=300)
    with pytest.raises(sp.PermitError, match="earlier round"):
        sp.assert_permitted(RAW, run_dir, {}, last_round=301)


def test_the_loop_itself_ends_at_the_last_round_too(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert give(run_dir) == 0
    monkeypatch.setattr("areneon_ml.private.owner_session.OwnerSession", lambda: MACHINE)
    monkeypatch.setattr(loop, "_train", lambda *_: {"played": True})
    config = tmp_path / "config.json"
    config.write_text(json.dumps(RAW))
    asked = argparse.Namespace(config=config, run_dir=run_dir, generations=300)
    assert loop._run(asked) == {"played": True}
    asked.generations = 301
    with pytest.raises(sp.PermitError, match="earlier round"):
        loop._run(asked)


@pytest.mark.parametrize(
    "limits",
    [None, {}, {"gpu": "A1", "last_round": 1}, {"gpu": [], "last_round": 1},
     {"gpu": "L4", "last_round": "1"}],
)  # fmt: skip
def test_limits_of_another_form_make_no_permit(run_dir: Path, limits: object) -> None:
    assert give(run_dir) == 0
    path = permit_file(run_dir)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"limits": limits}))
    assert start(run_dir) == "unreadable"


def test_the_driver_names_the_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    done = subprocess.CompletedProcess([], 0, "NVIDIA L4\nNVIDIA L40S\n", "")
    monkeypatch.setattr("subprocess.run", lambda *_, **__: done)
    assert sl.card_names() == ["NVIDIA L4", "NVIDIA L40S"]
    assert not sl.right_card("L4")

    def none(*_: object, **__: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.run", none)
    assert sl.card_names() == []
