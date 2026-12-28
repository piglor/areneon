"""scripts/end_private_session.py: all goes, once it is home, and on the run's machine only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import sha256_hex

from scripts import end_private_session as eps
from tests.ml.private import test_start_permit as permit

run_dir = permit.run_dir
CANARY = "Secretnickname"


@pytest.fixture
def session(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine that has played two rounds and was stopped in the third."""
    for name in ("CLAUDECODE", "AI_AGENT"):
        monkeypatch.delenv(name, raising=False)
    permit.give(run_dir)
    for name in (
        "run/run-config.json",
        "run/generations/g000001/episodes.jsonl",
        "run/generations/g000002/episodes.jsonl",
        "run/generations/.g000003.partial/episodes.jsonl",
        "run/.lock",
        "run.watch/watch.json",
        "run.plateau/look.json",
        "tmp/x",
    ):
        path = run_dir.parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": f"{CANARY} {name}"}))
    return run_dir


def home(run_dir: Path, *lost: str, form: str = eps.FORMAT) -> Path:
    """The list the computer at home makes, without the files whose path holds one of ``lost``."""
    root = run_dir.parent
    files = {
        str(path.relative_to(root)): [path.stat().st_size, sha256_hex(path.read_bytes())]
        for path in eps.files_of(root)
        if path.relative_to(root).parts[0].startswith("run")
        and not any(word in str(path) for word in lost)
    }
    made = root.parent / "home.json"
    made.write_text(json.dumps({"format": form, "files": files}))
    return made


def end(run_dir: Path, list_: Path, *more: str, alive: bool = False) -> int:
    words = ["--run-dir", str(run_dir), "--home", str(list_), *more]
    return eps.main(words, alive=lambda _: alive)


def said(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    printed = capsys.readouterr()
    assert CANARY not in printed.out + printed.err
    return dict(json.loads(printed.out))


def test_all_goes_once_all_is_home(session: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert end(session, home(session, ".lock", ".partial")) == 0
    # The teams, the permit, the played files and the round that was being played.
    numbers = said(capsys)
    assert numbers == {"deleted": 10, "left": 0, "missing_files": 0, "missing_rounds": []}
    assert not session.parent.exists()


@pytest.mark.parametrize("lost", ["g000002", "run.watch", "run-config.json"])
def test_nothing_goes_while_a_file_is_not_home(
    session: Path, lost: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(eps.files_of(session.parent))
    assert end(session, home(session, lost)) == 1
    numbers = said(capsys)
    assert numbers["missing_files"] == 1
    assert numbers["missing_rounds"] == ([2] if lost == "g000002" else [])
    assert sorted(eps.files_of(session.parent)) == before


def test_a_file_that_came_home_damaged_is_not_home(session: Path) -> None:
    listed = home(session)
    file = session / "generations/g000001/episodes.jsonl"
    text = file.read_text()
    file.write_text(text.replace(CANARY, CANARY[::-1]))  # as long as before
    assert end(session, listed) == 1
    file.write_text(text)
    (session.parent / "link").symlink_to(file)
    assert end(session, listed) == 1
    assert file.exists()


@pytest.mark.parametrize("listed", ["whole", "none", "damaged"])
def test_when_time_is_up_the_teams_go_and_the_lost_rounds_are_named(
    session: Path, listed: str, capsys: pytest.CaptureFixture[str]
) -> None:
    file = home(session, "g000002")
    if listed == "none":
        file.unlink()
    if listed == "damaged":
        file.write_text("[")
    assert end(session, file, "--time-is-up", alive=True) == 4
    numbers = said(capsys)
    assert numbers["missing_rounds"] == ([2] if listed == "whole" else [1, 2])
    assert (numbers["deleted"], numbers["left"]) == (10, 0)
    assert not session.parent.exists()


def test_when_time_is_up_and_all_is_home_nothing_is_missing(session: Path) -> None:
    assert end(session, home(session), "--time-is-up") == 0


@pytest.mark.parametrize("more", [(), ("--time-is-up",)])
def test_what_cannot_be_deleted_is_counted_and_a_second_try_goes_on(
    session: Path,
    more: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    listed, real = home(session), shutil.rmtree
    stuck = session.with_name("run.watch")

    def rmtree(path: Path, **words: Any) -> None:
        if path != stuck:
            real(path, **words)

    with monkeypatch.context() as patch:
        patch.setattr("scripts.end_private_session.shutil.rmtree", rmtree)
        assert end(session, listed, *more) == 3
        assert said(capsys)["left"] == 2  # it, and the permit for the second try
    assert end(session, listed, *more) == 0


def test_a_run_that_plays_is_not_ended(session: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert end(session, home(session), alive=True) == 2
    assert "still plays" in capsys.readouterr().err


def test_only_a_machine_with_its_permit_is_emptied(
    session: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = home(session)

    def refused(words: str) -> None:
        for more in ((), ("--time-is-up",)):
            assert end(session, listed, *more) == 2
            assert words in capsys.readouterr().err
        assert permit.teams_file(session).exists()

    permit.give(session, machine=permit.OTHER)
    refused("another machine")
    permit.permit_file(session).unlink()
    refused("no start permit")
    permit.give(session, ends_unix=1)  # one that has ended still names the machine
    salt = session.parent / "pool-salt"
    salt.write_text("x")
    refused("held-out teams")
    salt.unlink()
    monkeypatch.setenv("CLAUDECODE", "1")
    refused("agent session")
    monkeypatch.delenv("CLAUDECODE")
    assert end(session, listed) == 0


def test_a_list_of_another_form_is_none(session: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert end(session, home(session, form="home-files/0")) == 2
    assert eps.FORMAT in capsys.readouterr().err
