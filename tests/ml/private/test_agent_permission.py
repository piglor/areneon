"""The owner's recorded permission for agents, its command and who accepts it."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.watchdog import STOP as watchdog_stop
from areneon_ml.loop.watchdog import watch_dir
from areneon_ml.private import agent_permission, allow_agents, start_permit
from areneon_ml.private.agent_permission import (
    IGNORE,
    NAME,
    OWN_TEAMS,
    PLACE,
    RENTED_SESSION,
    permits,
)
from areneon_ml.private.own_paths import OwnPathError, assert_own_path
from areneon_ml.private.owner_session import (
    OwnerSession,
    OwnerSessionError,
    assert_guarded_child,
    assert_owner_session,
)
from areneon_ml.private.private_run import guarded_run, guarded_start

from tests.ml.private.test_owner_session import session
from tests.ml.private.test_private_root import root

REPO = Path(__file__).resolve().parents[3]
SHARED = json.loads((REPO / "fixtures/private-guard/agent-permission.json").read_text())
AGENT = {"CLAUDECODE": "1"}


def place(tmp_path: Path, case: dict[str, Any]) -> Path:
    """The case on disk; the directory to look in."""
    directory = tmp_path / "private-data"
    directory.mkdir()
    file = directory / NAME
    target = tmp_path / "elsewhere" if case.get("link") == "file" else file
    target.write_text(case["text"])
    target.chmod(int(case.get("mode", "600"), 8))
    if target != file:
        file.symlink_to(target)
    directory.chmod(int(case.get("directory_mode", "700"), 8))
    if case.get("link") == "directory":
        (tmp_path / "link").symlink_to(directory)
        return tmp_path / "link"
    return directory


def allowed(*words: str) -> OwnerSession:
    """An agent's session, without any terminal, whose owner has allowed these words."""
    agent = session(env=AGENT, flags=(False, False, False), fail_open=True)
    return OwnerSession(
        agent.env, agent.is_terminal, agent.open_terminal, lambda word: word in words
    )


@pytest.mark.parametrize("case", SHARED["cases"], ids=lambda case: case["name"])
def test_what_counts_as_the_permission(tmp_path: Path, case: dict[str, Any]) -> None:
    assert permits(case["word"], place(tmp_path, case)) is case["permits"]


def test_nothing_there_or_no_plain_file_is_no_permission(tmp_path: Path) -> None:
    assert not permits(OWN_TEAMS, tmp_path / "none")
    directory = tmp_path / "private-data"
    directory.mkdir(mode=0o700)
    assert not permits(OWN_TEAMS, directory)
    os.mkfifo(directory / NAME, 0o600)  # must not wait for a writer
    assert not permits(OWN_TEAMS, directory)


def test_another_users_file_or_directory_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = place(tmp_path, SHARED["cases"][0])
    monkeypatch.setattr(agent_permission, "_me", lambda: os.getuid() + 1)
    assert not permits(OWN_TEAMS, directory)


def test_the_file_counts_for_the_checkout_it_lies_in() -> None:
    assert PLACE == REPO / "private-data"


# ---- the guards ----


def test_an_agent_passes_only_where_the_command_accepts_a_word_that_was_allowed() -> None:
    assert_owner_session(allowed(OWN_TEAMS), accepts=OWN_TEAMS)
    for who, accepts in (
        (allowed(OWN_TEAMS), None),
        (allowed("another_word"), OWN_TEAMS),
        (allowed(), OWN_TEAMS),
    ):
        with pytest.raises(OwnerSessionError) as caught:
            assert_owner_session(who, accepts=accepts)
        assert caught.value.code == "agent_session"


def test_the_permission_is_for_agents_and_replaces_nobody_elses_terminal() -> None:
    who = session(flags=(False, True, True))
    piped = OwnerSession(who.env, who.is_terminal, who.open_terminal, lambda _: True)
    with pytest.raises(OwnerSessionError) as caught:
        assert_owner_session(piped, accepts=OWN_TEAMS)
    assert caught.value.code == "not_a_terminal"


def test_a_child_asks_the_same(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    directory = place(tmp_path, SHARED["cases"][0])
    monkeypatch.setattr(agent_permission, "PLACE", directory)
    # Under the tests the checkout's own file counts for nothing.
    assert not permits(OWN_TEAMS)
    monkeypatch.delenv(IGNORE)
    assert_guarded_child(AGENT, accepts=OWN_TEAMS)
    with pytest.raises(OwnerSessionError):
        assert_guarded_child(AGENT)
    (directory / NAME).unlink()
    with pytest.raises(OwnerSessionError):
        assert_guarded_child(AGENT, accepts=OWN_TEAMS)


def test_an_agents_run_still_needs_its_private_place(tmp_path: Path) -> None:
    raw = {"private_pool": {}, "seeds": {"run_key": "r"}}
    run_dir = root(tmp_path, name="run")
    assert guarded_run(raw, run_dir, lambda: 1, session=allowed(OWN_TEAMS)) == 1
    assert guarded_start(run_dir, lambda: 2, session=allowed(OWN_TEAMS)) == 2
    run_dir.chmod(0o755)
    with pytest.raises(Exception, match="mode 0700"):
        guarded_run(raw, run_dir, lambda: 1, session=allowed(OWN_TEAMS))


def test_a_safety_stop_and_a_start_permit_stay_the_owners(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = {"private_pool": {}, "seeds": {"run_key": "r"}}
    with pytest.raises(OwnerSessionError) as caught:
        start_permit.assert_owner_start(raw, root(tmp_path, name="run"), allowed(OWN_TEAMS), stop=1)
    assert caught.value.code == "agent_session"
    argv = ["--config", "c", "--teams", "t", "--machine", "m", "--out", "o"]
    assert start_permit.main(argv, session=allowed(OWN_TEAMS)) == 2
    assert "agent session" in capsys.readouterr().err


def test_an_agent_starts_nothing_while_the_watchdogs_stop_is_open(tmp_path: Path) -> None:
    raw = {"private_pool": {}, "seeds": {"run_key": "r"}}
    run_dir = root(tmp_path, name="run")
    link = run_dir.with_name("link")
    link.symlink_to(run_dir)
    assert (start_permit.STOP, watch_dir(run_dir).name) == (watchdog_stop, "run.watch")
    watch_dir(run_dir).mkdir()
    stop = watch_dir(run_dir) / start_permit.STOP
    stop.write_text("{}")
    for place in (run_dir, link):
        with pytest.raises(OwnerSessionError) as caught:
            guarded_run(raw, place, lambda: 1, session=allowed(OWN_TEAMS))
        assert caught.value.code == "agent_session"
        # Nor does the run go on under another name, from one of its rounds.
        with pytest.raises(OwnerSessionError) as caught:
            guarded_start(place, lambda: 2, session=allowed(OWN_TEAMS))
        assert caught.value.code == "agent_session"
    # The owner's own terminal is asked as before, and once they have accepted it the run is free.
    assert guarded_run(raw, run_dir, lambda: 1, session=session()) == 1
    assert guarded_start(run_dir, lambda: 2, session=session()) == 2
    stop.rename(stop.with_name("accepted-stop-1.json"))
    assert guarded_start(run_dir, lambda: 2, session=allowed(OWN_TEAMS)) == 2
    assert guarded_run(raw, run_dir, lambda: 1, session=allowed(OWN_TEAMS)) == 1


def test_the_command_that_shows_a_networks_own_answers_stays_refused(tmp_path: Path) -> None:
    """``own_paths`` guards read-only commands of public runs; it takes no permission."""
    with pytest.raises(OwnPathError):
        assert_own_path("--run-dir", tmp_path / "private-data" / "run", AGENT)


# ---- the owner's command ----


def yes(_: str) -> str:
    return " Yes "


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The ``private-data`` the owner's command writes to."""
    directory = tmp_path / "private-data"
    directory.mkdir(mode=0o700)
    monkeypatch.setattr(agent_permission, "PLACE", directory)
    monkeypatch.delenv(IGNORE)
    return directory


def test_one_yes_allows_both_and_deleting_the_file_takes_them_back(
    here: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert allow_agents.main([], session=session(), ask=yes) == 0
    said = capsys.readouterr().out
    for words in ("part of the chat", "Rented sessions", "costs money", "safety stop"):
        assert words in said
    assert f"rm {here / NAME}" in said
    assert (here / NAME).read_text() == SHARED["written"]
    assert stat.S_IMODE((here / NAME).stat().st_mode) == 0o600
    assert permits(OWN_TEAMS)
    assert permits(RENTED_SESSION)
    # A second time it asks nothing.
    assert allow_agents.main([], session=session(), ask=lambda _: pytest.fail("asked")) == 0
    assert "already" in capsys.readouterr().out
    (here / NAME).unlink()
    assert not permits(OWN_TEAMS)


def test_the_first_word_alone_becomes_both_after_the_yes(tmp_path: Path, here: Path) -> None:
    one = b'{"allows":["own_teams"],"format":"agent-permission/1"}\n'
    (here / NAME).write_bytes(one)
    (here / NAME).chmod(0o600)
    assert allow_agents.main([], session=session(), ask=lambda _: "no") == 1
    assert (here / NAME).read_bytes() == one
    assert allow_agents.main([], session=session(), ask=yes) == 0
    assert permits(RENTED_SESSION)


def no_answer(_: str) -> str:
    raise EOFError


@pytest.mark.parametrize("ask", [lambda _: "", lambda _: "y", no_answer])
def test_without_a_yes_nothing_is_written(here: Path, ask: Any) -> None:
    assert allow_agents.main([], session=session(), ask=ask) == 1
    assert list(here.iterdir()) == []


def test_a_file_that_does_not_count_is_not_replaced(
    here: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (here / NAME).write_text("something else")
    assert allow_agents.main([], session=session(), ask=yes) == 2
    assert "already exists" in capsys.readouterr().err
    assert (here / NAME).read_text() == "something else"


def test_an_agent_whose_owner_told_it_records_the_yes_without_a_question(
    here: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(_: str) -> str:
        pytest.fail("asked")

    assert allow_agents.main(["--owner-said-yes"], session=allowed(), ask=never) == 0
    assert (here / NAME).read_text() == SHARED["written"]
    assert permits(OWN_TEAMS)
    assert permits(RENTED_SESSION)
    assert "allowed, in this checkout" in capsys.readouterr().out


def test_without_the_option_no_agent_writes_it_not_even_with_a_permission(
    here: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for who in (allowed(OWN_TEAMS, RENTED_SESSION), session(flags=(True, False, True))):
        assert allow_agents.main([], session=who, ask=yes) == 2
    assert "refusing" in capsys.readouterr().err
    assert list(here.iterdir()) == []


def test_without_a_private_directory_nothing_is_written(
    here: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    here.rmdir()
    assert allow_agents.main([], session=session(), ask=yes) == 2
    assert "cannot be read" in capsys.readouterr().err


def test_both_guards_name_the_same_word_file_and_format() -> None:
    twin = (REPO / "packages/showdown-bridge/src/agent-permission.ts").read_text()
    assert f'"{NAME}"' in twin
    assert f'"{OWN_TEAMS}"' in twin
    assert re.search(r"agent-permission\\/1", twin)
