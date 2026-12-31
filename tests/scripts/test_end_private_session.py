"""scripts/end_private_session.py: all goes, once it is home, and on the run's machine only."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import sha256_hex
from areneon_ml.loop import layout, left_behind, tether, watchdog

from scripts import end_private_session as eps
from tests.ml.private import test_start_permit as permit

run_dir = permit.run_dir
CANARY = "Secretnickname"


@pytest.fixture
def session(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine that has played two rounds and was stopped in the third."""
    for name in ("CLAUDECODE", "AI_AGENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(eps, "SETTLE_SECONDS", 0.1)
    monkeypatch.setattr(eps, "LOOK_SECONDS", 0.05)
    permit.give(run_dir)
    for name in (
        "run/run-config.json",
        "run/generations/g000001/episodes.jsonl",
        "run/generations/g000002/episodes.jsonl",
        "run/generations/.g000003.partial/episodes.jsonl",
        "run/.lock",
        "run.watch/watch.json",
        "run.plateau/look.json",
        "run.plateau.looks.jsonl",
        "tmp/x",
    ):
        path = run_dir.parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": f"{CANARY} {name}"}))
    return run_dir


def home(run_dir: Path, *lost: str, form: str = eps.FORMAT) -> Path:
    """The list the computer at home makes, without the files whose path holds one of ``lost``."""
    listed = eps.at_home(run_dir)["files"]
    files = {name: of for name, of in listed.items() if not any(word in name for word in lost)}
    made = run_dir.parent.parent / "home.json"
    made.write_text(json.dumps({"format": form, "files": files}))
    return made


def end(run_dir: Path, list_: Path, *more: str) -> int:
    return eps.main(["--run-dir", str(run_dir), "--home", str(list_), *more])


def said(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    printed = capsys.readouterr()
    assert CANARY not in printed.out + printed.err
    return dict(json.loads(printed.out))


def test_all_goes_once_all_is_home(session: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert end(session, home(session)) == 0
    # The teams, the permit, the played files and the round that was being played.
    numbers = said(capsys)
    assert numbers == {"deleted": 11, "left": 0, "missing_files": 0, "missing_rounds": []}
    assert not session.parent.exists()


@pytest.mark.parametrize("lost", ["g000002", "run.watch", "looks.jsonl", "run-config.json"])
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
    assert end(session, file, "--time-is-up") == 4
    numbers = said(capsys)
    assert numbers["missing_rounds"] == ([2] if listed == "whole" else [1, 2])
    assert (numbers["deleted"], numbers["left"]) == (11, 0)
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


def test_the_list_from_home_names_the_run_and_no_team_file(
    session: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = session.with_name("runner")
    other.mkdir()
    (other / "x").write_text("x")
    (session / "link").symlink_to(other / "x")
    assert eps.main(["--run-dir", str(session), "--list"]) == 0
    files = said(capsys)["files"]
    assert sorted(files) == [
        "run.plateau.looks.jsonl",
        "run.plateau/look.json",
        "run.watch/watch.json",
        "run/generations/g000001/episodes.jsonl",
        "run/generations/g000002/episodes.jsonl",
        "run/run-config.json",
    ]
    data = (session / "run-config.json").read_bytes()
    assert files["run/run-config.json"] == [len(data), sha256_hex(data)]


# ---- a run with records of refused games, over three machines ----

LIST, CHOICE = "candidate_list", "refused_choice"


def play(run_dir: Path, generation: int, *records: tuple[int, int, str]) -> None:
    """Commit a made-up round with a record for each (attempt, game, cause)."""
    work = layout.begin_generation(run_dir, generation)
    layout.write_file(work / "episodes.jsonl", CANARY.encode())
    for attempt, game, cause in records:
        text = json.dumps({"attempt": attempt, "game": game, "cause": cause, "note": CANARY})
        layout.write_file(work / f"refused-games/game-{game}-{attempt}.json", text.encode())
    layout.commit_generation(run_dir, generation, {})


def records_of(run_dir: Path) -> dict[str, bytes]:
    found = run_dir.glob("generations/g*/refused-games/*.json")
    return {path.relative_to(run_dir).as_posix(): path.read_bytes() for path in found}


def counted(run_dir: Path, generation: int) -> tuple[dict[str, int] | None, list[str]]:
    """What a new watchdog says of the run's refused games, and what it notes."""
    limits: Any = None  # not read for this
    judge = watchdog.Judge(run_dir, limits, done=generation)
    return judge.refused_state(), judge.notes


def carry(from_: Path, to: Path) -> None:
    """Copy the run as the guide says: the run directory and those beside it, no hidden names."""
    # A new machine has no such directory yet, and the disk may name a plain file first.
    to.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    for beside in from_.parent.glob("run*"):
        target, hidden = to.parent / beside.name, shutil.ignore_patterns(".*")
        if beside.is_dir():
            shutil.copytree(beside, target, ignore=hidden, dirs_exist_ok=True)
        else:
            shutil.copy2(beside, target)


def emptied(run_dir: Path, at_home: Path) -> int:
    """End the session on the machine with the list that the computer at home makes."""
    listed = at_home.parent.parent / "home.json"
    listed.write_text(json.dumps(eps.at_home(at_home)))
    return end(run_dir, listed)


def test_the_records_of_refused_games_and_their_count_move_with_a_private_run(
    session: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(session / "generations")
    at_home = tmp_path / "home/private-data/run"
    at_home.parent.mkdir(parents=True, mode=0o700)
    teams = permit.teams_file(session)

    # The first machine. Game 1 was refused in two attempts: it has two records and counts once.
    play(session, 0)
    play(session, 1, (1, 1, LIST), (2, 1, LIST), (2, 3, CHOICE))
    first = records_of(session)
    one = {"refused_choice": 1, "wrong_list": 1, "wrong_list_since_accepted": 1}
    assert counted(session, 1) == (one, [])
    carry(session, at_home)
    lost = at_home / "generations/g000001/refused-games/game-1-2.json"
    kept = lost.read_bytes()
    lost.unlink()
    assert emptied(session, at_home) == 1  # one record is not home: nothing goes
    assert said(capsys)["missing_rounds"] == [1]
    assert records_of(session) == first
    lost.write_bytes(kept)
    assert emptied(session, at_home) == 0
    assert not session.parent.exists()
    assert records_of(at_home) == first

    # The second one goes on, with a record of its own.
    session.parent.mkdir(mode=0o700)
    teams.parent.mkdir(mode=0o700)
    teams.write_text("stand-in")
    permit.give(session)
    carry(at_home, session)
    assert counted(session, 1) == (one, [])
    found = layout.latest_complete(session)
    assert found is not None
    assert found.generation == 1
    play(session, 2, (1, 0, LIST))
    both = records_of(session)
    assert len(both) == 4
    assert first.items() <= both.items()
    carry(session, at_home)
    assert emptied(session, at_home) == 0

    # The third one has them all.
    carry(at_home, session)
    assert records_of(session) == both
    two = {"refused_choice": 1, "wrong_list": 2, "wrong_list_since_accepted": 2}
    assert counted(session, 2) == (two, [])

    # An older round that came without a record is said, and its other records still count.
    (session / "generations/g000001/refused-games/game-3-2.json").unlink()
    note = "generation 1: its refused games: its manifest or some records are missing"
    assert counted(session, 2) == (two | {"refused_choice": 0}, [note])


# ---- with real processes that write ----

#: Writes a new file again and again, and makes its directory anew when that is gone, even while it
#: is being deleted.
WRITER = """
import sys, time
from pathlib import Path

folder = Path(sys.argv[1])
for number in range(100_000):
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "late.jsonl").open("w") as file:
            file.write(str(number))
            file.flush()
            time.sleep(0.02)
    except OSError:  # the directory was deleted between two of these steps
        time.sleep(0.001)
"""
#: As the watchdog: SIGTERM ends what it started, and then itself.
WATCHDOG = """
import fcntl, signal, subprocess, sys, time

lock = open(sys.argv[4], "a")
fcntl.flock(lock, fcntl.LOCK_EX)
child = subprocess.Popen([sys.executable, "-c", sys.argv[2], sys.argv[3]], start_new_session=True)


def stop(*_):
    time.sleep(0.3)
    child.kill()
    child.wait()
    sys.exit(143)


signal.signal(signal.SIGTERM, stop)
time.sleep(300)
"""


@contextlib.contextmanager
def process(folder: Path, *words: str, mark: str = "") -> Iterator[subprocess.Popen[bytes]]:
    """A process that writes into ``folder``, by itself or through what it starts."""
    child = subprocess.Popen(
        [sys.executable, "-c", *words], env={tether.MARK: mark}, start_new_session=True
    )
    reaper = threading.Thread(target=child.wait)  # an ended one is gone at once, as on a machine
    reaper.start()
    try:
        until = time.monotonic() + 30
        while not (folder / "late.jsonl").exists():
            assert time.monotonic() < until
            time.sleep(0.02)
        yield child
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        reaper.join()


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(watchdog, "GRACE_SECONDS", 0.5)
    monkeypatch.setattr(watchdog, "POLL_SECONDS", 0.1)
    monkeypatch.setattr(watchdog, "LOCK_POLL_SECONDS", 0.05)


def lock_of(run_dir: Path) -> Path:
    return run_dir.with_name("run.watch") / watchdog.LOCK


def watched(run_dir: Path, **state: Any) -> None:
    (run_dir.with_name("run.watch") / "watch.json").write_text(json.dumps(state))


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("more", [(), ("--time-is-up",)])
def test_a_watchdog_that_runs_is_ended_with_its_run_before_anything_goes(
    session: Path, more: tuple[str, ...]
) -> None:
    folder = session / ".playing"
    words = (WATCHDOG, "areneon_ml.loop.watchdog", WRITER, str(folder), str(lock_of(session)))
    with process(folder, *words) as child:
        watched(session, pid=child.pid)
        assert end(session, home(session), *more) == 0
        assert child.poll() is not None
        time.sleep(0.2)
        assert not session.parent.exists()


@pytest.mark.usefixtures("quick")
def test_a_watchdog_that_does_not_obey_is_killed(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eps, "MORE_SECONDS", 0.0)
    deaf = (
        "import fcntl, signal, sys\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"lock = open(sys.argv[3], 'a')\nfcntl.flock(lock, fcntl.LOCK_EX)\n{WRITER}"
    )
    folder = session / ".playing"
    words = (deaf, str(folder), "areneon_ml.loop.watchdog", str(lock_of(session)))
    with process(folder, *words) as child:
        watched(session, pid=child.pid)
        assert end(session, home(session)) == 0
        assert child.poll() == -signal.SIGKILL


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("more", [(), ("--time-is-up",)])
def test_the_watchdog_of_another_run_is_left_alone(
    session: Path, tmp_path: Path, more: tuple[str, ...]
) -> None:
    folder = tmp_path / "another"
    words = (WATCHDOG, "areneon_ml.loop.watchdog", WRITER, str(folder), str(tmp_path / "lock"))
    lock_of(session).touch()
    with process(folder, *words) as child:
        watched(session, pid=child.pid)  # its number was given away since
        assert end(session, home(session), *more) == 0
        assert child.poll() is None


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("more", [(), ("--time-is-up",)])
def test_a_run_that_lost_its_watchdog_and_still_writes_is_ended(
    session: Path, more: tuple[str, ...]
) -> None:
    folder = session / ".playing"
    with process(folder, WRITER, str(folder), mark="this-start") as child:
        watched(session, started=left_behind.Started.of(child.pid, "this-start").as_dict())
        assert end(session, home(session), *more) == 0
        assert child.poll() is not None
        time.sleep(0.2)
        assert not session.parent.exists()


def test_a_writer_that_is_not_the_runs_is_left_alone_and_never_called_done(
    session: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = session / ".playing"
    listed = home(session)
    with process(folder, WRITER, str(folder)) as child:
        assert end(session, listed) == 2
        assert "still has a file" in capsys.readouterr().err
        assert permit.teams_file(session).exists()
        assert end(session, listed, "--time-is-up") == 3
        assert child.poll() is None
        assert not permit.teams_file(session).exists()


def test_a_file_that_is_deleted_but_still_open_is_not_gone(session: Path) -> None:
    code = "import sys, time\nfile = open(sys.argv[1], 'w')\ntime.sleep(300)"
    file = session / ".playing/late.jsonl"
    file.parent.mkdir()
    listed = home(session)
    with process(file.parent, code, str(file)):
        assert end(session, listed, "--time-is-up") == 3
        assert not session.parent.exists()


@pytest.mark.parametrize(("more", "code"), [((), 2), (("--time-is-up",), 3)])
def test_a_run_that_is_held_by_an_unknown_process_is_not_called_ended(
    session: Path, more: tuple[str, ...], code: int
) -> None:
    listed = home(session)
    with (session / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert end(session, listed, *more) == code
        assert session.parent.exists() is not bool(more)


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
