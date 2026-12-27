"""Whether a process belongs to an earlier start: the boot, the tether's start time, the mark."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from areneon_ml.loop import left_behind
from areneon_ml.loop.left_behind import Started, match_mark, named
from areneon_ml.loop.tether import MARK, marked

SLEEP = "import time; print(flush=True); time.sleep(60)"


def until(found: Callable[[], bool], seconds: float = 10.0) -> bool:
    """Whether ``found`` holds before the deadline. ``Popen`` returns before the kernel has set up
    the new process's environment, so a look at ``/proc`` right after it can miss the mark."""
    deadline = time.monotonic() + seconds
    while not found():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


@pytest.fixture
def child(tmp_path: Path) -> Iterator[subprocess.Popen[bytes]]:
    """A process of a start marked ``here``, leading its group, with a path on its command line."""
    found = subprocess.Popen(
        [sys.executable, "-c", SLEEP, str(tmp_path)],
        env={"PATH": os.environ["PATH"], MARK: "here"},
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    assert found.stdout is not None
    found.stdout.readline()
    yield found
    found.kill()
    found.wait()


def test_a_start_finds_its_own_processes_while_they_live(child: subprocess.Popen[bytes]) -> None:
    start = Started.of(child.pid, "here")
    assert Started.read({"started": start.as_dict()}) == start
    assert start.tethered
    assert start.groups() == {child.pid}
    child.kill()
    child.wait()
    assert not start.tethered
    assert start.groups() == set()
    assert Started.of(child.pid, "here").ticks == -1


def test_nothing_is_a_starts_in_another_boot_or_without_its_mark(
    child: subprocess.Popen[bytes],
) -> None:
    start = Started.of(child.pid, "here")
    for other in (replace(start, boot="another"), replace(start, ticks=start.ticks + 1)):
        assert not other.tethered
        assert other.groups() == set()
    assert replace(start, mark="her").groups() == set()


def test_a_match_beside_the_run_has_a_mark_of_its_own_that_the_start_knows(
    child: subprocess.Popen[bytes],
) -> None:
    start = Started.of(child.pid, "here")
    match = subprocess.Popen(
        ["sleep", "60"], env={MARK: match_mark("here")}, start_new_session=True
    )
    try:
        assert until(lambda: start.groups() == {child.pid, match.pid}), start.groups()
        assert marked("here") == [child.pid]  # what the run's tether would end
        assert until(lambda: marked(match_mark("here")) == [match.pid])
        assert marked("") == []
    finally:
        match.kill()
        match.wait()


def test_a_process_whose_tether_is_gone_is_still_known_by_its_mark(
    child: subprocess.Popen[bytes],
) -> None:
    gone = subprocess.Popen(["true"])
    start = Started.of(gone.pid, "here")
    gone.wait()
    assert start.groups() == {child.pid}


def test_a_group_number_and_a_path_are_seen_but_prove_nothing(
    child: subprocess.Popen[bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = Path(f"/proc/{child.pid}/comm").read_text().strip()
    assert named(child.pid, tmp_path) == [f"{child.pid} ({program})"]
    assert not named(child.pid, tmp_path / "other")
    assert not named(os.getpid() + 10_000_000, tmp_path)
    with monkeypatch.context() as asking:  # the one that asks is not another process
        asking.setattr(os, "getpid", lambda: child.pid)
        assert not named(child.pid, tmp_path)
    folder = tmp_path / "proc" / "7"  # a process that ends while it is looked at
    folder.mkdir(parents=True)
    (folder / "stat").write_text("7 (x) S 1 7 " + "0 " * 20)
    monkeypatch.setattr(left_behind, "PROC", tmp_path / "proc")
    assert not named(7, tmp_path)


def test_a_process_in_the_middle_of_exec_is_missed_by_one_look_and_seen_by_the_next(
    tmp_path: Path,
) -> None:
    # between its starter's `Popen` returning and the kernel setting up its environment, a live
    # process shows an empty `environ`: the state is made here by a process folder not yet filled
    folder = tmp_path / "7"
    folder.mkdir()
    (folder / "environ").write_bytes(b"")
    assert marked("here", tmp_path) == []
    (folder / "environ").write_bytes(f"A=1\0{MARK}=here\0".encode())
    assert marked("here", tmp_path) == [7]
    looks = iter([False, False, True])
    assert until(lambda: next(looks), seconds=5)
    assert not until(lambda: False, seconds=0.05)
