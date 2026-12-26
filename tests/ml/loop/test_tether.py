"""The tether: a command's exit code, a starter that is gone, and a command that will not end."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest
from areneon_ml.loop import tether


def tethered(parent: int, code: str) -> subprocess.CompletedProcess[bytes]:
    lead = [sys.executable, "-I", tether.__file__, str(parent), sys.executable, "-c", code]
    return subprocess.run(lead, start_new_session=True, check=False, timeout=60)


@pytest.mark.parametrize(
    ("code", "expected"),
    [("raise SystemExit(4)", 4), ("import os; os.kill(os.getpid(), 9)", 137)],
)
def test_it_has_the_commands_exit_code(code: str, expected: int) -> None:
    assert tethered(os.getpid(), code).returncode == expected


def test_it_starts_nothing_when_the_starter_is_already_gone() -> None:
    assert tethered(1, "raise SystemExit(4)").returncode == 128 + signal.SIGTERM
    assert tether.main(["1", "false"]) == 128 + signal.SIGTERM


def test_it_ends_a_command_that_ignores_sigterm_and_its_whole_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In this process, with a stand-in for the change of parent and for the last kill."""
    monkeypatch.setattr(tether, "LOOK_SECONDS", 0.5)
    parents = [7, 7, 1]
    monkeypatch.setattr(os, "getppid", lambda: parents.pop(0) if len(parents) > 1 else 1)
    killed: list[int] = []
    children: list[subprocess.Popen[bytes]] = []
    start = subprocess.Popen

    def popen(command: list[str]) -> subprocess.Popen[bytes]:
        children.append(start(command))
        return children[-1]

    def killpg(group: int, sig: int) -> None:
        killed.append(sig)
        kill(children[0].pid, signal.SIGKILL)

    strayed: list[tuple[int, int]] = []
    kill = os.kill
    monkeypatch.setenv(tether.MARK, "here")
    monkeypatch.setattr(
        tether, "marked", lambda mark: [os.getpid(), 4242] if mark == "here" else []
    )

    def note(pid: int, sig: int) -> None:
        if pid == 4242:
            strayed.append((pid, sig))
        else:
            kill(pid, sig)

    monkeypatch.setattr(os, "kill", note)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", killpg)
    before = signal.getsignal(signal.SIGTERM)
    try:
        stubborn = "import signal,time; signal.signal(15, signal.SIG_IGN); time.sleep(60)"
        began = time.monotonic()
        assert tether.run(7, [sys.executable, "-c", stubborn], grace=0.2) == 137
        assert time.monotonic() - began < 20
    finally:
        signal.signal(signal.SIGTERM, before)
    assert killed == [signal.SIGKILL]
    assert strayed == [(4242, signal.SIGKILL)]


@pytest.mark.parametrize("error", [PermissionError("kill"), None])
def test_its_group_is_ended_whatever_goes_wrong_before(
    monkeypatch: pytest.MonkeyPatch, error: OSError | None
) -> None:
    def refuse(*_: object) -> None:
        raise error or PermissionError("list")

    monkeypatch.setenv(tether.MARK, "here")
    monkeypatch.setattr(os, "getppid", lambda parents=[7, 1]: parents.pop(0) if parents else 1)
    monkeypatch.setattr(tether, "LOOK_SECONDS", 0.05)
    if error is None:  # /proc cannot be listed
        monkeypatch.setattr(tether, "marked", refuse)
    else:
        monkeypatch.setattr(tether, "marked", lambda mark: [4242])
    killed: list[int] = []
    kill = os.kill
    monkeypatch.setattr(os, "kill", lambda pid, sig: refuse() if pid == 4242 else kill(pid, sig))
    monkeypatch.setattr(os, "killpg", lambda group, sig: killed.append(sig))
    before = signal.getsignal(signal.SIGTERM)
    try:
        tether.run(7, ["sleep", "60"], grace=5)
    finally:
        signal.signal(signal.SIGTERM, before)
    assert killed == [signal.SIGKILL]
