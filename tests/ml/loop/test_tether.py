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
    parents = iter([7, 7, 1])
    monkeypatch.setattr(os, "getppid", lambda: next(parents))
    killed: list[int] = []
    children: list[subprocess.Popen[bytes]] = []
    start = subprocess.Popen

    def popen(command: list[str]) -> subprocess.Popen[bytes]:
        children.append(start(command))
        return children[-1]

    def killpg(group: int, sig: int) -> None:
        killed.append(sig)
        children[0].kill()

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
