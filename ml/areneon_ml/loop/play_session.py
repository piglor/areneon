"""One Node play session for a whole run: the driver's side of ``play-generation.ts --session``.

``PlaySession`` owns the Node process. The driver starts it with the flags that do not change
from one generation to the next, sends each generation as one JSON line on its stdin, and reads
the generation's output lines up to ``generation_end``. A generation played this way writes the
same files, byte for byte, as a fresh one-shot process for the same checkpoints and plan.

Failure is closed. A generation that ends with a code other than 0, a process that dies or
closes its output, a malformed line, or a generation past its time limit kills the process and
everything below it and raises ``PlayError``: the session is dead, the generation is void (its
``.g*.partial`` directory is discarded when the driver next starts) and the driver stops with
that error. The driver never restarts a session inside one run: the operator starts the driver
again, which resumes from the last committed generation with a new session. A session holds no
state a resume could depend on; a restarted session starts every in-process cache and every
inference service from nothing, so the first checkpoint reload of the new session takes the
full row-invariance gate.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import IO, Any

from areneon_ml.loop.play import PlayError, kill_group

#: The version of the request and output lines the script speaks.
SESSION_FORMAT = "generation-session/1"

#: How long ``close`` waits for the process to leave after ``end`` before killing it.
CLOSE_WAIT_S = 30.0

#: How long a session may take to print its first line (the run's set-up).
START_WAIT_S = 600.0

_STDERR_TAIL = 2000


@dataclass(frozen=True)
class SessionGeneration:
    """One generation a session plays: the request line's fields."""

    generation: int
    preview: str
    battle: str
    policy_id: str
    out: str
    #: A native generation: its three standing-file fields, together or not at all.
    native_state: str | None = None
    native_summary: str | None = None
    routed_policy_id: str | None = None

    def line(self) -> str:
        found: dict[str, Any] = {
            "kind": "generation",
            "generation": self.generation,
            "preview": self.preview,
            "battle": self.battle,
            "policy_id": self.policy_id,
            "out": self.out,
        }
        if self.native_state is not None:
            found["native_state"] = self.native_state
            found["native_summary"] = self.native_summary
            found["routed_policy_id"] = self.routed_policy_id
        return json.dumps(found, sort_keys=True, separators=(",", ":"))


class PlaySession:
    """A started ``--session`` process; ``play`` one generation at a time, ``close`` at the end."""

    def __init__(
        self,
        command: Sequence[str],
        timeout_s: float | None = None,
        start_wait_s: float = START_WAIT_S,
    ) -> None:
        self._command = list(command)
        self._timeout_s = timeout_s
        self._start_wait_s = start_wait_s
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: IO[bytes] = tempfile.TemporaryFile()  # noqa: SIM115 (lives with the session)
        self._child: subprocess.Popen[str] | None = None
        self._previous_term: Any = None
        self._term_installed = False
        self.generations_played = 0

    # -- life ----------------------------------------------------------------

    def start(self) -> None:
        if self._child is not None:
            raise PlayError("the play session is already started")
        try:
            # Same process group as the driver, so killing the driver's group still ends it.
            self._child = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
            )
        except OSError as exc:
            self._reap()
            raise PlayError(f"cannot start {self._command[0]}: {exc}") from exc
        threading.Thread(target=self._read, args=(self._child.stdout,), daemon=True).start()
        self._catch_term()
        try:
            first = self._next_line(self._start_wait_s, "start", self._start_wait_s)
            if _json(first) != {"kind": "session", "format": SESSION_FORMAT}:
                raise self._fail("the play session did not print its session line")
        except BaseException:
            self.abort()
            raise

    @property
    def alive(self) -> bool:
        return self._child is not None and self._child.poll() is None

    def close(self) -> None:
        """End the session after the generation in play: ``end``, then wait for the process.

        A process that does not leave within ``CLOSE_WAIT_S`` is killed with everything below it.
        Closing a session that was never started or is already closed does nothing.
        """
        child = self._child
        if child is not None and child.poll() is None:
            try:
                assert child.stdin is not None
                child.stdin.write('{"kind":"end"}\n')
                child.stdin.flush()
                child.stdin.close()
            except OSError:
                pass  # it is gone or going: the wait below settles it
            try:
                child.wait(timeout=CLOSE_WAIT_S)
            except subprocess.TimeoutExpired:
                kill_group(child)
                child.wait()
        self._reap()

    def abort(self) -> None:
        """Kill the process and everything below it at once (an error, an interrupt)."""
        child = self._child
        if child is not None and child.poll() is None:
            kill_group(child)
            child.wait()
        self._reap()

    # -- one generation -------------------------------------------------------

    def play(self, request: SessionGeneration) -> str:
        """Play ``request``; the lines the generation printed (without ``generation_end``).

        Raises ``PlayError`` and leaves the session dead for any failure, and re-raises an
        interrupt after killing the process group.
        """
        child = self._child
        if child is None or child.poll() is not None:
            raise PlayError("the play session is not running")
        try:
            assert child.stdin is not None
            child.stdin.write(request.line() + "\n")
            child.stdin.flush()
        except OSError as exc:
            self.abort()
            raise self._fail(f"cannot send generation {request.generation}: {exc}") from exc
        collected: list[str] = []
        deadline = None if self._timeout_s is None else time.monotonic() + self._timeout_s
        try:
            while True:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                line = self._next_line(
                    remaining, f"generation {request.generation}", self._timeout_s or 0.0
                )
                value = _json(line)
                if value is None or value.get("kind") != "generation_end":
                    collected.append(line)
                    continue
                break
        except BaseException:
            self.abort()
            raise
        if value.get("generation") != request.generation:
            self.abort()
            raise self._fail(f"the play session ended generation {value.get('generation')}")
        code = value.get("code")
        if code != 0:
            self.abort()
            raise self._fail(f"generation {request.generation} failed (exit {code})")
        self.generations_played += 1
        return "\n".join(collected)

    # -- internals -------------------------------------------------------------

    def _read(self, stream: IO[str] | None) -> None:
        assert stream is not None
        for line in stream:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def _next_line(self, wait_s: float | None, what: str, limit_s: float) -> str:
        try:
            line = self._lines.get(timeout=wait_s)
        except queue.Empty:
            self.abort()
            raise self._fail(
                f"the play session exceeded the time limit of {limit_s:g} s during {what} "
                "and was killed" + (" (--generation-timeout-minutes)" if what != "start" else "")
            ) from None
        if line is None:
            self.abort()
            code = None if self._child is None else self._child.returncode
            raise self._fail(f"the play session ended during {what} (exit {code})")
        return line

    def _fail(self, message: str) -> PlayError:
        # pread: the child shares this file's offset, so reading must not move it.
        fd = self._stderr.fileno()
        size = os.fstat(fd).st_size
        tail = os.pread(fd, _STDERR_TAIL, max(0, size - _STDERR_TAIL)).decode(
            "utf-8", errors="replace"
        )
        return PlayError(f"{message}: {tail}")

    def _reap(self) -> None:
        self._restore_term()
        with contextlib.suppress(OSError):
            if self._child is not None and self._child.stdin is not None:
                self._child.stdin.close()

    def _catch_term(self) -> None:
        """Turn SIGTERM into ``SystemExit`` while the session lives, so a stopped driver closes it.

        Only when the driver has no handler of its own and runs on the main thread.
        """
        if threading.current_thread() is not threading.main_thread():
            return
        previous = signal.getsignal(signal.SIGTERM)
        if previous != signal.SIG_DFL:
            return

        def stop(_signal: int, _frame: object) -> None:
            raise SystemExit(128 + signal.SIGTERM)

        signal.signal(signal.SIGTERM, stop)
        self._previous_term, self._term_installed = previous, True

    def _restore_term(self) -> None:
        if self._term_installed:
            signal.signal(signal.SIGTERM, self._previous_term)
            self._term_installed = False


def _json(line: str) -> dict[str, Any] | None:
    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
