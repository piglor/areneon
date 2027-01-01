"""One Node play session for a whole run: the driver's side of ``play-generation.ts --session``.

``PlaySession`` owns the Node process. The driver starts it with the flags that do not change
from one generation to the next, sends each generation as one JSON line on its stdin, and reads
the generation's output lines up to ``generation_end``. A generation played this way writes the
same files, byte for byte, as a fresh one-shot process for the same checkpoints and plan.

Failure is closed. A generation that ends with a code other than 0, a process that dies or
closes its output, a malformed line, or a generation past its time limit kills the process tree
(the process and everything below it, including what it started and left behind) and raises
``PlayError``: the session is dead, the generation is void (its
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
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import IO, Any

from areneon_ml.loop.play import START_WAIT_S, PlayError, kill_group, start_time
from areneon_ml.loop.play import _descendants as descendants

#: The version of the request and output lines the script speaks.
SESSION_FORMAT = "generation-session/1"

#: How long ``close`` waits for the process to leave after ``end`` before killing it.
CLOSE_WAIT_S = 30.0

#: How often the tree below the process is noted while a generation plays (seconds): a tree
#: seen once is still killed after its parent died and left it behind.
SNAPSHOT_EVERY_S = 5.0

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
    """A started ``--session`` process; ``play`` one generation at a time, ``close`` at the end.

    A process with ``--next-round-early`` may be sent the next generation while one plays (``send``
    and ``receive``, which ``play`` is made of); it answers them in the order they were sent."""

    def __init__(
        self,
        command: Sequence[str],
        timeout_s: float | None = None,
        start_wait_s: float = START_WAIT_S,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._command = list(command)
        self._env = env  # None: the driver's own
        self._timeout_s = timeout_s
        self._start_wait_s = start_wait_s
        self._lines: queue.Queue[str | None] = queue.Queue()
        # Append mode: truncating it between generations keeps the child's writes at its end.
        self._stderr: IO[bytes] = tempfile.TemporaryFile(mode="a+b")  # noqa: SIM115 (closed with the session)
        self._tail = ""
        self._tree: dict[int, int] = {}
        self._noted_at = 0.0
        self._child: subprocess.Popen[str] | None = None
        self.generations_played = 0
        self._sent: list[int] = []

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
                env=self._env,
            )
        except OSError as exc:
            self._reap()
            raise PlayError(f"cannot start {self._command[0]}: {exc}") from exc
        threading.Thread(target=self._read, args=(self._child.stdout,), daemon=True).start()
        try:
            first = self._next_line(self._start_wait_s, "start", self._start_wait_s)
            if _json(first) != {"kind": "session", "format": SESSION_FORMAT}:
                raise self._fail("the play session did not print its session line")
            self._note_tree()
        except BaseException:
            self.abort()
            raise

    @property
    def alive(self) -> bool:
        return self._child is not None and self._child.poll() is None

    @property
    def busy(self) -> bool:
        """Whether a generation was sent whose answer has not been received."""
        return bool(self._sent)

    def close(self) -> None:
        """End the session after the generation in play: ``end``, then wait for the process.

        A process that does not leave within ``CLOSE_WAIT_S`` is killed with its whole tree, and
        so is one when this is interrupted (a second SIGTERM turned into ``SystemExit``) while it
        waits: nothing of the session is left running. Closing a session that was never started
        or is already closed does nothing.
        """
        child = self._child
        try:
            if child is not None and child.poll() is None:
                self._note_tree()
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
                    self._kill(child)
                else:
                    self._kill_left_behind(child)
        except BaseException:
            self.abort()
            raise
        self._reap()

    def abort(self) -> None:
        """Kill the process tree at once (an error, an interrupt). Safe to repeat."""
        child = self._child
        if child is not None:
            self._kill(child)
        self._reap()

    def _kill(self, child: subprocess.Popen[str]) -> None:
        self._note_tree()
        kill_group(child, self._tree)
        child.wait()

    def _kill_left_behind(self, child: subprocess.Popen[str]) -> None:
        """After a process that left by itself: anything it started that is still running."""
        kill_group(child, self._tree)

    def _note_tree(self) -> None:
        self._noted_at = time.monotonic()
        child = self._child
        if child is not None and child.poll() is None:
            for pid in descendants(child.pid):
                began = start_time(pid)
                if began is not None:
                    self._tree[pid] = began

    # -- one generation -------------------------------------------------------

    def play(self, request: SessionGeneration) -> str:
        """Play ``request``; the lines the generation printed (without ``generation_end``).

        Raises ``PlayError`` and leaves the session dead for any failure, and re-raises an
        interrupt after killing the process tree.
        """
        self.send(request)
        return self.receive(request)

    def send(self, request: SessionGeneration) -> None:
        """Ask for ``request``; ``receive`` is its answer."""
        child = self._child
        if child is None or child.poll() is not None:
            raise self._fail("the play session is not running")
        if not self._sent:
            self._stderr.truncate(0)  # the tail of an error is this generation's own
        self._note_tree()
        try:
            assert child.stdin is not None
            child.stdin.write(request.line() + "\n")
            child.stdin.flush()
        except OSError as exc:
            self.abort()
            raise self._fail(f"cannot send generation {request.generation}: {exc}") from exc
        self._sent.append(request.generation)

    def receive(self, request: SessionGeneration) -> str:
        """What ``play`` returns or raises, for the oldest generation sent and not received."""
        if self._sent[:1] != [request.generation]:
            raise PlayError(f"generation {request.generation} is not the next one to be received")
        self._sent.pop(0)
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
        if not _is_int(value.get("generation")) or value.get("generation") != request.generation:
            self.abort()
            raise self._fail(f"the play session ended generation {value.get('generation')}")
        code = value.get("code")
        if not _is_int(code) or code != 0:
            self.abort()
            raise self._fail(f"generation {request.generation} failed (exit {code})")
        self.generations_played += 1
        return "\n".join(collected)

    def reload(self, generation: int, preview: str, battle: str) -> None:
        """Let the run's inference service load and check the pair of the next generation now.

        Returns at once and raises nothing: the service's answer, or the end of the session, is
        the next generation's, which plays only once the check has passed.
        """
        child = self._child
        if child is None or child.poll() is not None:
            return
        request = {"kind": "reload", "generation": generation, "preview": preview, "battle": battle}
        assert child.stdin is not None
        with contextlib.suppress(OSError):
            child.stdin.write(json.dumps(request, sort_keys=True, separators=(",", ":")) + "\n")
            child.stdin.flush()

    # -- internals -------------------------------------------------------------

    def _read(self, stream: IO[str] | None) -> None:
        assert stream is not None
        for line in stream:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def _next_line(self, wait_s: float | None, what: str, limit_s: float) -> str:
        deadline = None if wait_s is None else time.monotonic() + wait_s
        while True:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            slice_s = SNAPSHOT_EVERY_S if left is None else min(left, SNAPSHOT_EVERY_S)
            try:
                line = self._lines.get(timeout=slice_s)
                if time.monotonic() - self._noted_at >= SNAPSHOT_EVERY_S:
                    self._note_tree()  # on a timer: a Node that never goes quiet is noted too
                break
            except queue.Empty:
                self._note_tree()
                if deadline is not None and time.monotonic() >= deadline:
                    self.abort()
                    raise self._fail(
                        f"the play session exceeded the time limit of {limit_s:g} s during "
                        f"{what} and was killed"
                        + (" (--generation-timeout-minutes)" if what != "start" else "")
                    ) from None
        if line is None:
            self.abort()
            code = None if self._child is None else self._child.returncode
            raise self._fail(f"the play session ended during {what} (exit {code})")
        return line

    def _fail(self, message: str) -> PlayError:
        return PlayError(f"{message}: {self._stderr_tail()}")

    def _stderr_tail(self) -> str:
        if self._stderr.closed:
            return self._tail
        # pread: the child shares this file's offset, so reading must not move it.
        fd = self._stderr.fileno()
        size = os.fstat(fd).st_size
        self._tail = os.pread(fd, _STDERR_TAIL, max(0, size - _STDERR_TAIL)).decode(
            "utf-8", errors="replace"
        )
        return self._tail

    def _reap(self) -> None:
        """Release what the session holds: the stdin pipe and the stderr file (its tail is kept)."""
        self._stderr_tail()
        self._stderr.close()
        with contextlib.suppress(OSError):
            if self._child is not None and self._child.stdin is not None:
                self._child.stdin.close()


def _is_int(value: object) -> bool:
    return type(value) is int


def _json(line: str) -> dict[str, Any] | None:
    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
