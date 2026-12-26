"""Start-up phase marks: where a process's CPU and wall time go before and while it serves.

The M-C window's launcher names a file in ``ARENEON_PHASE_LOG`` and every process of the run
appends one JSON line per phase to it: ``{"process", "phase", "cpu_ms", "wall_ms"}``, whole
milliseconds, durations only (no clock reading is written). The launcher assigns each line to the
generation in which it appeared and reports the cold generation's lines with the run, so a
window says where its cold start went without a profiled rerun.

Off when the variable is unset or empty: a phase then reads no clock and writes nothing, and
nothing a process computes depends on it either way. CPU is the whole process's
(``time.process_time_ns``: every thread, the CUDA driver's included). A line is written with one
``write`` to a file opened for appending, so lines of several processes never interleave; a file
that cannot be written loses the line, never the process.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

ENV = "ARENEON_PHASE_LOG"
NS_PER_MS = 1_000_000


def _path(env: Mapping[str, str] | None) -> str | None:
    value = (os.environ if env is None else env).get(ENV)
    return value or None


def _clocks() -> tuple[int, int]:
    return time.process_time_ns(), time.monotonic_ns()


@dataclass
class _Covered:
    """What the phases of this process have covered so far, CPU and wall in ns: a time in which
    one phase runs inside another counts once."""

    open: set[object] = field(default_factory=set)
    since: tuple[int, int] = (0, 0)
    total: tuple[int, int] = (0, 0)

    def until(self, now: tuple[int, int]) -> tuple[int, int]:
        if not self.open:
            return self.total
        return tuple(t + n - s for t, n, s in zip(self.total, now, self.since, strict=True))  # type: ignore[return-value]


_covered = _Covered()


def enabled(env: Mapping[str, str] | None = None) -> bool:
    return _path(env) is not None


def record(
    process: str, phase: str, cpu_ms: int, wall_ms: int, env: Mapping[str, str] | None = None
) -> None:
    """Append one phase line (nothing when the log is off)."""
    path = _path(env)
    if path is None:
        return
    line = json.dumps(
        {"cpu_ms": max(0, cpu_ms), "phase": phase, "process": process, "wall_ms": max(0, wall_ms)},
        sort_keys=True,
        separators=(",", ":"),
    )
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(descriptor, (line + "\n").encode("utf-8"))
        finally:
            os.close(descriptor)
    except OSError:
        return


@contextmanager
def phase(process: str, name: str, env: Mapping[str, str] | None = None) -> Iterator[None]:
    """Time the block as phase ``name`` of ``process`` (written even when the block raises)."""
    if _path(env) is None:
        yield
        return
    began, mine = _clocks(), object()
    if not _covered.open:
        _covered.since = began
    _covered.open.add(mine)
    try:
        yield
    finally:
        now = _clocks()
        _covered.total, _covered.since = _covered.until(now), now
        _covered.open.discard(mine)
        _record_ns(process, name, began, now, env)


def _record_ns(
    process: str,
    name: str,
    began: tuple[int, int],
    now: tuple[int, int],
    env: Mapping[str, str] | None,
) -> None:
    cpu_ms, wall_ms = ((n - b) // NS_PER_MS for b, n in zip(began, now, strict=True))
    record(process, name, cpu_ms, wall_ms, env)


@contextmanager
def whole(process: str, name: str, env: Mapping[str, str] | None = None) -> Iterator[None]:
    """A stretch of work that phases divide, not a phase itself. It writes two lines when it ends,
    also when it raises: ``<name>_unnamed``, the part in which no phase ran, and ``name``, all."""
    if _path(env) is None:
        yield
        return
    began = _clocks()
    before = _covered.until(began)
    try:
        yield
    finally:
        now = _clocks()
        named = _covered.until(now)
        rest = (began[0] + named[0] - before[0], began[1] + named[1] - before[1])
        _record_ns(process, f"{name}_unnamed", rest, now, env)
        _record_ns(process, name, began, now, env)


def since_start_ms(stat_text: str, boot_ns: int, ticks_per_second: int) -> int:
    """The wall time since the kernel started a process, from its ``/proc/<pid>/stat`` line (the
    start time is field 22, clock ticks after boot) and the boot clock now."""
    fields = stat_text[stat_text.rindex(")") + 2 :].split()
    started_ns = int(fields[19]) * 1_000_000_000 // ticks_per_second
    return max(0, (boot_ns - started_ns) // NS_PER_MS)


def started(process: str, name: str = "start", env: Mapping[str, str] | None = None) -> None:
    """Record the process's own start until now: its CPU so far (the interpreter and every
    import) and the wall time since the kernel started it."""
    if _path(env) is None:
        return
    try:
        with open("/proc/self/stat", encoding="ascii") as handle:
            text = handle.read()
        wall = since_start_ms(
            text, time.clock_gettime_ns(time.CLOCK_BOOTTIME), os.sysconf("SC_CLK_TCK")
        )
    except (OSError, ValueError, IndexError):
        wall = 0
    record(process, name, time.process_time_ns() // NS_PER_MS, wall, env)
