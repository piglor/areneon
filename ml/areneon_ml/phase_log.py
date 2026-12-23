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

ENV = "ARENEON_PHASE_LOG"
NS_PER_MS = 1_000_000


def _path(env: Mapping[str, str] | None) -> str | None:
    value = (os.environ if env is None else env).get(ENV)
    return value or None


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
    cpu, wall = time.process_time_ns(), time.monotonic_ns()
    try:
        yield
    finally:
        record(
            process,
            name,
            (time.process_time_ns() - cpu) // NS_PER_MS,
            (time.monotonic_ns() - wall) // NS_PER_MS,
            env,
        )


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
