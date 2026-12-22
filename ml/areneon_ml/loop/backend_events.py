"""The loop driver's writer of the backend event log (ADR-031 section 4, crash consistency; N7).

One writer, the driver, under the run's exclusive lock (game processes never append). A
generation's events are staged in its partial directory as ``backend-events.jsonl`` (the whole
chain so far, since the contract's reader needs a chain from seq 0) and so are committed with it
(the manifest lists the file). After the generation's rename the driver appends
them to ``<run>/backend-events.jsonl``, idempotent by seq and hash; on resume, a committed
generation whose staged events are missing from the run log has them appended; the staged events
of a generation that never committed go with its partial directory. The contract's reader checks
the chain, time and order of everything before and after an append.

A crash in the middle of an append can leave a torn last line (no newline). That line was never
acknowledged, so it is dropped and its event, still in the generation's staged file, is appended
again. Any other defect of the log is refused, never repaired.
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import (
    backend_event_log_text,
    read_backend_event_log,
    read_backend_events,
    reconcile,
)

from areneon_ml.loop.layout import RunDirError, sync_dir, write_file

#: The run's log, and the name of a generation's staged events inside its directory.
EVENT_LOG = "backend-events.jsonl"
STAGED = "backend-events.jsonl"


def stage_events(directory: Path, events: Sequence[dict[str, Any]]) -> None:
    """Stage a generation's events in its (partial) directory; no event, no file."""
    if events:
        read_backend_events(events)  # an invalid chain is never staged, so never sealed
        write_file(directory / STAGED, backend_event_log_text(events).encode("utf-8"))


def assert_run_lock_held(run_dir: Path) -> None:
    """Refuse unless some open handle holds ``<run>/.lock`` (the driver's ``run_lock``).

    A second open file description conflicts with the holder's ``flock`` even inside one
    process, so a successful non-blocking lock here means nobody holds it.
    """
    with (run_dir / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        fcntl.flock(handle, fcntl.LOCK_UN)
    raise RunDirError("the backend event writer runs under the run lock, which is not held")


def _drop_torn_tail(path: Path) -> None:
    """Cut a last line that has no newline (an append the crash tore); nothing else."""
    data = path.read_bytes()
    if data == b"" or data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1
    with path.open("r+b") as handle:
        handle.truncate(cut)
        os.fsync(handle.fileno())


def cut_torn_line(run_dir: Path) -> None:
    """At the start of whatever goes on with a run: drop the line a crash tore in the run log.

    An append drops it too, but a run that has nothing to append would read the torn log first.
    Needs the run lock.
    """
    assert_run_lock_held(run_dir)
    path = run_dir / EVENT_LOG
    if path.exists():
        _drop_torn_tail(path)


def read_run_log(run_dir: Path) -> list[dict[str, Any]]:
    """The run's events (none before the first), every line and the chain checked."""
    path = run_dir / EVENT_LOG
    if not path.exists():
        return []
    return read_backend_event_log(path.read_text(encoding="utf-8"))


def append_committed(run_dir: Path, generation_dir: Path) -> int:
    """Append the staged events of a committed generation that the log lacks; how many were added.

    Needs the run lock. A staged event at a logged position with another line, or one that does
    not continue the chain, is refused and nothing is written.
    """
    assert_run_lock_held(run_dir)
    staged_path = generation_dir / STAGED
    if not staged_path.exists():
        return 0
    path = run_dir / EVENT_LOG
    if path.exists():
        _drop_torn_tail(path)
    staged = read_backend_event_log(staged_path.read_text(encoding="utf-8"))
    todo = reconcile(read_run_log(run_dir), staged)
    if not todo:
        return 0
    with path.open("ab") as handle:
        handle.write(backend_event_log_text(todo).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    sync_dir(run_dir)
    return len(todo)


def reconcile_run(run_dir: Path, generation_dirs: Iterable[Path]) -> int:
    """At a resume: append what the committed generations (ascending) staged and the log lacks."""
    assert_run_lock_held(run_dir)
    return sum(append_committed(run_dir, directory) for directory in generation_dirs)


def append_aborted(run_dir: Path, events: Sequence[dict[str, Any]]) -> int:
    """Append the events a generation wrote before it failed to commit (a canary halt, ledger
    revocations, taints); how many were added.

    Needs the run lock. They continue the log's chain; one already logged is skipped, so a
    resume may offer them again. An event at a logged position with another line is refused.
    """
    assert_run_lock_held(run_dir)
    path = run_dir / EVENT_LOG
    if path.exists():
        _drop_torn_tail(path)
    logged = read_run_log(run_dir)
    todo = reconcile(logged, events)
    if not todo:
        return 0
    with path.open("ab") as handle:
        handle.write(backend_event_log_text(todo).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    sync_dir(run_dir)
    return len(todo)
