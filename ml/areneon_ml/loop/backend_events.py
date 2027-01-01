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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import (
    GENESIS,
    backend_event_log_text,
    line_hash,
    read_backend_event_log,
    read_backend_events,
    reconcile,
    uncleared_taints,
)

from areneon_ml.loop import layout
from areneon_ml.loop.layout import RunDirError, sync_dir, write_file

#: The run's log, and the name of a generation's staged events inside its directory.
EVENT_LOG = "backend-events.jsonl"
STAGED = "backend-events.jsonl"
#: The entities of a generation's native games, inside its directory: absent without such a game.
NATIVE_HISTORY = "native-history.json"
#: The ledger delta of a generation that did not commit, in the run's ``native/``.
ABORTED_DELTA = "ledger-delta.json"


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


#: Why a run left the native engine, in words, by the cause of the event.
WHY_SHOWDOWN = {
    "canary_failure": "a safety check of its native games failed (a damage row, a tensor or the "
    "privacy canary)",
    "host_failure": "the native engine's host crashed, hung or answered something invalid",
    "check_overdue": "the check with the run's own model is overdue",
    "check_difference": "the check with the run's own model found a difference",
    "consecutive_differences": "the native engine differed in two generations in a row",
    "arm_single_difference": "the native engine differed once, in an experiment arm",
    "operator_off": "the operator switched native play off",
    "owner_decision": "the owner decided it",
}


@dataclass(frozen=True)
class OnShowdown:
    """A run that has a native engine and plays on Showdown."""

    generation: int
    at_unix: int
    cause: str
    #: The generations whose games may hold a wrong answer and that nobody has cleared.
    tainted: tuple[int, ...]

    def text(self) -> str:
        when = datetime.fromtimestamp(self.at_unix, UTC).strftime("%Y-%m-%d %H:%M UTC")
        marked = ", ".join(f"g{g}" for g in self.tainted) or "none"
        why = WHY_SHOWDOWN.get(self.cause, self.cause)
        return (
            f"the run plays on Showdown, which is slow, since generation {self.generation} "
            f"({when}): {why}. Generations not to be trusted: {marked}"
        )


def on_showdown(events: Sequence[dict[str, Any]]) -> OnShowdown | None:
    """Since when and why a run plays on Showdown; ``None`` while it plays natively. The first
    event of the present stay counts, not a later one that says it again."""
    since: dict[str, Any] | None = None
    for event in events:
        if event["kind"] == "mode":
            stays = event["backend_mode"] == "showdown"
            since = (since or event) if stays else None
    if since is None:
        return None
    marked = tuple(sorted(uncleared_taints(events)))
    return OnShowdown(since["generation"], since["at"], since["cause"], marked)


@dataclass(frozen=True)
class KnownEvents:
    """What a run's files say of its native engine, for a reader that changes nothing."""

    events: list[dict[str, Any]]
    #: What is wrong with the run log, in words, when the events are not simply its lines.
    warning: str | None = None
    #: How many events the log lacks and the newest generation holds: somebody lost or cut lines.
    lost: int = 0


def whole_lines(run_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    """The events of the run log's whole lines, for a reader that holds no lock, and whether a torn
    line follows them (a crash, or an append going on): it is no event yet."""
    path = run_dir / EVENT_LOG
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    whole, _, torn = text.rpartition("\n")
    return read_backend_event_log(f"{whole}\n" if whole else ""), bool(torn)


def known_events(run_dir: Path) -> KnownEvents:
    """The run's events from its log and from the newest committed generation, which holds the
    whole chain up to its commit: a log that is missing or shorter hides no event.

    A torn last line (a crash, or an append going on) is left out with a warning. The two chains
    must agree where both have an event: anything else is refused, as a changed log.
    """
    logged, torn = whole_lines(run_dir)
    warning = "the last line of the backend event log is torn" if torn else None
    staged: list[dict[str, Any]] = []
    numbers = [p for p in layout.generations_dir(run_dir).glob("g[0-9]*") if p.is_dir()]
    if numbers and (max(numbers) / STAGED).exists():
        staged = read_backend_event_log((max(numbers) / STAGED).read_text(encoding="utf-8"))
    lost = reconcile(logged, staged)
    if lost:
        warning = (
            f"the backend event log lacks {len(lost)} events that the newest generation holds: "
            "its copy is used"
        )
    return KnownEvents([*logged, *lost], warning, len(lost))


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


def next_event(
    events: list[dict[str, Any]], generation: int, now: float, body: dict[str, Any]
) -> dict[str, Any]:
    """The next line of the log, under ``generation`` or the last one in it if that is later. One
    that belongs to what is finished names the newest committed one: the next generation then still
    starts at attempt 1."""
    last = events[-1] if events else None
    place = (generation, 1)
    if last is not None:
        place = max(place, (last["generation"], last["attempt"]))
    return {
        "schema_version": 1,
        "seq": len(events),
        "prev": GENESIS if last is None else line_hash(last),
        "at": max(int(now), 0 if last is None else last["at"]),
        "generation": place[0],
        "attempt": place[1],
        **body,
    }
