"""What a round found that was played before the round in front of it was committed
(``--next-round-early``).

Its games are kept only if the standing they were played on still holds and the round found
nothing. Otherwise they are played again, and what the round found must not be lost with them:

* A halt of native play (a privacy canary, a dead host) goes into the run's log, and the run stops
  for a person. The next start reads the log and plays on Showdown.
* A difference on the standing that still holds is kept in ``unsettled-g<N>.json`` beside the run's
  summaries. The round is played again knowing every round before it. If it then finds nothing on
  that same standing, the run stops: a difference that comes and goes is for a person to look at,
  who removes the file to let the run go on.
* A difference on a standing that has changed since need not show again: the change may be what
  removes it. It is kept in ``void-g<N>.json`` only, for a person; the file above becomes one too
  at the first start, or failed play, after its round is committed.

A start after a crash does the same from the round's summary, which the
play side writes before it tells anybody that the round has ended.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import GENESIS, line_hash
from areneon_contracts.contracts import jcs

from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import (
    ABORTED_DELTA,
    NATIVE_HISTORY,
    append_aborted,
    next_event,
    read_run_log,
)

#: A round before the one in front of it is committed: scratch, with the newest committed round
#: that it knew of.
MARKER = ".ahead-g{:06d}.json"
UNSETTLED = "unsettled-g{:06d}.json"
#: The summary of a round that halted native play, that was played on a standing which has changed
#: since, or whose difference is settled: for a person, nothing reads it.
VOID = "void-g{:06d}.json"


#: What places an event in a log; the rest is what it says.
_PLACE = {"schema_version", "seq", "prev", "at", "generation", "attempt"}


class StandingGoneError(RuntimeError):
    """The round's games cannot be kept; the round is played again."""


def unsettled(directory: Path, generation: int) -> Path:
    return directory / UNSETTLED.format(generation)


def lay_aside(directory: Path, newest: int) -> None:
    """What was unsettled of the committed rounds is settled: it stays for a person only."""
    for path in directory.glob("unsettled-g*.json"):
        generation = int(path.stem.rpartition("-g")[2])
        if generation <= newest:
            path.replace(directory / VOID.format(generation))


def _head(run_dir: Path) -> str:
    log = read_run_log(run_dir)
    return line_hash(log[-1]) if log else GENESIS


def _fits(run_dir: Path, summary: dict[str, Any]) -> bool:
    """Whether the summary's events, if it has any, follow the log as it is now."""
    events = summary.get("events") or []
    return not events or bool(events[0]["prev"] == _head(run_dir))


def must_show_again(run_dir: Path, directory: Path, generation: int) -> bool:
    """Whether the round found a difference when it was played ahead, on the log of now."""
    path = unsettled(directory, generation)
    return path.exists() and _fits(run_dir, layout.read_json(path))


def settle(  # noqa: PLR0913
    run_dir: Path,
    directory: Path,
    generation: int,
    summary: dict[str, Any],
    *,
    knew: int,
    committed: int,
    now: Callable[[], float] = time.time,
) -> str | None:
    """Keep what a round that is not taken over found; its cause if native play has halted.

    ``knew`` is the newest committed round when it was asked for, ``committed`` the one now. What
    goes into the log goes in under the first round that is not committed, which may be the one in
    front of it: the log's rounds do not go back, and that one is still to be played. If the log has
    grown since the round was asked for, only the halt and what it taints go in, for the round's
    other events follow from a ledger that is no longer in force. Needs the run lock."""
    events = summary.get("events") or []
    if not events:
        return None
    log, on_it = read_run_log(run_dir), _fits(run_dir, summary)
    halts = [e for e in events if e["kind"] == "mode" and e["backend_mode"] == "showdown"]
    name = UNSETTLED if on_it and not halts else VOID
    layout.write_atomic(directory / name.format(generation), jcs(summary) + b"\n")
    if not halts:
        return None
    # The native rounds that it did not know of when it named what it taints. A canary may be a
    # wrong feature row, which taints every native round before it but names none that it did not
    # know of or that is tainted already: so a canary taints them too.
    unknown = {g for g in range(knew + 1, committed + 1) if _played_natively(run_dir, g)}
    tainted = {g for e in events if e["kind"] == "taint" for g in e["generations"]}
    canary = any(e["cause"] == "canary_failure" for e in halts)
    bodies = [
        {k: v for k, v in e.items() if k not in _PLACE}
        for e in events
        if e["kind"] != "taint" and (on_it or e in halts)
    ]
    if tainted or canary:
        tainted |= unknown
    if tainted:
        taint = {"kind": "taint", "cause": "shadow_difference", "generations": sorted(tainted)}
        at = next(i for i, body in enumerate(bodies) if body["kind"] == "mode")
        bodies.insert(at, taint)
    said = [{k: v for k, v in e.items() if k not in _PLACE} for e in log[-len(bodies) :]]
    if said == bodies:  # a stop kept the scratch of a round whose halt is logged
        return str(halts[-1]["cause"])
    new: list[dict[str, Any]] = []
    for body in bodies:
        new.append(next_event(log + new, committed + 1, now(), body))
    if on_it and summary.get("ledger_delta") is not None:
        delta = {"after_seq": new[-1]["seq"] + 1, "delta": summary["ledger_delta"]}
        layout.write_atomic(directory / ABORTED_DELTA, jcs(delta) + b"\n")
    append_aborted(run_dir, new)
    return str(halts[-1]["cause"])


def _played_natively(run_dir: Path, generation: int) -> bool:
    return (layout.generation_dir(run_dir, generation) / NATIVE_HISTORY).exists()
