"""The driver's side of a natively played generation (ADR-032 section 7, N7 S7f).

The Node play script runs the attempt machine (``native-generation.ts``) and knows nothing of the
run directory's log. This module builds what it is handed (the standing: the ledger in force, the
routing, the run's event log and the committed generations' native entities) and reads back what it
returns (the events the generation added, its history entry, the tensor audit). The events are
staged in the generation's partial directory and appended to the run log after the commit, by the
one writer in ``backend_events.py``, under the run lock.

Where things live: ``<generation>/native-history.json`` is part of the generation (hashed with it;
it is what a later revocation taints and is deterministic), and ``<run>/native/g<N>.json`` is the
generation's summary (audit cost, attempts), written after the commit and outside every hash, like
the run-metrics record.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.loop import layout, round_ahead
from areneon_ml.loop.backend_events import (
    ABORTED_DELTA,
    NATIVE_HISTORY,
    append_aborted,
    read_run_log,
)
from areneon_ml.loop.games_overlap import NO_OVERLAP, GamesOverlap

if TYPE_CHECKING:  # audit_schedule reads this module
    from areneon_ml.loop.audit_schedule import ProgramFiles
    from areneon_ml.loop.machine_sizes import Settled
    from areneon_ml.loop.native_profile import NativeProfile, Start

HISTORY = NATIVE_HISTORY
#: The ledger in force after a generation's revisions, as a delta from the root ledger: staged
#: in the generation (hashed with it) as ``{after_seq, delta}``; the same shape in the run-level
#: sidecar below for a generation that did not commit.
LEDGER_DELTA = "native-ledger-delta.json"
SUMMARY_DIR = "native"
HASH_LENGTH = 64


class NativeStandingError(ValueError):
    """The standing for a native generation cannot be built from what the run has."""


@dataclass(frozen=True)
class NativeRun:
    """A run's native battle backend: its root ledger (read and checked by ``load_backend_ledger``)
    and the routing the config declares."""

    ledger: dict[str, Any]
    routing: dict[str, Any]
    #: The chain heads the owner journaled OUTSIDE the run (``--journaled-heads``): a JSON list of
    #: ``{seq, hash}``. A run whose log holds an owner ``clear`` cannot resume without them.
    journaled_heads: Path | None = None
    #: The generation's native games are played by the batched wave loop (``--native-wave``,
    #: ADR-032 section 7) and the routed Showdown processes budgeted beside it (``--native-routed``,
    #: None: the play script's default). Neither enters a game or a stream; without the wave there
    #: is no tensor audit, so the records of such a generation name no tier.
    wave: bool = False
    routed: int | None = None
    #: Continue the run with another native host than the one it is held to
    #: (``--switch-play-host``, ``loop.native_host``).
    switch_host: bool = False
    #: The Rust game workers of the run's inference service (``--native-workers``; None: the
    #: in-process wave host) and the native engine's threads (``--native-threads``; None: the play
    #: script's budget). Operational: neither enters a hash.
    workers: int | None = None
    threads: int | None = None
    #: A play process, and so a service, is started for each generation
    #: (``--per-generation-process``) and not once for the run.
    per_generation: bool = False
    #: The programs the tensor audit depends on (``loop.audit_schedule.ProgramFiles``). Given, the
    #: driver schedules each generation's audit; None leaves it to ``ARENEON_NATIVE_AUDIT``.
    programs: ProgramFiles | None = None
    #: The named settings the run plays with (``--native-profile``; None: typed by hand), and
    #: whether to continue a run that was played with other ones.
    profile: NativeProfile | None = None
    switch_profile: bool = False
    #: The machine and the environment of this start, for the profile's record.
    start: Start | None = None
    #: The shadow check and the re-score of a generation run at the same time
    #: (``--parallel-checks``) and not one after the other. Both must still pass before anything of
    #: the generation is kept, so it enters no hash.
    parallel_checks: bool = False
    #: How many processes score the re-score's sample and how many threads replay the shadow
    #: check's games beside each other (``--check-processes``). What is checked and what fails are
    #: the same for any number, so it enters no hash.
    check_processes: int = 1
    #: The threads that check the damage rows, when they are to start as soon as the last native
    #: game is written (``--rows-check-threads``); None: as many as the parts of the other checks,
    #: after the stream. The same rows are checked, so it enters no hash.
    rows_check_threads: int | None = None
    #: The re-score takes at least 32 decisions of each used inference graph as well
    #: (``--rescore-every-graph``). It decides only what is checked, so it enters no hash.
    rescore_every_graph: bool = False
    #: Each writer of finished native games has a thread of its own (``--writer-threads``). The same
    #: files, checks and failures, so it enters no hash.
    writer_threads: bool = False
    #: Those threads stay for the play session and read the games' records themselves
    #: (``--keep-writer-threads``). The same files, checks and failures, so it enters no hash.
    keep_writer_threads: bool = False
    #: The re-score's workers and the shadow's replays start when the last native game is written
    #: (``--early-checks``). The same samples and comparisons, so it enters no hash.
    early_checks: bool = False
    overlap: GamesOverlap = NO_OVERLAP
    #: The play units a generation's native games are divided over (``--native-units``), each a
    #: play process with its own service, workers and GPU. Operational: any number at any start.
    units: int = 1
    #: The sizes this start worked out from the machine or found written down, for their record.
    sizes: Settled | None = None


def rows_threads(native: NativeRun, reads_damage_rows: bool) -> int:
    """The threads that check the damage rows of a generation: as many as the run
    asks for (``--rows-check-threads``), or as the parts of each check.
    One part is done by the play process itself, but not while the other checks run beside it."""
    if native.rows_check_threads is not None:
        return native.rows_check_threads if reads_damage_rows else 0
    beside = native.check_processes > 1 or native.parallel_checks
    return native.check_processes if reads_damage_rows and beside else 0


#: The writers of finished games when nothing names another number, as in the play script.
DEFAULT_WRITERS = 2


@dataclass(frozen=True)
class NativeRequest:
    """What one generation's play call is given: the standing file the Node side reads, where it
    writes its summary, and the policy id the games routed to Showdown are labelled with."""

    state_path: Path
    summary_path: Path
    routed_policy_id: str
    wave: bool = False
    routed: int | None = None
    workers: int | None = None
    threads: int | None = None
    #: The game slots of each worker, from the run's profile (None: the service command's).
    slots: int | None = None
    #: The rows of an inference graph, from the run's profile (None: the service's own).
    rows: int | None = None
    #: How many finished games are written at once, and whether the pair reads the opponent sheet:
    #: only for the memory they take, the play reads both from its own inputs.
    writers: int = DEFAULT_WRITERS
    sheet: bool = False
    units: int = 1
    #: Only for the memory they take, as the writers.
    check_processes: int = 1
    rows_threads: int = 0
    writer_threads: bool = False
    overlap: GamesOverlap = NO_OVERLAP
    keep_writer_threads: bool = False


def committed_history(run_dir: Path, generations: list[int]) -> list[dict[str, Any]]:
    """The native entities of each committed generation that played a native game."""
    found: list[dict[str, Any]] = []
    for generation in generations:
        path = layout.generation_dir(run_dir, generation) / HISTORY
        if path.exists():
            entry = layout.read_json(path)
            found.append({"generation": entry["generation"], "entities": entry["entities"]})
    return found


def journaled_heads(native: NativeRun, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The heads the owner journaled (``--journaled-heads``): needed once the log holds a clear."""
    if native.journaled_heads is None:
        if any(event["kind"] == "clear" for event in events):
            raise NativeStandingError(
                "the run log holds an owner clear: give --journaled-heads, "
                "the file of chain heads ({seq, hash} list) the owner journaled outside the run"
            )
        return []
    try:
        heads = json.loads(native.journaled_heads.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise NativeStandingError(f"--journaled-heads cannot be read: {error}") from error
    if not isinstance(heads, list) or not all(
        isinstance(h, dict)
        and set(h) == {"seq", "hash"}
        and isinstance(h["seq"], int)
        and not isinstance(h["seq"], bool)
        and isinstance(h["hash"], str)
        and len(h["hash"]) == HASH_LENGTH
        for h in heads
    ):
        raise NativeStandingError("--journaled-heads must hold a list of {seq, hash} heads")
    return heads


def recover_aborted(run_dir: Path) -> int:
    """At a resume: append the events an aborted generation's summary holds and the log lacks
    (a crash between the failed play and the append), then drop every scratch file of the
    native directory. What a round found that was played before the one in front of it was
    committed is settled first (``round_ahead``). Needs the run lock."""
    directory = summary_dir(run_dir)
    if not directory.is_dir():
        return 0
    added = 0
    ahead = [*directory.glob(".ahead-g*.json"), *directory.glob("unsettled-g*.json")]
    last = layout.latest_complete(run_dir) if ahead else None
    newest = 0 if last is None else last.generation
    round_ahead.lay_aside(directory, newest)
    for path in sorted(directory.glob(".summary-g*.json")):
        try:
            summary = layout.read_json(path)
        except (OSError, ValueError) as error:
            # Never skip and delete it: its events may be the only record of a canary halt.
            raise NativeStandingError(
                f"{path.name} cannot be read: repair or remove it by hand ({error})"
            ) from error
        marker = path.with_name(path.name.replace(".summary-", ".ahead-", 1))
        generation = int(path.stem.rpartition("-g")[2])
        if isinstance(summary, dict) and marker.exists():
            # Also of one whose play failed: what it found does not name the rounds that it did not
            # know of, so a difference counts only once it is played again knowing them.
            round_ahead.settle(
                run_dir,
                directory,
                generation,
                summary,
                knew=layout.read_json(marker)["knew"],
                committed=newest,
            )
        elif isinstance(summary, dict) and summary.get("aborted") is True:
            events = summary.get("events", [])
            added += append_aborted(run_dir, events)
            if events and summary.get("ledger_delta") is not None:
                layout.write_json(
                    directory / ABORTED_DELTA,
                    {"after_seq": events[-1]["seq"] + 1, "delta": summary["ledger_delta"]},
                )
    # The last two keep files of a generation that was trained beside its checks: its whole stream,
    # and the first Episode of one whose stream was not written yet.
    for pattern in (".*-g*.json", ".stream-g*.jsonl", ".episode-g*.jsonl"):
        for scratch in directory.glob(pattern):
            scratch.unlink()
    return added


def ledger_delta_in_force(run_dir: Path, generations: list[int]) -> dict[str, Any] | None:
    """The ledger delta of the latest revision: the one whose log position (``after_seq``) is
    highest among the committed generations' staged files and the aborted generations' sidecar."""
    found: list[dict[str, Any]] = []
    for generation in generations:
        path = layout.generation_dir(run_dir, generation) / LEDGER_DELTA
        if path.exists():
            found.append(layout.read_json(path))
    sidecar = summary_dir(run_dir) / ABORTED_DELTA
    if sidecar.exists():
        found.append(layout.read_json(sidecar))
    if not found:
        return None
    return max(found, key=lambda entry: entry["after_seq"])["delta"]  # type: ignore[no-any-return]


def _committed(run_dir: Path, last: int) -> list[int]:
    return [g for g in range(1, last + 1) if layout.generation_dir(run_dir, g).is_dir()]


def standing_mark(native: NativeRun, run_dir: Path, last_committed: int) -> str:
    """The hash of what in a standing decides how a round is played: the routing, every event (and
    so the mode) and the ledger in force, as its revision of the root.

    The rest of a standing is not in it, because it plays no game: the committed rounds' entities
    and their number name what an event taints and change with every round, and the journaled heads
    only vouch for a clear event, in a file that may be written while a round plays. So two
    standings with one mark play a round alike, as long as the round adds no event of its own."""
    parts = {
        "routing": native.routing,
        "events": read_run_log(run_dir),
        "ledger_delta": ledger_delta_in_force(run_dir, _committed(run_dir, last_committed)),
    }
    return sha256_hex(jcs(parts))


def standing_state(native: NativeRun, run_dir: Path, last_committed: int) -> dict[str, Any]:
    """The JSON the play script resumes its standing from."""
    events = read_run_log(run_dir)
    committed_generations = _committed(run_dir, last_committed)
    delta = ledger_delta_in_force(run_dir, committed_generations)
    if delta is not None and not any(event["kind"] == "ledger" for event in events):
        raise NativeStandingError(
            "a ledger delta is kept but the run log holds no ledger event: refusing a ledger "
            "the log does not vouch for"
        )
    return {
        "ledger": native.ledger,
        "routing": native.routing,
        "events": events,
        "committed": committed_history(run_dir, committed_generations),
        "ledger_delta": delta,
        "journaled": journaled_heads(native, events),
        "last_committed": max(committed_generations, default=0),
    }


class StandingEncoder:
    """The bytes of a run's standing files: ``jcs(standing)`` and one newline, always.

    The root ledger is by far the largest part (about 100 MB) and one object for the whole run: a
    revision travels beside it, as ``ledger_delta``. The canonical form of an object is that of its
    members in key order, so the ledger's own bytes are made once and kept, and only the other
    members are encoded for each generation. The bytes belong to the ledger object they were made
    from (which is read once and never changed in place): another object is encoded in full. They
    are held in memory only, so a new process, on any machine, makes them again from the ledger.
    """

    def __init__(self) -> None:
        self._ledger: dict[str, Any] | None = None
        self._bytes = b""

    def _ledger_bytes(self, ledger: dict[str, Any]) -> bytes:
        if self._ledger is not ledger:
            self._bytes = jcs(ledger)
            self._ledger = ledger
        return self._bytes

    def encode(self, standing: dict[str, Any]) -> bytes:
        members = [
            jcs(key) + b":" + (self._ledger_bytes(value) if key == "ledger" else jcs(value))
            for key, value in sorted(standing.items(), key=lambda m: m[0].encode("utf-16-be"))
        ]
        return b"{" + b",".join(members) + b"}\n"


def summary_dir(run_dir: Path) -> Path:
    return run_dir / SUMMARY_DIR


def native_diagnostics(
    summary: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The run metrics' ``tensor_audit`` and ``sheet_blocks`` values of a native summary.

    None without a summary (a run with no native backend). An audit that was off has no value; one
    that was on has a value with ``checked`` 0 when every game went to Showdown. The blocks are the
    committed attempt's, and None when it has none.
    """
    if summary is None:
        return None, None
    audit = summary.get("tensor_audit")
    return None if audit is None or audit["mode"] == "off" else audit, summary.get("sheet_blocks")
