"""``python -m areneon_ml.loop.watchdog``: start a run and stop it on its declared limits.

It checks the start (:mod:`areneon_ml.loop.run_limits`), runs ``python -m areneon_ml.loop run`` as
a child, and looks at the run directory after each committed generation. The run is stopped by the
first of these:

* ``max_hours``: the run command's time, all its starts on this machine together;
* ``disk``: the disk is fuller than the limit;
* ``backlog``: too many committed generations have no confirmed copy in the results bucket;
* ``non_finite_loss``, ``clip_fraction``, ``approx_kl``: the rules of
  :func:`areneon_ml.loop.health.stop_cause` (the last two for three generations in a row);
* ``forfeits``: too many forfeits in one generation;
* ``wrong_lists``: the native engine offered a wrong list in too many games of the run
  (:mod:`areneon_ml.loop.refused_games`). Counted from the last accepted stop of this cause on, and
  no more once the run plays on Showdown;
* ``calibration``: the declared generation took too long against the prediction, or
  ``calibration_unchecked``: that one and the next have no metrics to tell by;
* ``collapse``: a fresh run's network has collapsed (:mod:`..inspector.checkpoint_health`; a
  warm-started run is only noted), by the rule of :mod:`areneon_ml.loop.collapse_rule` for its
  alarms, or ``collapse_unchecked``: the check could not be made;
* ``plateau``: the newest pair no longer beats its own pair of some generations before by enough,
  several times in a row (:mod:`areneon_ml.loop.plateau`, played beside the run on the CPU), or
  ``plateau_unchecked``: two of those matches in a row gave no score;
* ``trap_contradiction``: a trapping scenario that the engine's own data let the sheet rebuild leave
  out showed a flag after all. Whoever finds it leaves the mark ``CONTRADICTION`` beside the run,
  so the run is stopped however the fault itself ends, and is not tried again;
* ``unreadable_generation``: a file of a committed generation is missing or not what it should be.

With ``--prune-keep N`` it also frees the disk of old generations' bulk files, never before the
results bucket holds them (:mod:`areneon_ml.loop.prune`).

A stop is SIGTERM to the child's process group: the driver cleans up, and the generation in flight
is dropped as after any kill, so what is left is whole committed generations. Whatever of the group
is still there after that is killed.

The run ends with its watchdog. The watchdog ignores SIGHUP and writes to files as well, so a
dropped terminal ends neither; and the child runs through :mod:`areneon_ml.loop.tether`, which ends
it when the watchdog is gone, however it went. A new start goes on from the last committed
generation. It first waits for a run that is still ending, and ends one that lost its watchdog and
its tether both; a run no watchdog started is never touched, the start is refused.

A run that fails is started again after ``RETRY_SECONDS``, with the fault in the log. ``MAX_TRIES``
starts without a new committed generation are the end of it, whoever made them (this command, a
supervisor, a reboot): a stop with the cause ``no_progress``. A run that refuses its own config is
not tried again: a stop with the cause ``run_refused``. Limits, hours included, count over
all starts and the pauses between them.

A stop is on disk before anything is ended and before its generation counts as judged, so it is not
forgotten when the watchdog dies in the middle of it.

But for pruning the run directory is only read. What the watchdog writes is beside it, in
``<run-dir>.watch/``:

* ``watch.json``, every few seconds: the time (``heartbeat_unix``), the watchdog's process, what
  this start of the run is known by, the time used, the last generation judged and whether the
  calibration was checked, the tries of the next generation, the last fault, and the exit code
  of a run that has ended (null while it plays); and, when there are any, ``refused_games``: in how
  many games of the whole run the native engine offered a wrong list or refused a choice from its
  own, and in how many it offered a wrong list since the last accepted stop for that;
* ``watchdog.log`` and ``run.log``: what the watchdog says, and all output of the run;
* ``stop.json``, after a stop: counts and the cause only. A run with a stop record is not started
  again until its owner has renamed it to ``accepted-stop-<n>.json``. ``watch.json`` counts the
  stops, so a record that was deleted or moved elsewhere does not count as accepted.

A run that was watched before is not started without that state: its generations show it, and so
does ``<run-dir>.push/watched.json``, where the results push notes the hours and stops it stored.

Exit codes: 0 for a finished run; the run's own 2 and 3, for a start it refused itself;
``EXIT_STOPPED`` when the watchdog stopped it; ``EXIT_REFUSED`` when it may not start; 2 for a wrong
command line. A supervisor starts again only what ended otherwise: a watchdog that died.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.inspector import collapse_check
from areneon_ml.inspector.checkpoint_health import HealthError, Report, check_run
from areneon_ml.loop import layout, refused_games, tether
from areneon_ml.loop.backend_events import OnShowdown, known_events, on_showdown
from areneon_ml.loop.collapse_rule import collapsed
from areneon_ml.loop.health import MICRO, STREAK, Limits, stop_cause
from areneon_ml.loop.left_behind import Started, match_mark, named
from areneon_ml.loop.metrics import metrics_path
from areneon_ml.loop.plateau import Child, Plateau, end_group
from areneon_ml.loop.prune import (
    PruneError,
    Pruner,
    aggregated_generations,
    confirmed_manifests,
)
from areneon_ml.loop.run_limits import PreflightError, RunLimits, Start, preflight, read_limits

#: What ``scripts/start_run.py`` gives a run whose experiment has a budget: the hours it may use in
#: all, those used on other machines, since when this one counts and when to warn. They are private:
#: the log names shares only.
BUDGET = "ARENEON_BUDGET"
#: Apart from the run command's own codes, so that a supervisor can tell when not to start again.
EXIT_STOPPED = 20
EXIT_REFUSED = 21
POLL_SECONDS = 15.0
#: The driver's own cleanup is bounded; past this the whole process group is killed.
GRACE_SECONDS = 120.0
LOCK_POLL_SECONDS = 1.0
#: The push notes the hours of a state it read: so far may the last state be behind it.
WATCHED_SLACK_SECONDS = 60
#: The push writes its heartbeat at every look and after every part of an upload.
PUSH_SILENT_SECONDS = 300.0
#: Starts without a new committed generation before the run counts as unable to go on.
MAX_TRIES = 3
RETRY_SECONDS = 30.0
#: The run command's codes for a wrong command line, and for a config it refuses.
CODE_USAGE = 2
CODE_REFUSED = 3
#: Set by ``scripts/start_run.py``: the command that accepts a stop and goes on, ``{stop}`` for the
#: stop's number.
GO_ON = "ARENEON_GO_ON"
#: The stops a run cannot go on after: its limits do not change, and its hours are used up.
FINAL = {
    "max_hours": "this run cannot go on: its hours are used up",
    "superseded": "another machine went on with this run: it cannot go on here",
}
#: What a run is found as when SIGTERM ends its watchdog: it plays, or the same signal has ended it.
ENDED_IN_ORDER = (None, 128 + signal.SIGTERM, -signal.SIGTERM)
#: The last line of every end that was meant: the work has ended, the rent has not.
RENT = "a rented machine goes on costing money until its owner destroys it at the provider"
#: How much of the run's last line the log and the state repeat.
FAULT_CHARS = 300
WATCH = "watch.json"
STOP = "stop.json"
LOG = "watchdog.log"
#: The mark of a contradiction, and the variable that says where it goes: a thread of the play
#: process makes it (``packages/team-dataset/src/sheet-service.ts``). Only that it is there counts.
CONTRADICTION = "contradiction"
CONTRADICTION_ENV = "ARENEON_CONTRADICTION_MARK"
LOCK = ".lock"
RUN_LOG = "run.log"
#: Generations in a row without metrics before the calibration counts as impossible.
MISSED_METRICS = 2
#: What reading a file that is missing, cut or of another shape raises.
UNREADABLE = (OSError, ValueError, KeyError, TypeError, AttributeError)


def watch_dir(run_dir: Path) -> Path:
    return run_dir.with_name(f"{run_dir.name}.watch")


@dataclass(frozen=True)
class Stop:
    cause: str
    generation: int


def contradicted(run_dir: Path, newest: int) -> Stop | None:
    """The stop of a run whose sheet rebuild left the mark of a contradiction."""
    marked = (watch_dir(run_dir) / CONTRADICTION).exists()
    return Stop("trap_contradiction", newest) if marked else None


def forget_mark(run_dir: Path, stop: Stop) -> None:
    """The stop's record stands for the mark from now on. Called when nothing of the run is left
    that could make it again; a mark that stays only means one more stop."""
    if stop.cause == "trap_contradiction":
        (watch_dir(run_dir) / CONTRADICTION).unlink(missing_ok=True)


def _finite_json(path: Path) -> dict[str, Any]:
    """A JSON file of the run; NaN and infinity are read as they are written."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return value


@dataclass
class Judge:
    """Reads committed generations, each once and in order."""

    run_dir: Path
    limits: RunLimits
    check: Callable[[Path, int], Report] = check_run
    #: The last generation judged.
    done: int = 0
    #: Whether the calibration generation's time was checked, and the metrics missed until then.
    calibrated: bool = False
    missed: int = 0
    notes: list[str] = field(default_factory=list)
    #: The alarms of the generations checked in this start.
    alarms: dict[int, list[str]] = field(default_factory=dict)
    #: The games with a record in ``refused-games/``, of the generations counted in this start.
    refused: dict[int, refused_games.Counted] = field(default_factory=dict)

    def newest(self) -> int:
        """The newest committed generation, 0 before there is one."""
        base = layout.generations_dir(self.run_dir)
        names = [p.name for p in base.glob("g[0-9]*")] if base.is_dir() else []
        return max((int(name[1:]) for name in names), default=0)

    def judge(self) -> Stop | None:
        """The first stop among the generations committed since the last call.

        The driver writes a generation's metrics just after its commit, so a generation waits for
        them; one whose metrics a crash lost is judged without them once the next is committed.
        """
        newest = self.newest()
        while self.done < newest:
            generation = self.done + 1
            if generation == newest and not metrics_path(self.run_dir, generation).exists():
                return None
            try:
                cause = self._cause(generation)
            except UNREADABLE as exc:
                self.notes.append(f"generation {generation}: {type(exc).__name__} in its files")
                cause = "unreadable_generation"
            self.done = generation
            if cause is not None:
                return Stop(cause, generation)
        return None

    def _cause(self, generation: int) -> str | None:
        limits = self.limits
        folder = layout.generation_dir(self.run_dir, generation)
        first = max(1, generation - STREAK + 1)
        reports = [
            _finite_json(layout.generation_dir(self.run_dir, g) / "train-report.json")
            for g in range(generation, first - 1, -1)
        ]
        if not all(isinstance(report["battle"], dict) for report in reports):
            raise ValueError("a train report has no Battle part")
        found = Limits(limits.clip_ppm, limits.kl_ppm, limits.forfeit_ppm)
        cause = stop_cause(reports[0], reports[1:], [], "", found, judge_rows=False)
        if cause is not None:
            return cause
        summary = _finite_json(folder / "generation.json")
        if summary["forfeits"] * MICRO > limits.forfeit_ppm * len(summary["games"]):
            return "forfeits"
        if self._wrong_lists(generation):
            return "wrong_lists"
        if not self.calibrated and generation >= limits.calibration_generation:
            slow = self._calibrate(generation)
            if slow is not None:
                return slow
        return self._collapse(generation) if generation in limits.collapse_generations else None

    def _wrong_lists(self, generation: int) -> bool:
        """Whether the native engine offered too many wrong lists since the last accepted stop."""
        self.refused[generation] = now = refused_games.count(self._folder(generation))
        if now:
            self.notes.append(
                f"ALERT: generation {generation}: games with a wrong list from the native engine: "
                f"{now.wrong_list}, with a refused choice from its own list: {now.refused_choice}. "
                f"Their records are in {layout.REFUSED_GAMES}/"
            )
        self.count_refused(generation)
        counted = range(self._accepted_wrong_lists() + 1, generation + 1)
        found = self._wrong_since(counted)
        if not found or not refused_games.over_limit(found, map(self._folder, counted)):
            return False
        return on_showdown(known_events(self.run_dir).events) is None

    def _wrong_since(self, generations: range) -> int:
        return refused_games.total(self.refused[g] for g in generations).wrong_list

    def refused_state(self) -> dict[str, int] | None:
        """The run's refused games for the state file: over the whole run, and the wrong lists since
        the last stop for them that a person accepted. None when there are none."""
        if not (whole := self.count_refused(self.done)):
            return None
        try:
            accepted = self._accepted_wrong_lists()
        except UNREADABLE:  # the start checks these files, and refuses one that cannot be read
            accepted = 0
        return {
            "refused_choice": whole.refused_choice,
            "wrong_list": whole.wrong_list,
            "wrong_list_since_accepted": self._wrong_since(range(accepted + 1, self.done + 1)),
        }

    def _folder(self, generation: int) -> Path:
        return layout.generation_dir(self.run_dir, generation)

    def _accepted_wrong_lists(self) -> int:
        """The generation of the last stop for wrong lists that was accepted, or 0. Nothing here
        accepts one: a person renames the record or gives ``start_run`` the stop's number."""
        stops = [_finite_json(p) for p in watch_dir(self.run_dir).glob("accepted-stop-*.json")]
        return max(
            (int(s["generation"]) for s in stops if s.get("cause") == "wrong_lists"), default=0
        )

    def count_refused(self, last: int) -> refused_games.Counted:
        """The run's games with a record, to this generation. After a new start the earlier
        generations are counted again. One that lacks records is noted and counts the others; one
        that cannot be read is noted and counts none."""
        for g in range(1, last + 1):
            if g in self.refused:
                continue
            try:
                self.refused[g] = refused_games.count(self._folder(g))
            except refused_games.MissingRecordsError as exc:
                self.notes.append(
                    f"generation {g}: its refused games: its manifest or some records are missing"
                )
                self.refused[g] = exc.counted
            except UNREADABLE as exc:
                self.notes.append(f"generation {g}: its refused games: {type(exc).__name__}")
                self.refused[g] = refused_games.Counted()
        return refused_games.total(self.refused[g] for g in range(1, last + 1))

    def _calibrate(self, generation: int) -> str | None:
        """The time of the calibration generation, or of the next one when its metrics are lost."""
        path = metrics_path(self.run_dir, generation)
        if not path.exists():
            self.missed += 1
            self.notes.append(f"generation {generation}: no metrics, so its time was not checked")
            return "calibration_unchecked" if self.missed >= MISSED_METRICS else None
        self.calibrated = True
        took = sum(_finite_json(path)["phase_ms"].values())
        slow = took > self.limits.calibration_seconds * self.limits.calibration_permille
        return "calibration" if slow else None

    def _collapse(self, generation: int) -> str | None:
        """What the alarms say (:mod:`areneon_ml.loop.collapse_rule`). After a new start the alarms
        of the generations before are not known any more: those that matter are checked again."""
        checked, in_a_row = self.limits.collapse_generations, self.limits.collapse_alarms_in_a_row
        first, last = min(checked), max(checked)
        rows: list[dict[str, Any]] = []
        for g in range(generation, max(first, generation - in_a_row + 1) - 1, -1):
            if g not in self.alarms and (unchecked := self._check(g)) is not None:
                return unchecked
            rows.insert(0, {"generation": g, "alarms": self.alarms[g]})
            if not self.alarms[g]:
                break
        why = collapsed(rows, in_a_row, last)
        if self.alarms[generation]:
            said = why or f"an alarm, no stop ({', '.join(self.alarms[generation])})"
            self.notes.append(f"generation {generation}: {said}")
        return None if why is None else "collapse"

    def _check(self, generation: int) -> str | None:
        """Note the alarms of a generation; the cause of a stop if the check cannot be made."""
        try:
            report = self.check(self.run_dir, generation)
        except (HealthError, RuntimeError, *UNREADABLE) as exc:
            why = str(exc) if isinstance(exc, HealthError) else type(exc).__name__
            self.notes.append(f"generation {generation}: {why}")
            return "collapse_unchecked"
        self.notes.extend(report.text().splitlines())
        # A warm-started run is only noted.
        found = report.alarms if report.exit_code else ()
        self.alarms[generation] = [f"{alarm.role}: {alarm.check}" for alarm in found]
        return None


def unpushed_generations(run_dir: Path, newest: int) -> int:
    """How many of the generations 0 to ``newest`` the results push has not confirmed.

    The push keeps ``<run-dir>.push/state.json``; without it, or with one that cannot be read,
    nothing is confirmed.
    """
    try:
        return newest + 1 - len(confirmed_manifests(run_dir))
    except PruneError:
        return newest + 1  # a state that says nothing sure confirms nothing


def superseded(run_dir: Path) -> bool:
    """Whether the results push ended because another machine has claimed the run."""
    try:
        beat = _finite_json(run_dir.with_name(f"{run_dir.name}.push") / "heartbeat.json")
        return bool(beat["failing"] == "superseded")
    except UNREADABLE:
        return False


def push_silence(run_dir: Path, now: float) -> str | None:
    """Why nothing is taking the run's results away right now, or None while the push goes on.

    The push keeps ``<run-dir>.push/heartbeat.json`` while it follows the run.
    """
    beat = run_dir.with_name(f"{run_dir.name}.push") / "heartbeat.json"
    if not beat.exists():
        return "it is not running"
    try:
        state = _finite_json(beat)
        age, failing = now - float(state["heartbeat_unix"]), state["failing"]
    except UNREADABLE:
        return "its heartbeat cannot be read"
    if age > PUSH_SILENT_SECONDS:
        return f"it has been silent for {int(age // 60)} minutes"
    return None if failing is None else f"it fails: {failing}"


def disk_used_permille(path: Path) -> int:
    usage = shutil.disk_usage(path)
    return (usage.total - usage.free) * 1000 // usage.total


@dataclass(frozen=True)
class Tries:
    """The starts since ``committed`` that brought no new generation; the one that did is none, and
    neither is one that was ended in order, by SIGTERM."""

    committed: int = 0
    count: int = 0
    #: The stops the run had then: one more accepted stop gives new tries.
    stops: int = 0

    def next(self, committed: int, stops: int) -> Tries:
        same = (self.committed, self.stops) == (committed, stops)
        return Tries(committed, self.count + 1 if same else 1, stops)

    def as_dict(self) -> dict[str, int]:
        return {"committed": self.committed, "count": self.count, "stops": self.stops}


def write_stop(run_dir: Path, limits: RunLimits, stop: Stop, committed: int, used: float) -> None:
    record = {
        "cause": stop.cause,
        "committed_generations": committed,
        "format": "run-stop/1",
        "generation": stop.generation,
        "limits_hash": limits.hash,
        "used_seconds": int(used),
    }
    layout.write_atomic(watch_dir(run_dir) / STOP, json.dumps(record, sort_keys=True).encode())


@dataclass
class Watch:
    """One start of the run command under its limits."""

    judge: Judge
    child: Child
    plateau: Plateau
    started_as: Started
    #: Seconds earlier starts used.
    used: float = 0.0
    #: Times the run was stopped, in all its starts.
    stops: int = 0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    disk: Callable[[Path], int] = disk_used_permille
    kill: Callable[[int, int], None] = os.killpg
    pruner: Pruner | None = None
    say: Callable[[str], None] = print
    #: What was last said of a run that left the native engine.
    halted: OnShowdown | None = None
    tries: Tries = field(default_factory=Tries)
    last_fault: dict[str, Any] | None = None
    go_on: str = ""
    #: The budget of the whole experiment (``BUDGET``); its warnings said so far.
    budget: Mapping[str, Any] | None = None
    told: int = 0

    def __post_init__(self) -> None:
        self.started = self.clock()

    def seconds(self) -> float:
        return self.used + self.clock() - self.started

    def _save(self, code: int | None = None) -> None:
        if (newest := self.judge.newest()) != self.tries.committed:
            self.tries = Tries(newest, 0, self.tries.stops)
        state = {
            "calibrated": self.judge.calibrated,
            "exit_code": code,
            "go_on": self.go_on,
            "heartbeat_unix": int(time.time()),
            "last_fault": self.last_fault,
            "metrics_missed": self.judge.missed,
            "pid": os.getpid(),
            "push_silent": push_silence(self.judge.run_dir, time.time()),
            "started": self.started_as.as_dict(),
            "judged_generation": self.judge.done,
            "limits_hash": self.judge.limits.hash,
            "plateau": self.plateau.as_dict(),
            "stops": self.stops,
            "tries": self.tries.as_dict(),
            "used_seconds": int(self.seconds()),
        }
        if (refused := self.judge.refused_state()) is not None:
            state["refused_games"] = refused
        layout.write_atomic(
            watch_dir(self.judge.run_dir) / WATCH, json.dumps(state, sort_keys=True).encode()
        )

    def tell_budget(self, now: float) -> None:
        """Say once that the experiment's budget is nearly used, and once that it is."""
        if self.budget is None:
            return
        whole = float(self.budget["hours"])
        used = self.budget["before_hours"] + (now - self.budget["since_unix"]) / 3600
        level = 2 if used >= whole else int(used * 1000 >= whole * self.budget["warn_permille"])
        if level > self.told:
            words = "THE BUDGET IS USED UP" if level == 2 else "WARNING: BUDGET"  # noqa: PLR2004
            self.say(
                f"watchdog: {words}: {int(used * 100 / whole)}% used. The run goes on, and "
                "nothing here ends the rental"
            )
            self.told = level

    def _find(self) -> Stop | None:
        limits, judge = self.judge.limits, self.judge
        self.tell_budget(time.time())
        if (wrong := contradicted(judge.run_dir, judge.newest())) is not None:
            return wrong
        if superseded(judge.run_dir):
            return Stop("superseded", judge.newest())
        if self.seconds() >= limits.max_hours * 3600:
            return Stop("max_hours", judge.newest())
        if self.disk(judge.run_dir.parent) >= limits.disk_used_permille:
            return Stop("disk", judge.newest())
        newest = judge.newest()
        if newest and unpushed_generations(judge.run_dir, newest) > limits.max_unpushed_generations:
            return Stop("backlog", newest)
        before = judge.done
        self._engine()
        stop = judge.judge()
        if judge.done != before:
            hours = self.seconds() / 3600
            self.say(f"watchdog: generation {judge.done} judged, {hours:.1f} h used")
        if stop is None and (flat := self.plateau.step(judge.done)) is not None:
            stop = Stop(*flat)
        for note in (*judge.notes, *self.plateau.notes):
            self.say(f"watchdog: {note}")
        judge.notes.clear()
        self.plateau.notes.clear()
        if stop is None:
            self._prune(newest)
        return stop

    def _engine(self) -> None:
        """Say once when, and again whenever it changes, that the run plays on Showdown."""
        try:
            found = on_showdown(known_events(self.judge.run_dir).events)
        except UNREADABLE as exc:
            self.judge.notes.append(f"the backend event log: {type(exc).__name__}")
            return
        if found is not None and found != self.halted:
            self.say(f"watchdog: WARNING: {found.text()}")
        self.halted = found

    def _prune(self, newest: int) -> None:
        """Free the disk of what the bucket surely has: nothing while the push is silent or fails,
        for then nobody has looked whether the bucket still holds what the push state says."""
        if self.pruner is None or push_silence(self.judge.run_dir, time.time()) is not None:
            return
        # A generation not judged yet, one the collapse check may look back at, or one that a
        # plateau match reads, stays whole.
        judged = self.judge.done + 2 - self.judge.limits.collapse_alarms_in_a_row
        try:
            freed = self.pruner.step(newest, min(judged, self.plateau.needed))
        except (PruneError, OSError) as exc:
            why = exc if isinstance(exc, PruneError) else f"a file could not be deleted ({exc})"
            self.say(f"watchdog: pruning is over: {why}")
            self.pruner = None
            return
        if freed:
            self.say(f"watchdog: pruned to generation {self.pruner.next - 1}, {freed} bytes")

    def run(self) -> int:
        """Watch until the child ends or a limit is reached; returns the exit code."""
        try:
            self._save()  # whose process group this is, before anything else can happen
            while True:
                code = self.child.poll()
                stop = self._find()  # once more after the child ended: its last generation
                if stop is not None:
                    self._record(stop)  # before the state that calls the generation judged
                self._save(EXIT_STOPPED if stop is not None else code)
                if stop is not None:
                    self._reap()
                    forget_mark(self.judge.run_dir, stop)
                    private = self.judge.limits.real_teams
                    say_stopped(self.judge.run_dir, stop, self.go_on, self.say, private=private)
                    return EXIT_STOPPED
                if code is not None:
                    return code
                self.sleep(POLL_SECONDS)
        except (SystemExit, KeyboardInterrupt):  # SIGTERM or Ctrl-C: somebody ended the run
            if self.child.poll() in ENDED_IN_ORDER:
                self._give_try_back()
            raise
        finally:
            self._reap()

    def _give_try_back(self) -> None:
        """This start was no failed one. Only the count changes in the state on disk: what was
        being judged when the signal came has perhaps not got its stop yet, and must not be called
        judged."""
        path = watch_dir(self.judge.run_dir) / WATCH
        with contextlib.suppress(*UNREADABLE):
            state = _finite_json(path)
            if state["started"] == self.started_as.as_dict() and state["tries"]["count"] > 0:
                tries = state["tries"] | {"count": state["tries"]["count"] - 1}
                layout.write_atomic(
                    path, json.dumps(state | {"tries": tries}, sort_keys=True).encode()
                )

    def _record(self, stop: Stop) -> None:
        judge = self.judge
        write_stop(judge.run_dir, judge.limits, stop, judge.newest(), self.seconds())
        self.stops += 1
        self.say(f"watchdog: stopping the run at generation {stop.generation}: {stop.cause}")

    def _reap(self) -> None:
        """End the child and an evaluation, each with everything it started."""
        self.plateau.end()
        end_group(self.child, GRACE_SECONDS, self.kill)
        for group in self.started_as.groups():  # what left the run's group: a detached service
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


def go_on_words(env: Mapping[str, str], run_dir: Path, stops: int) -> str:
    """The command that accepts the next stop of a run that had ``stops`` until now."""
    number = str(stops + 1)
    if (words := env.get(GO_ON)) is not None:
        return words.replace("{stop}", number)
    start = "python -m scripts.start_run"
    return f"{start} --accept-stop {number} --run-dir {run_dir}  # then start it as before"


def say_stopped(
    run_dir: Path, stop: Stop, go_on: str, say: Callable[[str], None], *, private: bool = False
) -> None:
    """``private``: a run on the owner's teams, which no push takes to a bucket."""
    say(f"watchdog: the run ended after {stop.cause}")
    if stop.cause in FINAL:
        say(f"watchdog: {FINAL[stop.cause]}")
    else:
        if stop.cause == "collapse_unchecked":
            words = collapse_check.command(run_dir, stop.generation)
            say(f"watchdog: make the check by hand first: {words}")
        say(f"watchdog: to accept this stop and go on, once its cause is dealt with: {go_on}")
    if private:
        say("watchdog: this run is in no bucket: bring its files home before the machine goes")
    # A run that is with another machine has nothing here to be taken off.
    elif stop.cause != "superseded" and (why := push_silence(run_dir, time.time())) is not None:
        say(f"watchdog: NO PUSH IS TAKING THIS STOP OFF THE MACHINE: {why}")
        say(
            "watchdog: start the push, then ask with `run-archive.ts release` if the machine may go"
        )
    say(f"watchdog: {RENT}")


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@dataclass(frozen=True)
class Saved:
    """What earlier starts of the run left in ``watch.json``."""

    used: float = 0.0
    judged: int = 0
    calibrated: bool = False
    missed: int = 0
    plateau: tuple[tuple[int, int], ...] = ()
    plateau_done: int = 0
    plateau_missed: int = 0
    stops: int = 0
    tries: Tries = Tries()
    last_fault: dict[str, Any] | None = None
    #: The last start ended because every generation it was asked for was played.
    finished: bool = False


def last_start(run_dir: Path) -> Started | None:
    """The last start of the run, if the state can say which it was."""
    try:
        return Started.read(_finite_json(watch_dir(run_dir) / WATCH))
    except UNREADABLE:
        return None


def _accepted_stops(run_dir: Path) -> int:
    """How many stops the owner has accepted: the records renamed to ``accepted-stop-<n>.json``."""
    found = {path.name: path for path in watch_dir(run_dir).glob("accepted-stop-*")}
    for number in range(1, len(found) + 1):
        record = _finite_json(found[f"accepted-stop-{number}.json"])
        # The second form is what a pull leaves for one that was accepted on another machine.
        if record.get("format") != "run-stop/1" and record.get("accepted") is not True:
            raise ValueError("not a stop record")
    return len(found)


def _count_open_stop(run_dir: Path) -> None:
    """Count a stop that is on disk but not in the state yet: its watchdog died between the two."""
    path = watch_dir(run_dir) / WATCH
    if not (watch_dir(run_dir) / STOP).exists():
        return
    with contextlib.suppress(*UNREADABLE):  # a state that cannot be read is refused anyway
        state = _finite_json(path)
        stops = _accepted_stops(run_dir) + 1
        if int(state["stops"]) < stops:
            layout.write_atomic(path, json.dumps(state | {"stops": stops}, sort_keys=True).encode())


def _first_watch(run_dir: Path, never_watched: bool) -> Saved:
    """A start without a state: only for a run that no watchdog has watched before."""
    left = [STOP, *(path.name for path in watch_dir(run_dir).glob("accepted-stop-*"))]
    noted = run_dir.with_name(f"{run_dir.name}.push") / "watched.json"
    if noted.exists() or any((watch_dir(run_dir) / name).exists() for name in left):
        raise PreflightError(["watch_state_lost"])
    if any((run_dir / "generations").glob("g*")) and not never_watched:
        raise PreflightError(["watch_state_missing"])
    return Saved()


def _saved(run_dir: Path, limits: RunLimits, *, never_watched: bool = False) -> Saved:
    """The state of earlier starts; the limits may not change meanwhile, and every stop but one that
    is still open must have been accepted."""
    path = watch_dir(run_dir) / WATCH
    if not path.exists():
        return _first_watch(run_dir, never_watched)
    try:
        state = _finite_json(path)
        if state["limits_hash"] != limits.hash:
            raise PreflightError(["limits_changed"])
        used, stops = float(state["used_seconds"]), int(state["stops"])
        accepted = _accepted_stops(run_dir)
        if accepted < stops and not (watch_dir(run_dir) / STOP).exists():
            raise PreflightError(["stop_not_accepted"])
        noted = run_dir.with_name(f"{run_dir.name}.push") / "watched.json"
        if noted.exists():
            known = _finite_json(noted)
            behind = used < float(known["used_seconds"]) - WATCHED_SLACK_SECONDS
            if behind or max(stops, accepted) < int(known["stops"]):
                raise PreflightError(["watch_state_lost"])
        return Saved(
            used,
            int(state["judged_generation"]),
            bool(state["calibrated"]),
            int(state["metrics_missed"]),
            tuple((int(g), int(score)) for g, score in state["plateau"]["results"]),
            int(state["plateau"]["done"]),
            int(state["plateau"]["missed"]),
            max(stops, accepted),
            # A state of before, or one a pull made, has neither.
            Tries(**{key: int(value) for key, value in state.get("tries", {}).items()}),
            state.get("last_fault"),
            state.get("exit_code") == 0,
        )
    except PreflightError:
        raise
    except UNREADABLE as exc:
        raise PreflightError(["watch_state_invalid"]) from exc


def held(lock: Path) -> bool:
    """Whether another process holds the lock file."""
    if not lock.exists():
        return False
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def _wait(holds: Callable[[], object], seconds: float) -> bool:
    """Whether ``holds`` stops holding within ``seconds``."""
    until = time.monotonic() + seconds
    while holds():
        if time.monotonic() >= until:
            return False
        time.sleep(LOCK_POLL_SECONDS)
    return True


def end_the_last(run_dir: Path, last: Started | None) -> bool:
    """Make sure that no earlier start of the run still goes on; whether one had to be ended.

    A run whose tether lives is ending by itself: wait for it. One that lost its watchdog and its
    tether is ended here, with a plateau match it left. Only processes that are surely the last
    start's are (:mod:`areneon_ml.loop.left_behind`): with anything else on the run, this start is
    refused.
    """

    def left() -> set[int]:
        return set() if last is None else last.groups()

    ended = False
    tethered = last is not None and last.tethered
    if left() and not (tethered and _wait(left, GRACE_SECONDS + POLL_SECONDS)):
        ended = True
        for number in (signal.SIGTERM, signal.SIGKILL):
            for group in left():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(group, number)
            if _wait(left, GRACE_SECONDS):
                break
    if last is not None and (other := last.unmarked() or named(last.pid, run_dir)):
        detail = f"process group {last.pid} still has: {', '.join(other)}"
        raise PreflightError(["run_in_progress"], detail)
    if left() or held(run_dir / ".lock"):
        raise PreflightError(["run_in_progress"], "a process still holds the run")
    return ended


@contextlib.contextmanager
def _only_watchdog(run_dir: Path) -> Iterator[None]:
    """Hold the watch directory: a second watchdog of the run is refused, not one that died."""
    with (watch_dir(run_dir) / LOCK).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PreflightError(["watchdog_running"]) from None
        yield


def _speaker(log: Path) -> Callable[[str], None]:
    """Say a line in the log and on the terminal, if there still is one."""

    def say(line: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line}\n")
        try:
            print(line, flush=True)
        except OSError:
            _drop_terminal()

    return say


def _drop_terminal() -> None:
    """Print to nowhere from now on: the terminal is gone, and the exit flushes stdout once more."""
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, sys.stdout.fileno())
    os.close(nowhere)


def _raise_exit(number: int, _frame: object) -> None:
    raise SystemExit(128 + number)


@contextlib.contextmanager
def _signals() -> Iterator[None]:
    """A dropped terminal does not end the watchdog, and SIGTERM ends it with its cleanup."""
    before = {
        signal.SIGHUP: signal.signal(signal.SIGHUP, signal.SIG_IGN),
        signal.SIGTERM: signal.signal(signal.SIGTERM, _raise_exit),
    }
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def _pause(seconds: float) -> None:
    time.sleep(seconds)


def _last_line(log: Path, start: int) -> str:
    """The last line the run wrote after ``start``."""
    with log.open("rb") as handle:
        handle.seek(max(start, log.stat().st_size - 8192))
        lines = handle.read().decode("utf-8", "replace").split("\n")
    return next((line.strip() for line in reversed(lines) if line.strip()), "it said nothing")


def _watched(  # noqa: PLR0913, PLR0917
    run_dir: Path,
    judge: Judge,
    plateau: Plateau,
    pruner: Pruner | None,
    saved: Saved,
    started: Sequence[str],
    env: Mapping[str, str],
    say: Callable[[str], None],
) -> tuple[int, Watch]:
    """Start the run and watch it to its end."""
    torch.set_num_threads(1)  # the collapse check runs beside the play
    judge.done, judge.calibrated, judge.missed = saved.judged, saved.calibrated, saved.missed
    lead = [sys.executable, "-I", tether.__file__, str(os.getpid())]
    mark = f"{os.getpid()}-{time.monotonic_ns()}"  # unique within a boot
    contradiction = str(watch_dir(run_dir) / CONTRADICTION)
    marked = {**env, tether.MARK: mark, CONTRADICTION_ENV: contradiction}
    plateau.environ = {**env, tether.MARK: match_mark(mark)}
    with (watch_dir(run_dir) / RUN_LOG).open("ab") as output:
        child = subprocess.Popen(
            [*lead, *started],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            env=marked,
            start_new_session=True,
        )
    say(f"watchdog: the run's output goes to {watch_dir(run_dir) / RUN_LOG}")
    last = Started.of(child.pid, mark)
    watch = Watch(judge, child, plateau, last, saved.used, saved.stops, pruner=pruner, say=say)
    watch.tries, watch.last_fault = saved.tries, saved.last_fault
    watch.go_on = go_on_words(env, run_dir, saved.stops)
    if (words := env.get(BUDGET)) is not None:
        watch.budget = json.loads(words)
    return watch.run(), watch


def _give_up(run_dir: Path, limits: RunLimits, stop: Stop, used: float) -> None:
    """Stop a run that is not playing."""
    write_stop(run_dir, limits, stop, stop.generation, used)
    _count_open_stop(run_dir)


#: In place of the last words of a run on the owner's teams, which could quote one.
KEPT_BACK = "its words are in the run's private directory only"


def _ended(watch: Watch, code: int, words: str) -> int | None:
    """What follows an end of the run command: the exit code, or None to start the run again."""
    if code == 0:  # finished: asking for it again, or for more generations, is no failed try
        watch.tries = replace(watch.tries, count=0)
        watch._save(code)
        watch.say(f"watchdog: the run has played all its generations; {RENT}")
    if code == CODE_USAGE:
        watch.say(f"watchdog: {RENT}")
    if code in (0, CODE_USAGE, EXIT_STOPPED):
        return code
    run_dir, tries = watch.judge.run_dir, watch.tries
    if watch.judge.limits.real_teams:
        words = KEPT_BACK
    where = f"generation {tries.committed + 1}"
    refused = code == CODE_REFUSED
    said = f"exit code {code}: {words[:FAULT_CHARS]}"
    which = f"try {tries.count} of {MAX_TRIES}" if tries.count else "after a new generation"
    if refused:
        watch.say(f"watchdog: THE RUN REFUSED TO GO ON in {where}: {said}")
    else:
        watch.say(f"watchdog: THE RUN FAILED in {where}, {which}: {said}")
    watch.last_fault = {
        "code": code,
        "generation": tries.committed + 1,
        "said": words[:FAULT_CHARS],
        "try": tries.count,
        "unix": int(time.time()),
    }
    again = not refused and tries.count < MAX_TRIES
    if again:
        watch.used += RETRY_SECONDS  # the pause is paid for as well
    watch._save(None if again else code)
    if again:
        watch.say(f"watchdog: starting it again in {RETRY_SECONDS:g} s")
        _pause(RETRY_SECONDS)
        return None
    stop = Stop("run_refused" if refused else "no_progress", tries.committed)
    _give_up(run_dir, watch.judge.limits, stop, watch.seconds())
    private = watch.judge.limits.real_teams
    say_stopped(run_dir, stop, watch.go_on, watch.say, private=private)
    return code if refused else EXIT_STOPPED


def _once(  # noqa: PLR0913, PLR0917
    run_dir: Path,
    args: argparse.Namespace,
    rest: Sequence[str],
    command: Sequence[str],
    env: Mapping[str, str],
    checked: Callable[[], tuple[RunLimits, Saved]],
    say: Callable[[str], None],
) -> int | None:
    """One start of the run; None when it is to be started again."""
    # First, and also when this start is refused: no run goes on unwatched.
    if end_the_last(run_dir, last_start(run_dir)):
        say("watchdog: ended a run that no watchdog was watching")
    _count_open_stop(run_dir)
    limits, saved = checked()
    judge = Judge(run_dir, limits)
    newest = judge.newest()
    if (wrong := contradicted(run_dir, newest)) is not None:  # its watchdog did not live to see it
        _give_up(run_dir, limits, wrong, saved.used)
        forget_mark(run_dir, wrong)
        again = go_on_words(env, run_dir, saved.stops)
        say_stopped(run_dir, wrong, again, say, private=limits.real_teams)
        return EXIT_STOPPED
    if saved.finished and newest >= args.generations:
        # A service starts with the machine. Nothing is to be played, so no record changes.
        say(f"watchdog: the run was finished before: nothing is started; {RENT}")
        return 0
    tries = saved.tries.next(newest, saved.stops)
    if tries.count > MAX_TRIES:
        say(f"watchdog: {MAX_TRIES} starts without a new generation: no other one")
        stop = Stop("no_progress", newest)
        _give_up(run_dir, limits, stop, saved.used)
        again = go_on_words(env, run_dir, saved.stops)
        say_stopped(run_dir, stop, again, say, private=limits.real_teams)
        return EXIT_STOPPED
    saved = replace(saved, tries=tries)
    named = ["--run-dir", str(run_dir), "--config", str(args.config)]
    started = [*command, "run", *named, "--generations", str(args.generations), *rest]
    plateau = Plateau(
        *(run_dir, limits, watch_dir(run_dir), [*command], rest, env),
        results=[*saved.plateau],
        done=saved.plateau_done,
        missed=saved.plateau_missed,
        teams=args.plateau_teams,
    )
    pruner = None
    if args.prune_keep is not None:
        pruner = Pruner(run_dir, args.prune_keep, aggregated_generations(args.config))
    log = watch_dir(run_dir) / RUN_LOG
    before = log.stat().st_size if log.exists() else 0
    code, watch = _watched(run_dir, judge, plateau, pruner, saved, started, env, say)
    return _ended(watch, code, _last_line(log, before))


def main(
    argv: Sequence[str] | None = None,
    *,
    repo: Path = REPO,
    environ: Mapping[str, str] | None = None,
    command: Sequence[str] = (sys.executable, "-m", "areneon_ml.loop"),
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m areneon_ml.loop.watchdog",
        description="Start a training run and stop it on its declared limits.",
        epilog="Every other option is passed to `python -m areneon_ml.loop run`.",
        allow_abbrev=False,
    )
    parser.add_argument("--limits", type=Path, required=True, help="the run-limits/1 file")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--generations", type=int, required=True)
    parser.add_argument(
        "--prune-keep",
        type=int,
        help="delete the bulk files of generations the bucket holds, but for the newest N",
    )
    parser.add_argument(
        "--plateau-teams",
        type=Path,
        help="the team dataset of the plateau match, which the limits file names by its hash",
    )
    parser.add_argument("--check-only", action="store_true", help="check the start and stop there")
    parser.add_argument(
        "--never-watched",
        action="store_true",
        help="the run has generations, and it was played without a watchdog until now",
    )
    parser.add_argument(
        "--allow-slow-native",
        action="store_true",
        help="start a run with a native engine without --native-profile and --native-wave: "
        "its games take much longer",
    )
    parser.add_argument(
        "--allow-no-memory-guard",
        action="store_true",
        help="start a run with --no-memory-guard: nothing then checks that it fits the memory",
    )
    given = list(sys.argv[1:] if argv is None else argv)
    args, rest = parser.parse_known_args(given)
    if args.prune_keep is not None and args.prune_keep < 1:
        parser.error("--prune-keep is at least 1: a resume needs the newest generation whole")
    run_dir = args.run_dir.resolve()
    env = os.environ if environ is None else environ

    def checked() -> tuple[RunLimits, Saved]:
        limits = read_limits(args.limits)
        saved = _saved(run_dir, limits, never_watched=args.never_watched)
        preflight(
            Start(
                limits=limits,
                config=args.config,
                generations=args.generations,
                argv=given,
                environ=env,
                repo=repo,
                head=_git(repo, "rev-parse", "HEAD"),
                dirty=_git(repo, "status", "--porcelain", "--untracked-files=no") != "",
                stopped=(watch_dir(run_dir) / STOP).exists(),
                slow_native=args.allow_slow_native,
                unguarded_memory=args.allow_no_memory_guard,
                plateau_teams=args.plateau_teams,
                run_dir=run_dir,
            )
        )
        return limits, saved

    try:
        if args.check_only:
            if held(watch_dir(run_dir) / LOCK):
                raise PreflightError(["watchdog_running"])
            print(f"watchdog: the run may start under limits {checked()[0].hash}")
            return 0
        if read_limits(args.limits).real_teams:
            os.umask(0o077)  # its logs and records are for the owner only
        watch_dir(run_dir).mkdir(parents=True, exist_ok=True)
        with _only_watchdog(run_dir):
            say = _speaker(watch_dir(run_dir) / LOG)

            with _signals():
                try:
                    while True:
                        code = _once(run_dir, args, rest, command, env, checked, say)
                        if code is not None:
                            return code
                except SystemExit:  # SIGTERM: somebody ended the run
                    say(f"watchdog: ended from outside; {RENT}")
                    raise
    except (PreflightError, PruneError) as exc:
        for line in str(exc).splitlines():
            print(f"watchdog: refused: {line}", file=sys.stderr)
        if not args.check_only:
            print(f"watchdog: {RENT}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
