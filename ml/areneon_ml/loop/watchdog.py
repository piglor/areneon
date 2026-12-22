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
* ``calibration``: the declared generation took too long against the prediction;
* ``collapse``: a fresh run's network has collapsed (:mod:`..inspector.checkpoint_health`; a
  warm-started run is only noted), or ``collapse_unchecked``: the check could not be made;
* ``plateau``: the newest pair no longer beats its own pair of some generations before by enough,
  several times in a row (:mod:`areneon_ml.loop.plateau`, played beside the run on the CPU).

With ``--prune-keep N`` it also frees the disk of old generations' bulk files, never before the
results bucket holds them (:mod:`areneon_ml.loop.prune`).

A stop is SIGTERM to the child: the driver cleans up, and the generation in flight is dropped as
after any kill, so what is left is whole committed generations. But for pruning the run directory
is only read.
What the watchdog writes is beside it, in ``<run-dir>.watch/``: ``watch.json`` (time used, the
last generation judged) and, after a stop, ``stop.json`` (counts and the cause only). A run with a
stop record is not started again until its owner has moved the record away.

Exit codes: the run's own; 3 when the watchdog stopped it; 2 when it may not start.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.inspector.checkpoint_health import HealthError, Report, check_run
from areneon_ml.loop import layout
from areneon_ml.loop.health import MICRO, STREAK, Limits, stop_cause
from areneon_ml.loop.metrics import metrics_path
from areneon_ml.loop.plateau import Child, Plateau, end_group
from areneon_ml.loop.prune import PruneError, Pruner, confirmed_manifests
from areneon_ml.loop.run_limits import PreflightError, RunLimits, Start, preflight, read_limits

EXIT_REFUSED = 2
EXIT_STOPPED = 3
POLL_SECONDS = 15.0
#: The driver's own cleanup is bounded; past this the whole process group is killed.
GRACE_SECONDS = 120.0
WATCH = "watch.json"
STOP = "stop.json"


def watch_dir(run_dir: Path) -> Path:
    return run_dir.with_name(f"{run_dir.name}.watch")


@dataclass(frozen=True)
class Stop:
    cause: str
    generation: int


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
    notes: list[str] = field(default_factory=list)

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
            cause = self._cause(generation)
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
        found = Limits(limits.clip_ppm, limits.kl_ppm, limits.forfeit_ppm)
        cause = stop_cause(reports[0], reports[1:], [], "", found, judge_rows=False)
        if cause is not None:
            return cause
        summary = _finite_json(folder / "generation.json")
        if summary["forfeits"] * MICRO > limits.forfeit_ppm * len(summary["games"]):
            return "forfeits"
        if generation == limits.calibration_generation and self._slow(generation):
            return "calibration"
        return self._collapse(generation) if generation in limits.collapse_generations else None

    def _slow(self, generation: int) -> bool:
        path = metrics_path(self.run_dir, generation)
        if not path.exists():
            self.notes.append(f"generation {generation}: no metrics, so its time was not checked")
            return False
        took = sum(_finite_json(path)["phase_ms"].values())
        return bool(took > self.limits.calibration_seconds * self.limits.calibration_permille)

    def _collapse(self, generation: int) -> str | None:
        try:
            report = self.check(self.run_dir, generation)
        except HealthError as exc:
            self.notes.append(f"generation {generation}: {exc}")
            return "collapse_unchecked"
        self.notes.extend(report.text().splitlines())
        return "collapse" if report.exit_code else None


def unpushed_generations(run_dir: Path, newest: int) -> int:
    """How many of the generations 0 to ``newest`` the results push has not confirmed.

    The push keeps ``<run-dir>.push/state.json``; without it nothing is confirmed.
    """
    try:
        return newest + 1 - len(confirmed_manifests(run_dir))
    except PruneError:
        return newest + 1  # a state that says nothing sure confirms nothing


def disk_used_permille(path: Path) -> int:
    usage = shutil.disk_usage(path)
    return (usage.total - usage.free) * 1000 // usage.total


@dataclass
class Watch:
    """One start of the run command under its limits."""

    judge: Judge
    child: Child
    plateau: Plateau
    #: Seconds earlier starts used.
    used: float = 0.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    disk: Callable[[Path], int] = disk_used_permille
    kill: Callable[[int, int], None] = os.killpg
    pruner: Pruner | None = None
    say: Callable[[str], None] = print

    def __post_init__(self) -> None:
        self.started = self.clock()

    def seconds(self) -> float:
        return self.used + self.clock() - self.started

    def _save(self) -> None:
        state = {
            "judged_generation": self.judge.done,
            "limits_hash": self.judge.limits.hash,
            "plateau": self.plateau.results,
            "used_seconds": int(self.seconds()),
        }
        layout.write_atomic(
            watch_dir(self.judge.run_dir) / WATCH, json.dumps(state, sort_keys=True).encode()
        )

    def _find(self) -> Stop | None:
        limits, judge = self.judge.limits, self.judge
        if self.seconds() >= limits.max_hours * 3600:
            return Stop("max_hours", judge.newest())
        if self.disk(judge.run_dir.parent) >= limits.disk_used_permille:
            return Stop("disk", judge.newest())
        newest = judge.newest()
        if newest and unpushed_generations(judge.run_dir, newest) > limits.max_unpushed_generations:
            return Stop("backlog", newest)
        before = judge.done
        stop = judge.judge()
        if judge.done != before:
            hours = self.seconds() / 3600
            self.say(f"watchdog: generation {judge.done} judged, {hours:.1f} h used")
        if stop is None and (flat := self.plateau.step(judge.done)) is not None:
            stop = Stop("plateau", flat)
        for note in (*judge.notes, *self.plateau.notes):
            self.say(f"watchdog: {note}")
        judge.notes.clear()
        self.plateau.notes.clear()
        if stop is None and self.pruner is not None:
            # A generation not judged yet, or that a plateau match reads, stays whole.
            try:
                freed = self.pruner.step(newest, min(judge.done + 1, self.plateau.needed))
            except PruneError as exc:
                self.say(f"watchdog: pruning is over: {exc}")
                self.pruner, freed = None, 0
            if freed and self.pruner is not None:
                self.say(f"watchdog: pruned to generation {self.pruner.next - 1}, {freed} bytes")
        return stop

    def run(self) -> int:
        """Watch until the child ends or a limit is reached; returns the exit code."""
        try:
            while True:
                code = self.child.poll()
                stop = self._find()  # once more after the child ended: its last generation
                self._save()
                if stop is not None:
                    self._end(stop)
                    return EXIT_STOPPED
                if code is not None:
                    return code
                self.sleep(POLL_SECONDS)
        finally:
            self._reap()

    def _end(self, stop: Stop) -> None:
        self._reap()
        record = {
            "cause": stop.cause,
            "committed_generations": self.judge.newest(),
            "format": "run-stop/1",
            "generation": stop.generation,
            "limits_hash": self.judge.limits.hash,
            "used_seconds": int(self.seconds()),
        }
        layout.write_atomic(
            watch_dir(self.judge.run_dir) / STOP, json.dumps(record, sort_keys=True).encode()
        )
        self.say(f"watchdog: stopped the run at generation {stop.generation}: {stop.cause}")

    def _reap(self) -> None:
        """End the child and an evaluation, each with everything it started."""
        self.plateau.end()
        end_group(self.child, GRACE_SECONDS, self.kill)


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
    plateau: tuple[tuple[int, int], ...] = ()


def _saved(run_dir: Path, limits: RunLimits) -> Saved:
    """The state of earlier starts; the limits may not change meanwhile."""
    path = watch_dir(run_dir) / WATCH
    if not path.exists():
        return Saved()
    state = _finite_json(path)
    if state["limits_hash"] != limits.hash:
        raise PreflightError(["limits_changed"])
    return Saved(
        float(state["used_seconds"]),
        int(state["judged_generation"]),
        tuple((int(g), int(score)) for g, score in state["plateau"]),
    )


def _raise_exit(number: int, _frame: object) -> None:
    raise SystemExit(128 + number)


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
    parser.add_argument("--check-only", action="store_true", help="check the start and stop there")
    given = list(sys.argv[1:] if argv is None else argv)
    args, rest = parser.parse_known_args(given)
    if args.prune_keep is not None and args.prune_keep < 1:
        parser.error("--prune-keep is at least 1: a resume needs the newest generation whole")
    run_dir = args.run_dir.resolve()
    env = os.environ if environ is None else environ
    try:
        limits = read_limits(args.limits)
        saved = _saved(run_dir, limits)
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
            )
        )
    except PreflightError as exc:
        for line in str(exc).splitlines():
            print(f"watchdog: refused: {line}", file=sys.stderr)
        return EXIT_REFUSED
    if args.check_only:
        print(f"watchdog: the run may start under limits {limits.hash}")
        return 0
    torch.set_num_threads(1)  # the collapse check runs beside the play
    watch_dir(run_dir).mkdir(parents=True, exist_ok=True)
    named = ["--run-dir", str(run_dir), "--config", str(args.config)]
    child = subprocess.Popen(
        [*command, "run", *named, "--generations", str(args.generations), *rest],
        env=dict(env),
        start_new_session=True,
    )
    previous = signal.signal(signal.SIGTERM, _raise_exit)
    try:
        plateau = Plateau(
            run_dir, limits, watch_dir(run_dir), [*command], rest, env, results=[*saved.plateau]
        )
        judge = Judge(run_dir, limits, done=saved.judged)
        pruner = None if args.prune_keep is None else Pruner(run_dir, args.prune_keep)
        return Watch(judge, child, plateau, saved.used, pruner=pruner).run()
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
