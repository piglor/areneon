"""Does a run still improve? Its newest pair against its own pair of some generations before.

Every ``plateau_every`` generations the watchdog plays that match with the loop's own ``progress``
command: the run's validation pairs (or, when the limits name them by their hash, those of a team
dataset of its own), both seats, in the training mode, one query at a time on the CPU
(so the same pair gives the same record again), at the lowest priority beside the run. When
``plateau_results`` results in a row are under ``plateau_score_ppm``, further generations no longer
pay. The records are ordinary progress records of the run, in ``<run-dir>.plateau/``, and each
look is logged there. A match that ends without a score that can be read is noted and counted; a
second one in a row stops the run, because its plateau stop would never come.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from areneon_ml.loop import tether
from areneon_ml.loop.run_limits import RunLimits
from areneon_ml.progress.eval_dataset import EvalDataset

OUTPUT = "plateau.json"
LOG = "watchdog.log"
#: Matches in a row without a score before the plateau counts as impossible to tell.
MISSED_MATCHES = 2
#: The options of the run command the evaluation takes over.
SHARED = ("--engine-data", "--worker-python", "--node")


class Child(Protocol):
    """The part of ``subprocess.Popen`` the watch uses."""

    pid: int

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...


def end_group(child: Child, grace: float, kill: Callable[[int, int], None] = os.killpg) -> None:
    """End a child that leads its process group: politely, then what is left of the group."""

    def send(sig: int) -> None:
        with contextlib.suppress(ProcessLookupError):  # nothing of the group is left
            kill(child.pid, sig)

    if child.poll() is None:
        send(signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(grace)
    send(signal.SIGKILL)
    child.wait()


def shared_options(run_options: Sequence[str]) -> list[str]:
    """The options of ``SHARED`` with their values, from the options of the run command."""
    found = []
    for at, word in enumerate(run_options):
        name, equals, _ = word.partition("=")
        if name in SHARED:
            found += [word] if equals else list(run_options[at : at + 2])
    return found


@dataclass
class Plateau:
    run_dir: Path
    limits: RunLimits
    #: The watch directory: the output of the evaluation goes there.
    folder: Path
    command: Sequence[str]
    run_options: Sequence[str]
    environ: Mapping[str, str]
    #: (generation, score in ppm), oldest first.
    results: list[tuple[int, int]] = field(default_factory=list)
    #: The last generation whose match has ended, and the matches in a row without a score.
    done: int = 0
    missed: int = 0
    notes: list[str] = field(default_factory=list)
    playing: tuple[int, Child] | None = None
    #: The last generation whose match was started.
    asked: int = 0
    kill: Callable[[int, int], None] = os.killpg
    #: Where the dataset is whose hash the limits name.
    teams: Path | None = None

    def __post_init__(self) -> None:
        self.asked = self.done

    def as_dict(self) -> dict[str, object]:
        return {"done": self.done, "missed": self.missed, "results": self.results}

    def step(self, judged: int) -> tuple[str, int] | None:
        """Start or finish a match; the cause and the generation of a stop, or None."""
        if self.playing is None:
            due = self.asked + self.limits.plateau_every
            if due <= judged:
                self.asked = due
                self.playing = (due, self._start(due))
            return None
        generation, child = self.playing
        code = child.poll()
        if code is None:
            return None
        end_group(child, 0.0, self.kill)  # whatever it left behind
        self.playing = None
        self.done = generation
        score = self._score(generation) if code == 0 else None
        if score is None:
            self.missed += 1
            self.notes.append(f"generation {generation}: its plateau match gave no score ({code})")
            return ("plateau_unchecked", generation) if self.missed >= MISSED_MATCHES else None
        self.missed = 0
        self.results.append((generation, score))
        self.notes.append(
            f"generation {generation}: scores {score / 10_000:.1f}% against generation"
            f" {generation - self.limits.plateau_every}"
        )
        last = self.results[-self.limits.plateau_results :]
        flat = all(result < self.limits.plateau_score_ppm for _, result in last)
        return (
            ("plateau", generation) if flat and len(last) == self.limits.plateau_results else None
        )

    @property
    def needed(self) -> int:
        """The oldest generation that must not change: the anchor of the match being played, or the
        next one a match evaluates. (An anchor may be pruned before its match, not during it.)"""
        every = self.limits.plateau_every
        return self.asked - every if self.playing else self.asked + every

    def _match(self, generation: int) -> str:
        return f"anchor-g{generation - self.limits.plateau_every}-sample"

    def _start(self, generation: int) -> Child:
        words = {
            "run-dir": self.run_dir,
            "generation": generation,
            "anchors": generation - self.limits.plateau_every,
            "anchor-games": self.limits.plateau_games,
            "games": 2,  # the least the command plays against each scripted baseline
            "record-games": 0,
            "progress-dir": self.run_dir.with_name(f"{self.run_dir.name}.plateau"),
        }
        options = [word for name, value in words.items() for word in (f"--{name}", str(value))]
        shared = shared_options(self.run_options)
        if self.teams is not None:
            own = EvalDataset(self.teams, str(self.limits.plateau_teams_hash))
            shared = [*own.node_args(), *shared]
        # Like the run, it ends when the watchdog is gone.
        lead = [sys.executable, "-I", tether.__file__, str(os.getpid())]
        with (self.folder / OUTPUT).open("wb") as output, (self.folder / LOG).open("ab") as log:
            return subprocess.Popen(
                [
                    *lead,
                    *("nice", "-n", "19"),
                    *self.command,
                    *("progress", "--allow-pruned"),
                    *options,
                    *shared,
                ],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=log,
                env=dict(self.environ),
                start_new_session=True,
            )

    def _score(self, generation: int) -> int | None:
        try:
            printed = json.loads((self.folder / OUTPUT).read_text(encoding="utf-8"))
            matches = printed["generations"][0]["matches"]
            wanted = self._match(generation)
            return next(int(m["score_ppm"]) for m in matches if m["match_id"] == wanted)
        except (ValueError, KeyError, IndexError, TypeError, StopIteration):
            return None

    def end(self) -> None:
        """Drop an evaluation still being played."""
        if self.playing is not None:
            end_group(self.playing[1], 10.0, self.kill)
            self.playing = None
