"""The learner's update while the generation's last checks still run (``--train-beside-checks``).

The update starts once every game is played and its stream is read. Until the checks have passed its
result is in the learner's memory only: nothing is written, sealed or given to the inference
service. ``report`` hands it over when the committed games are the ones it was made from. In every
other case (a failed check, another attempt, too little memory, any error) the weights, the
optimiser and the random stream go back to what they were, and the caller trains as without this.
A voided attempt ends its update at once (``EarlyLoad.follow``), so that it does not run on beside
the games of the next one.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Sequence

import torch

from areneon_ml import phase_log
from areneon_ml.learner.data import Trajectory
from areneon_ml.learner.state import PackedState, pack_state, restore_state
from areneon_ml.learner.trainer import Learner, TrainReport


class TrainAheadError(RuntimeError):
    """The update was asked for twice."""


class TrainAhead:
    """One generation's update. ``begin`` starts it, ``report`` takes it, ``close`` undoes one that
    was not taken."""

    def __init__(self, learner: Learner, threads: int) -> None:
        self._learner = learner
        self._threads = threads
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._games: Sequence[Trajectory] | None = None
        self._before: PackedState | None = None
        self._report: TrainReport | None = None
        #: How long the update took.
        self.seconds = 0.0

    def begin(self, games: Sequence[Trajectory]) -> None:
        """Start the update on ``games`` in a thread and return."""
        if self._thread is not None:
            raise TrainAheadError("an update beside the checks starts once")
        self._games = games
        thread = threading.Thread(target=self._run, name="train-beside", daemon=True)
        thread.start()
        self._thread = thread  # only a started one: to whoever looks, it runs or has ended

    def _run(self) -> None:
        learner = self._learner
        began, cpu = time.monotonic_ns(), time.thread_time_ns()
        try:
            torch.set_num_threads(self._threads)  # as the thread that trains without this
            self._before = pack_state(learner)
            if learner.device.type == "cuda":  # pragma: no cover - needs a GPU
                torch.cuda.reset_peak_memory_stats(learner.device)
            learner.halt = self._halt
            assert self._games is not None
            self._report = learner.train(self._games)
        except Exception as error:
            # Only the class: the update after the checks says what is wrong, if it is still there.
            if not self._halt.is_set():
                name = type(error).__name__
                sys.stderr.write(f"training beside the checks ended: {name}\n")
                sys.stderr.flush()
        finally:
            learner.halt = None
        wall = time.monotonic_ns() - began
        self.seconds = wall / 1e9
        phase_log.record(
            "loop", "train_beside", (time.thread_time_ns() - cpu) // 1_000_000, wall // 1_000_000
        )

    def report(self, games: Sequence[Trajectory]) -> TrainReport | None:
        """The update's report if it was made from this very list; else None, with the learner as it
        was before. Call it only after every check has passed. Waits for an update under way."""
        if self._thread is not None and self._games is games:
            self._thread.join()
            if self._report is not None:
                self._before = None
                return self._report
        self.close()
        return None

    def close(self) -> None:
        """Undo an update that was not taken. Safe at any time, and twice."""
        self._halt.set()
        if self._thread is not None:
            self._thread.join()
        self._games = self._report = None
        before = self._before
        if before is None:
            return
        for optimiser in self._learner.optimisers.values():
            optimiser.zero_grad(set_to_none=True)
        if self._learner.device.type == "cuda":  # pragma: no cover - needs a GPU
            torch.cuda.empty_cache()  # the update's memory, before the state takes some again
        restore_state(self._learner, before.tensors, before.sidecar, before.hash)
        self._before = None  # only now: a restore that failed is tried again, or fails the run
