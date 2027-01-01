"""An operational memory guard for a generation's play phase (#1394).

``--game-processes S`` starts ``S`` Node processes, each with ``--policy-workers K`` torch workers
(for a population run, per member that plays in its slice). At 9 processes a 4-member population
generation was OOM-killed on a 23 GB machine. Before play the driver compares what the request
needs with what the machine has and refuses, with a fixed message that names the largest ``S``
that fits. It never lowers ``S`` itself: the operator chooses. Nothing here is in a run config or
a hash, and nothing it reads or decides reaches a generation's files.

The estimate per game process is learned from the newest ``metrics/g*.json`` that reports both
``peak_rss_bytes.game_process`` and ``peak_rss_bytes.policy_worker`` (the largest of each, so it
is conservative), else the documented default (docs/training-run.md, sizing a run to a machine).

A run that plays with CUDA policy workers (``generation.inference.device: cuda``, ADR-030 step 4)
has a much larger worker: it holds the CUDA context and libraries in host memory as well. Its
default is the measured one below, and it learns only from generations whose workers ran their
passes on the device (``inference_device.device_batches > 0``): the peak of a rolled-back or
fallen-back generation is a CPU worker's and would understate the next CUDA one.

The estimates are for the first round of a play session. In a later one the session, the learner
and what they keep are in memory already, and the estimates would count a part of it again. So
from then on the guard compares with what the rounds before took on this machine
(``RoundMemory``).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GIB = 1 << 30
#: Without a measurement: a Node game process (0.6 GB with ``--node-heap-mb 640``) ...
DEFAULT_GAME_PROCESS_BYTES = 6 * GIB // 10
#: ... plus 0.43 GB for each policy worker it starts.
DEFAULT_POLICY_WORKER_BYTES = 43 * GIB // 100
#: A CUDA policy worker (``generation.inference.device: cuda``), which holds a CUDA context and the
#: CUDA libraries in host memory: 1.6 GB each. Measured at the real network size (#1502; the model
#: of ``config/training/public-gpu16.json``, 256 wide, 6 layers; the worker CLI, ``env -i``, the
#: ``ml/gpu-env`` Python, torch 2.14.1+cu130): a peak resident set (VmHWM) of 1,452 to 1,474 MiB
#: over seven runs of 15 to 132 queries in batches of 1 to 8 (449 MiB for the CPU worker on the
#: same checkpoints, 3.3 times less), so this is the measured peak plus 11 percent. It is ground
#: for a first generation only: later ones learn the peak (``_learned_peaks``).
DEFAULT_GPU_POLICY_WORKER_BYTES = 8 * GIB // 5
#: Kept free for the driver, its learner and the load phase (observed driver RSS: 3.2 to 3.6 GB).
DRIVER_RESERVE_BYTES = 4 * GIB
#: The run's inference service and each of its game workers. ESTIMATES, not measurements, and high
#: on purpose: the service holds a CUDA context like a CUDA policy worker (1.6 GB), two copies of
#: each network while it reloads and its replay buffers; a worker holds the engine's tables and its
#: game slots. A machine that is refused for them can pass ``--no-memory-guard``.
SERVICE_BYTES = 4 * GIB
SERVICE_WORKER_BYTES = 1 * GIB
#: What a game worker takes more with all its games in flight (``--all-games-at-once``): each game
#: has the rows and the candidates of two decisions in the row buffers, and its battle. Computed for
#: the largest encoder: 384 games, not 192, write 0.12 GB of them, not 0.06, when all
#: are at the Team Preview, and the battles are small beside that. An estimate, high on purpose.
ALL_GAMES_BYTES = GIB // 4
#: What a second call on its way takes in the service (``--calls-ahead``): for each graph that is
#: used, two batches and two answers in memory the GPU reads by itself. Computed: at most 0.8 GB
#: with 512 rows a graph, and less with 128.
CALLS_AHEAD_BYTES = 1 * GIB
#: What each writer of finished native games has beside it: a thread that rebuilds the opponent
#: sheet blocks, and a process that audits the tensors. Seen once each on one machine, so estimates.
SHEET_THREAD_BYTES = GIB // 2
AUDIT_PROCESS_BYTES = GIB // 4
#: A thread that replays the shadow check's games (``--check-processes``), with its own copy of the
#: pinned engine and a native battle server. An estimate: such threads took 0.2 to 0.35 GiB each on
#: a laptop, and the server 0.04 GiB.
REPLAY_THREAD_BYTES = GIB // 2
#: A thread that compares damage rows after the games (``--check-processes``, a pair that reads
#: them): its own copy of the pinned engine and of the run's feature set. An estimate: such a
#: thread took 0.19 GiB on a laptop before its first game. On a machine with 48 processors the
#: whole play process, with 8 of them, 12 writer threads and 6 replay threads, took at most 6.8 GB.
ROWS_THREAD_BYTES = GIB // 4
#: A thread that writes finished native games (``--writer-threads``): its own copy of the pinned
#: engine and of the run's feature set. Such a thread took about 0.2 GiB on a PC; see above for a
#: larger machine.
WRITER_THREAD_BYTES = GIB // 4
#: A worker of ``--early-load-workers`` beside the results it holds. 24 workers and their results
#: were seen to take 19 to 22 GB on one machine, with a limit of 4 GB for the results.
EARLY_WORKER_BYTES = 3 * GIB // 4
MEMINFO = Path("/proc/meminfo")
#: What the second round of a session takes beyond the first one's fall without what that left in
#: memory: 4.7 to 9.9 GB in eight runs on a machine with 48 processors. The reserve covers the rest.
LATER_ROUNDS_BYTES = 6 * GIB
#: How often the free memory is read while a round runs.
LOOK_SECONDS = 0.5


class MemoryGuardError(RuntimeError):
    """The requested game processes do not fit the memory available."""


@dataclass(frozen=True)
class NativePlay:
    """What the coming play of a native generation starts beside its game processes. What a
    running session holds already is in what the machine no longer has available."""

    #: The game workers of an inference service, or None: no service is started.
    service_workers: int | None = None
    sheet_threads: int = 0
    audit_processes: int = 0
    #: The workers of ``--early-load-workers`` and, in MB, the limit of what they hold.
    early_load_workers: int = 0
    early_load_mb: int = 0
    #: The play units (``--native-units``): each has the service, threads and audit processes
    #: above for itself, and is a game process with this many policy workers. The process stays
    #: with the session (``units_up``); its policy workers are new ones in every generation.
    units: int = 1
    unit_policy_workers: int = 0
    units_up: bool = False
    #: The parts of each check after the games (``--check-processes``); 1: no more processes.
    check_processes: int = 1
    #: The threads that compute a sample of the damage rows again after the games.
    rows_threads: int = 0
    #: The threads that write finished native games (``--writer-threads``).
    writer_threads: int = 0
    #: ``--all-games-at-once`` and ``--calls-ahead`` above 1, for the service that is started.
    all_games: bool = False
    calls_ahead: bool = False
    #: 2 with ``--next-round-early``: the games of a round are played beside the checks of the one
    #: before. Then ``unit_policy_workers`` is set also for one play unit.
    rounds: int = 1

    @property
    def parts(self) -> dict[str, int]:
        """The estimated bytes of each part that is started, by its name in a message."""
        found = self._of_a_unit
        if self.units > 1:
            found = {
                f"{self.units} times {name}": size * self.units for name, size in found.items()
            }
            workers = DEFAULT_POLICY_WORKER_BYTES * self.unit_policy_workers
            found[f"{self.units} times {self.unit_policy_workers} policy workers"] = (
                self.units * workers
            )
            if not self.units_up:
                found[f"{self.units} play units"] = self.units * DEFAULT_GAME_PROCESS_BYTES
        if self.check_processes > 1:
            # One batch-1 worker scores the sample in any run: only the others are more.
            found[f"the {self.check_processes} parts of the checks after the games"] = (
                REPLAY_THREAD_BYTES * self.check_processes
                + DEFAULT_POLICY_WORKER_BYTES * (self.check_processes - 1)
            )
        if self.rows_threads > 0:
            found[f"{self.rows_threads} threads that check the damage rows"] = (
                ROWS_THREAD_BYTES * self.rows_threads
            )
        if self.writer_threads > 0:
            found[f"{self.writer_threads} threads that write native games"] = (
                WRITER_THREAD_BYTES * self.writer_threads
            )
        if self.rounds > 1:
            # All of a round's own parts, though they are not all busy at the same time. An
            # estimate, high on purpose: two rounds at once have not been measured.
            # The service and the sheet threads are the session's.
            shared = found.get(self._service_name, 0) + found.get(self._sheet_name, 0)
            found["the round that is played at the same time"] = (
                sum(found.values())
                - shared
                + DEFAULT_POLICY_WORKER_BYTES * self.unit_policy_workers
            )
        if self.early_load_workers > 0:
            # Each round has workers of its own, and its results stay until it is trained on.
            size = EARLY_WORKER_BYTES * self.early_load_workers + (self.early_load_mb << 20)
            times = "" if self.rounds == 1 else f"{self.rounds} times "
            found[f"{times}{self.early_load_workers} early load workers and what they hold"] = (
                self.rounds * size
            )
        return found

    @property
    def _service_name(self) -> str:
        return f"the inference service and its {self.service_workers} game workers"

    @property
    def _sheet_name(self) -> str:
        return f"{self.sheet_threads} opponent sheet threads"

    @property
    def _of_a_unit(self) -> dict[str, int]:
        found = {}
        if self.service_workers is not None:
            found[self._service_name] = (
                SERVICE_BYTES
                + CALLS_AHEAD_BYTES * self.calls_ahead
                + (SERVICE_WORKER_BYTES + ALL_GAMES_BYTES * self.all_games) * self.service_workers
            )
        if self.sheet_threads > 0:
            found[self._sheet_name] = SHEET_THREAD_BYTES * self.sheet_threads
        if self.audit_processes > 0:
            found[f"{self.audit_processes} audit processes"] = (
                AUDIT_PROCESS_BYTES * self.audit_processes
            )
        return found


@dataclass(frozen=True)
class Estimate:
    per_process_bytes: int
    learned: bool


def available_bytes(meminfo: Path = MEMINFO) -> int | None:
    """``MemAvailable`` in bytes (swap is not counted: a run that swaps misses its latency budgets
    and the OOM killer came at ~18 GB plus swap); ``None`` where ``meminfo`` cannot be read."""
    try:
        text = meminfo.read_text(encoding="ascii")
    except (OSError, ValueError):
        return None
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if name == "MemAvailable" and parts and parts[0].isdigit():
            return int(parts[0]) * 1024
    return None


class RoundMemory:
    """What the rounds of a run took of the machine's memory: in each round, the deepest fall of
    the free memory from any earlier high. So a fall counts in full although another program gave
    memory back before it.

    ``begins`` is called when a round begins and ends the one before. Rounds count together while
    they start the same things (``shape``). The first of them may have started more, which is still
    in memory when the second begins: that part is taken off, ``LATER_ROUNDS_BYTES`` are added, and
    it counts only until another one is measured. A thread reads the free memory in between
    (``watch``); it holds no lock, so a process that is forked meanwhile has nothing to wait for.
    """

    NAME = "areneon-round-memory"

    def __init__(self, free: Callable[[], int | None], every_s: float = LOOK_SECONDS) -> None:
        self._free, self._every_s = free, every_s
        self._shape: Hashable = None
        self._taken: list[int] = []
        self._high = self._fall = self._first = 0
        self._ended = threading.Event()
        self._thread: threading.Thread | None = None

    def begins(self, shape: Hashable, available: int) -> None:
        fall, self._fall, self._high = self._fall, 0, available
        if shape != self._shape:
            self._shape, self._taken, self._first = shape, [], available
        elif fall > 0:
            self._taken.append(fall)

    def look(self) -> None:
        free = self._free()
        if free is not None:
            self._high = max(self._high, free)
            self._fall = max(self._fall, self._high - free)

    def measured(self, shape: Hashable, available: int) -> int | None:
        """What a round of this shape takes that begins with ``available`` bytes free, by the
        rounds before it, the one that just ran included; None: none was measured."""
        taken = [*self._taken, self._fall] if self._fall > 0 else self._taken
        if shape != self._shape or not taken:
            return None
        if len(taken) > 1:
            return max(taken[1:])
        held = max(0, self._first - available)
        # Another program may hold a part of that, so at least half of the fall counts: a second
        # round took 0.58 to 0.79 of the first one's in the runs above.
        return min(taken[0], max(taken[0] // 2, taken[0] - held + LATER_ROUNDS_BYTES))

    def watch(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._watch, name=self.NAME, daemon=True)
            self._thread.start()

    def _watch(self) -> None:
        while not self._ended.wait(self._every_s):
            self.look()

    def end(self) -> None:
        self._ended.set()
        if self._thread is not None:
            self._thread.join()


def _ran_on_the_device(record: dict[str, Any]) -> bool:
    """Whether the generation's play workers ran passes on the GPU (a CUDA worker's peak)."""
    counts = record.get("inference_device")
    if not isinstance(counts, dict):
        return False
    batches = counts.get("device_batches")
    return isinstance(batches, int) and not isinstance(batches, bool) and batches > 0


def _learned_peaks(metrics_dir: Path, gpu_workers: bool = False) -> tuple[int, int] | None:
    """The (game process, policy worker) peaks of the newest metrics file that has both.

    For a run with CUDA workers only a file of a generation that ran on the device counts.
    """
    for path in sorted(metrics_dir.glob("g*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if gpu_workers and not (isinstance(record, dict) and _ran_on_the_device(record)):
            continue
        peaks = record.get("peak_rss_bytes") if isinstance(record, dict) else None
        if not isinstance(peaks, dict):
            continue
        game, worker = peaks.get("game_process"), peaks.get("policy_worker")
        if (
            isinstance(game, int)
            and isinstance(worker, int)
            and not isinstance(game, bool)
            and not isinstance(worker, bool)
            and game > 0
            and worker > 0
        ):
            return game, worker
    return None


def estimate(
    metrics_dir: Path,
    policy_workers: int,
    members: int,
    game_processes: int = 1,
    gpu_workers: bool = False,
) -> Estimate:
    """Bytes one game process needs: itself plus ``policy_workers`` workers per member.

    With no measurement every member counts (the default, conservative; ``gpu_workers`` says the
    workers are CUDA ones, which are larger). With learned peaks a process plays a consecutive run
    of the member-ordered plan (``populationShards``), so it needs the workers of
    ``min(members, 1 + ceil(members / S))`` members only.
    """
    peaks = _learned_peaks(metrics_dir, gpu_workers)
    if peaks is None:
        game = DEFAULT_GAME_PROCESS_BYTES
        worker = DEFAULT_GPU_POLICY_WORKER_BYTES if gpu_workers else DEFAULT_POLICY_WORKER_BYTES
        effective = members
    else:
        (game, worker) = peaks
        effective = min(members, 1 + -(-members // max(1, game_processes)))
    return Estimate(game + worker * policy_workers * effective, peaks is not None)


def largest_fit(available: int, per_process: int, beside: int = 0) -> int:
    return max(0, (available - DRIVER_RESERVE_BYTES - beside) // per_process)


def check(  # noqa: PLR0913
    *,
    game_processes: int,
    policy_workers: int,
    members: int,
    metrics_dir: Path,
    meminfo: Path = MEMINFO,
    gpu_workers: bool = False,
    native: NativePlay | None = None,
    measured: int | None = None,
) -> None:
    """Raise :class:`MemoryGuardError` when ``game_processes`` do not fit; else return.

    ``native``: what a natively played generation starts beside the game processes. ``measured``:
    what the rounds before took of this machine's memory; it is compared in place of the
    estimates."""
    available = available_bytes(meminfo)
    if available is None:
        return  # no /proc/meminfo (not Linux): nothing to compare with
    if measured is not None:
        if measured + DRIVER_RESERVE_BYTES <= available:
            return
        raise MemoryGuardError(
            f"memory guard: the rounds before took up to {measured >> 20} MB, which does not fit "
            f"{available >> 20} MB available (MemAvailable, less {DRIVER_RESERVE_BYTES >> 20} MB "
            f"kept free): start less beside the games, or pass --no-memory-guard"
        )
    found = estimate(metrics_dir, policy_workers, members, game_processes, gpu_workers)
    parts = {} if native is None else native.parts
    fit = largest_fit(available, found.per_process_bytes, sum(parts.values()))
    if game_processes <= fit:
        return
    source = "measured in the last generation" if found.learned else "default"
    kind = "CUDA policy workers" if gpu_workers else "policy workers"
    beside = "".join(
        f" and an estimated {size >> 20} MB for {name}" for name, size in parts.items()
    )
    raise MemoryGuardError(
        f"memory guard: {game_processes} game processes x {found.per_process_bytes >> 20} MB "
        f"({source}; {policy_workers} {kind} x {members} members each) do not fit "
        f"{available >> 20} MB available (MemAvailable, less "
        f"{DRIVER_RESERVE_BYTES >> 20} MB for the driver{beside}): the largest "
        f"--game-processes that fits is {fit}; lower it, or pass --no-memory-guard"
    )
