"""A generation's A1 play (ADR-010 §1): a seam, and the Node process behind it.

``GenerationPlayer`` is what the driver needs of the simulator side: the version
manifest of the format, and one generation played into a directory (Episodes,
the loader's TrainingSet and stream, the plan and the per-game summary). The
real one runs ``packages/showdown-bridge/scripts/play-generation.ts``, which
starts the policy worker on CPU torch from the shipped closure and uses the
pinned engine; tests give the driver a fake one. A run whose config says
``generation.inference.device`` (ADR-030 step 4) starts its play workers from the
unshipped ``ml/gpu-env`` Python instead (``inference_worker_python``), or on their
CPU path under the rollback flag (``inference_cpu``), and the workers' device counts
come back through a scratch directory.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from areneon_ml.device import GPU_DEVICE
from areneon_ml.loop import memory_guard as guard
from areneon_ml.loop.native_run import SUMMARY_DIR, NativeRequest
from areneon_ml.loop.native_service import (
    PlayFiles,
    features_file,
    native_environment,
    native_flags,
    service_command,
    sheet_flags,
)
from areneon_ml.node_flags import NODE_FLAGS

if TYPE_CHECKING:  # play_session imports this module; it is imported where it is used
    from areneon_ml.loop.play_session import PlaySession, SessionGeneration


#: The sheet belief of the run's inference service, in the run's ``native/``.
SHEET_CONFIG = "sheet-config.json"
#: The damage rows of the run's inference service, in ``<run-dir>.play/``.
FEATURES_CONFIG = "features-config.json"


class PlayError(RuntimeError):
    """The simulator side failed; its message holds the end of its stderr."""


@dataclass(frozen=True)
class PlayRequest:
    generation: int
    policy_id: str
    preview: str
    battle: str
    out_dir: Path
    #: A natively played generation (N7 S7f): absent for every other run, whose command line is
    #: the one it always was.
    native: NativeRequest | None = None


class GenerationPlayer(Protocol):
    def manifest(self, format_id: str) -> dict[str, Any]: ...

    def play(self, request: PlayRequest) -> None: ...


@dataclass(frozen=True)
class MemberPair:
    """One learning member's frozen pair, as the population play script takes it."""

    member: str
    policy_id: str
    preview: str
    battle: str


@dataclass(frozen=True)
class PopulationPlayRequest:
    """One population generation to play: every member's frozen pair, in member order."""

    generation: int
    members: tuple[MemberPair, ...]
    out_dir: Path
    #: The committed ``past-pool.json`` of the generation before (a run with a past-pool share).
    past_pool: Path | None = None


@dataclass(frozen=True)
class PopulationCalibrationRequest:
    """The generation-0 anchor calibration to play into ``out_dir`` (ADR-021 section 4)."""

    out_dir: Path


class PopulationPlayer(Protocol):
    """The simulator side of a population run (ADR-021 slice 4): one call plays every member."""

    def manifest(self, format_id: str) -> dict[str, Any]: ...

    def calibrate_population(self, request: PopulationCalibrationRequest) -> None: ...

    def play_population(self, request: PopulationPlayRequest) -> None: ...


_STDERR_TAIL = 2000

#: How long a play session may take to print its first line when no limit is given.
START_WAIT_S = 600.0


class SessionSlot:
    """Where a ``NodePlayer`` keeps its run's play session and the native shape it started for."""

    def __init__(self) -> None:
        self.session: PlaySession | None = None
        self.shape: tuple[bool, tuple[str, ...]] | None = None
        #: What the session's rounds took of the machine's memory (the memory guard's).
        self.memory: guard.RoundMemory | None = None


def _session_request(request: PlayRequest) -> SessionGeneration:
    from areneon_ml.loop.play_session import SessionGeneration  # noqa: PLC0415 (import cycle)

    native = request.native
    return SessionGeneration(
        request.generation,
        request.preview,
        request.battle,
        request.policy_id,
        str(request.out_dir),
        None if native is None else str(native.state_path),
        None if native is None else str(native.summary_path),
        None if native is None else native.routed_policy_id,
    )


@dataclass(frozen=True)
class NodePlayer:
    """Runs the TS scripts of ``packages/showdown-bridge`` as child processes."""

    repo: Path
    node: str
    worker_python: str
    run_dir: Path
    config_path: Path
    engine_data: Path
    encoder_version: str
    #: The play script, relative to the repository. A run that names a team dataset
    #: needs the script of ``packages/team-dataset``, which sees both the bridge and
    #: the dataset reader.
    play_script: str = "packages/showdown-bridge/scripts/play-generation.ts"
    #: How many policy worker processes serve a generation's games (#957). Operational only:
    #: it is not in the run config, and the generation's files do not depend on it.
    policy_workers: int = 1
    #: How many Node game processes share a generation's games (#957), each with its own
    #: ``policy_workers``. Operational too.
    game_processes: int = 1
    #: Caps each Node game process's old-space heap (``--max-old-space-size``, in MB), which
    #: makes V8 collect garbage before the process grows: a game process that loads a 20,000
    #: team pool peaks at about 860 MB without it and about 590 MB with 640 (#1069). Operational:
    #: the generation's files do not depend on it. ``None`` leaves Node's default.
    node_heap_mb: int | None = None
    #: What every Node process of the run is started with, before the script. Operational.
    node_flags: tuple[str, ...] = NODE_FLAGS
    #: Bound on policy-worker start-ups in flight across all game processes
    #: (``--max-concurrent-starts``, #1394); ``None`` leaves the play script's own default (2).
    #: Operational: the generation's files do not depend on it.
    max_concurrent_starts: int | None = None
    #: Refuse a play phase whose game processes do not fit the memory available (#1394).
    #: Operational; ``--no-memory-guard`` turns it off.
    memory_guard: bool = True
    #: What the driver's early load workers may take beside a native play, for the memory guard.
    early_load_workers: int = 0
    early_load_mb: int = 0
    #: Where the guard reads the memory available; a test points it at a fake file.
    meminfo: Path = guard.MEMINFO
    #: Ask the play script to time its phases, its processes and its workers (ADR-028 section 1,
    #: #1191). Operational: the generation's files do not depend on it, and the timings come
    #: back as one more output line, never into a file the manifest hashes.
    profile: bool = False
    #: Advance the games of a wave in lockstep, answering their feature builds through one
    #: batched mechanics call and issuing their policy queries together (ADR-030 step 1,
    #: #1455). Operational: every file the generation writes is the same with it and without it.
    batch_seam: bool = False
    #: The wall-clock limit of one ``play`` call, in seconds (#1100). Past it the driver kills
    #: the Node process tree (the game processes and the policy workers with it) and the
    #: generation fails with a ``PlayError``: nothing is committed. Operational: the
    #: generation's files do not depend on it. ``None`` sets no limit.
    generation_timeout_s: float | None = None
    #: The peak resident set (bytes) of the largest game process and of the largest policy
    #: worker of the last ``play`` call, as the play script reported them; empty when it did not.
    #: Diagnostics for the run-metrics record, never an input to a generation.
    resource_usage: dict[str, int] = field(default_factory=dict, compare=False)
    #: The profile of the last ``play`` call when ``profile`` is set and the script reported
    #: one: its ``profile`` line, validated later as part of the run-metrics record.
    last_profile: dict[str, Any] = field(default_factory=dict, compare=False)
    #: The ``inference_divergence`` line of the last ``play`` call (a run whose config says
    #: ``generation.inference``): validated later as part of the run-metrics record.
    last_divergence: dict[str, Any] = field(default_factory=dict, compare=False)
    #: The ``sheet_cost`` line of the last ``play`` call (a pair that reads the opponent sheet).
    last_sheet_cost: dict[str, int] = field(default_factory=dict, compare=False)
    #: The run's config says ``generation.inference.device`` (ADR-030 step 4, #1458): the play
    #: workers answer on the GPU, and their device counts are read back after each ``play`` call.
    gpu_inference: bool = False
    #: The Python of the unshipped ``ml/gpu-env`` environment (CUDA torch) the play workers of a
    #: GPU-inference run start from; the batch-1 control worker stays on ``worker_python``.
    inference_worker_python: str | None = None
    #: The rollback flag: a GPU-inference run's play workers start on their CPU path (the stated
    #: setting and the policy id are unchanged; counted in run metrics). Operational.
    inference_cpu: bool = False
    #: The summed device counts of the last ``play`` call's workers (``read_inference_stats``),
    #: validated later as part of the run-metrics record; empty when there are none.
    last_inference_device: dict[str, Any] = field(default_factory=dict, compare=False)
    #: Play every generation of the run in one Node process (``play-generation.ts --session``,
    #: ``loop.play_session``) instead of one process per generation. The generation's files are
    #: the same bytes either way. A GPU-inference run keeps the process per generation (its
    #: workers' device counts are read from a scratch directory made for each ``play`` call).
    #: Operational: no config, hash or file byte depends on it.
    session: bool = False
    #: A session may be sent the next generation while one plays (``send``, ``receive``): its games
    #: then start when the last game of that one is written. Operational.
    next_round_early: bool = False
    #: How long a session may take to print its first line (the run's set-up: config, engine,
    #: pool); ``None`` takes the generation time limit, else ``START_WAIT_S``. Operational.
    session_start_wait_s: float | None = None
    #: The session started by the first ``play`` call (a session's flags are the run's: they
    #: cannot change from one generation to the next).
    slot: SessionSlot = field(default_factory=lambda: SessionSlot(), compare=False)  # noqa: PLW0108

    def _run(
        self,
        script: str,
        *args: str,
        heap_mb: int | None = None,
        timeout_s: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> str:
        cap = () if heap_mb is None else (f"--max-old-space-size={heap_mb}",)
        command = [self.node, *self.node_flags, *cap, str(self.repo / script), *args]
        try:
            # Same process group as the driver, so killing the driver's group still ends it.
            child = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        except OSError as exc:
            raise PlayError(f"cannot start {self.node}: {exc}") from exc
        try:
            stdout, stderr = child.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_group(child)
            try:
                _, stderr = child.communicate(timeout=10)
            except subprocess.TimeoutExpired:  # a descendant outside the group holds a pipe
                stderr = ""
            raise PlayError(
                f"{script} exceeded the generation time limit of {timeout_s:g} s and was killed "
                f"(--generation-timeout-minutes): {stderr[-_STDERR_TAIL:]}"
            ) from None
        except BaseException:
            kill_group(child)
            child.wait()
            raise
        if child.returncode != 0:
            raise PlayError(f"{script} failed (exit {child.returncode}): {stderr[-_STDERR_TAIL:]}")
        return stdout

    def _native_starts(self, native: NativeRequest) -> guard.NativePlay:
        """What this generation's play starts: a session that is up has its service and its sheet
        threads already, and the audit's processes are new ones in every generation."""
        return self._starts_with(native, up=self.slot.session is not None)

    def _starts_with(self, native: NativeRequest, *, up: bool) -> guard.NativePlay:
        return guard.NativePlay(
            None if up else native.workers,
            native.writers if native.sheet and not up else 0,
            native.writers if native.wave else 0,
            self.early_load_workers,
            self.early_load_mb,
            native.units,
            self.policy_workers if native.units > 1 or self.next_round_early else 0,
            up,
            native.check_processes,
            native.rows_threads,
            native.writers
            if native.writer_threads and not (up and native.keep_writer_threads)
            else 0,
            all_games=native.overlap.all_games,
            calls_ahead=native.overlap.calls_ahead > 1,
            rounds=2 if self.next_round_early else 1,
        )

    def _guard(self, members: int, native: NativeRequest | None = None) -> None:
        if not self.memory_guard:
            return
        if self.next_round_early and self.slot.session is not None:
            # Generations overlap, so what one of them took cannot be measured, and the session has
            # already held two: the guard looks before the first.
            return
        starts = None if native is None else self._native_starts(native)
        # A session's rounds are alike but for what the first one starts.
        shape = (members, None if native is None else self._starts_with(native, up=False))
        memory = self.slot.memory
        if memory is None and native is not None and self.session:
            memory = guard.RoundMemory(lambda: guard.available_bytes(self.meminfo))
            self.slot.memory = memory
        available = guard.available_bytes(self.meminfo)
        try:
            guard.check(
                game_processes=self.game_processes,
                policy_workers=self.policy_workers,
                members=members,
                metrics_dir=self.run_dir / "metrics",
                meminfo=self.meminfo,
                gpu_workers=self._cuda_workers(),
                native=starts,
                measured=None
                if memory is None or available is None
                else memory.measured(shape, available),
            )
        except guard.MemoryGuardError as exc:
            raise PlayError(str(exc)) from None
        if memory is not None and available is not None:
            memory.begins(shape, available)
            memory.watch()

    def _cuda_workers(self) -> bool:
        """Whether the play workers are started from the CUDA Python (the larger worker).

        A rolled-back run (``--inference-cpu``) starts the shipped CPU Python unless it is also
        given the ``ml/gpu-env`` one, whose workers never touch the card but still import CUDA
        torch (0.79 GiB measured, #1502): the guard then keeps the CUDA estimate, which is above it.
        """
        return self.gpu_inference and (
            not self.inference_cpu or self.inference_worker_python is not None
        )

    def _starts(self) -> tuple[str, ...]:
        if self.max_concurrent_starts is None:
            return ()
        return ("--max-concurrent-starts", str(self.max_concurrent_starts))

    def manifest(self, format_id: str) -> dict[str, Any]:
        found = json.loads(
            self._run("packages/showdown-bridge/scripts/format-manifest.ts", "--format", format_id)
        )
        if not isinstance(found, dict):
            raise PlayError("format-manifest.ts did not print an object")
        return found

    def revocation(self, state_path: Path, result: Path, at: int) -> dict[str, Any]:
        """What a difference in the check with the run's own model revokes and taints: an aborted
        generation's summary (``packages/team-dataset/src/own-model-check.ts``)."""
        found = json.loads(
            self._run(
                "packages/team-dataset/scripts/own-model-check.ts",
                *("--state", str(state_path)),
                *("--result", str(result)),
                *("--at", str(at)),
            )
        )
        if not isinstance(found, dict) or found.get("aborted") is not True:
            raise PlayError("own-model-check.ts did not print a revocation")
        return found

    def play(self, request: PlayRequest) -> None:
        self._guard(1, request.native)
        self._forget()
        if self.session and not self.gpu_inference:
            self._note(self._session_for(request).play(_session_request(request)))
            return
        if not self.gpu_inference:
            self._play(request, ())
            return
        # The workers' counts go to a scratch directory, never into the generation's (hashed) one.
        with tempfile.TemporaryDirectory(prefix="areneon-inference-") as stats:
            self._play(
                request,
                (
                    *(
                        ()
                        if self.inference_worker_python is None
                        else ("--inference-worker-python", self.inference_worker_python)
                    ),
                    *(("--inference-cpu",) if self.inference_cpu else ()),
                    *("--inference-stats-dir", stats),
                ),
            )
            reported = read_inference_stats(Path(stats))
            # A GPU run whose workers left no counts at all is recorded as such (zero workers),
            # never as a run that has nothing to say: the dashboard then flags the generation.
            self.last_inference_device.update(
                reported or no_inference_stats(forced=self.inference_cpu)
            )

    def send(self, request: PlayRequest) -> None:
        """Ask the run's session for a generation, perhaps while it plays the one before."""
        self._guard(1, request.native)
        self._session_for(request).send(_session_request(request))

    def receive(self, request: PlayRequest) -> None:
        """Wait for a generation that was sent, in the order of sending; then as ``play``."""
        self._forget()
        self._note(self._session_for(request).receive(_session_request(request)))

    def _forget(self) -> None:
        self.resource_usage.clear()
        self.last_profile.clear()
        self.last_divergence.clear()
        self.last_sheet_cost.clear()
        self.last_inference_device.clear()

    def _play(self, request: PlayRequest, gpu: tuple[str, ...]) -> None:
        out = self._run(
            self.play_script,
            *("--config", str(self.config_path)),
            *("--generation", str(request.generation)),
            *("--policy-id", request.policy_id),
            *("--preview", request.preview),
            *("--battle", request.battle),
            *("--run-dir", str(self.run_dir)),
            *("--engine-data", str(self.engine_data)),
            *("--encoder-version", self.encoder_version),
            *("--worker-python", self.worker_python),
            *("--out", str(request.out_dir)),
            *(
                ()
                if request.native is None
                else (
                    *("--native-state", str(request.native.state_path)),
                    *("--native-summary", str(request.native.summary_path)),
                    *("--routed-policy-id", request.native.routed_policy_id),
                )
            ),
            *self._counts(request.native),
            *native_flags(request.native),
            *(("--profile",) if self.profile else ()),
            *(("--batch-seam",) if self.batch_seam else ()),
            *self._starts(),
            *gpu,
            heap_mb=self.node_heap_mb,
            timeout_s=self.generation_timeout_s,
            env=self._environment(request.native),
        )
        self._note(out)

    def _counts(self, native: NativeRequest | None) -> tuple[str, ...]:
        """The process counts. Absent at one, so the default command line is the one it always
        was; a run on the inference service names both, as the window's launcher does."""
        named = native is not None and native.workers is not None
        return (
            *(
                ("--policy-workers", str(self.policy_workers))
                if named or self.policy_workers != 1
                else ()
            ),
            *(
                ("--game-processes", str(self.game_processes))
                if named or self.game_processes != 1
                else ()
            ),
        )

    def _environment(self, native: NativeRequest | None) -> dict[str, str] | None:
        sheet = self._sheet(native)
        features = self._features(native)
        files = PlayFiles(self.config_path, self.engine_data, self.worker_python, sheet, features)
        return native_environment(native, files, os.environ)

    def _sheet(self, native: NativeRequest | None) -> dict[str, str]:
        """The sheet arguments of a run on the inference service, with the file they name written
        from the run's config. The script refuses a config the native blocks do not answer to."""
        if native is None or native.workers is None:
            return {}
        out = self.run_dir / SUMMARY_DIR / SHEET_CONFIG
        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        flags = sheet_flags(config, service_command(os.environ, native.slots), out)
        if "--sheet-config" in flags:
            out.parent.mkdir(exist_ok=True)
            self._run(
                "packages/team-dataset/scripts/native-sheet-config.ts",
                *("--config", str(self.config_path)),
                *("--out", str(out)),
            )
        return flags

    def _features(self, native: NativeRequest | None) -> Mapping[str, str]:
        """The damage rows' argument of a run on the inference service, with the file it names. It
        holds this machine's paths, so it lies beside the run directory, which is archived."""
        if native is None or native.workers is None:
            return {}
        out = self.run_dir.with_name(f"{self.run_dir.name}.play") / FEATURES_CONFIG
        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        wanted = features_file(config, service_command(os.environ, native.slots), out)
        if wanted is None:
            return {}
        out.parent.mkdir(exist_ok=True)
        self._run(
            "packages/team-dataset/scripts/native-features-config.ts",
            *("--config", str(self.config_path)),
            *("--ninjask-data", str(wanted.exports)),
            *("--out", str(out)),
        )
        return wanted.flags

    def _note(self, out: str) -> None:
        """Keep what the play script reported about its processes (never an input to a file)."""
        self.resource_usage.update(_resource_usage(out))
        self.last_divergence.update(_divergence_line(out))
        self.last_sheet_cost.update(_sheet_cost_line(out))
        if self.profile:
            self.last_profile.update(_profile_line(out))

    def _session_for(self, request: PlayRequest) -> PlaySession:
        """The run's play session, started by the first generation and kept for the rest.

        A session that failed is not restarted here: it raises ``PlayError`` for every later
        generation, and the driver stops (a new driver process starts a new session).
        """
        native = request.native
        shape = (native is not None, native_flags(native))
        if self.slot.session is not None:
            if self.slot.shape != shape:
                raise PlayError("the play session was started for other native flags")
            return self.slot.session
        from areneon_ml.loop.play_session import PlaySession  # noqa: PLC0415 (import cycle)

        start_wait = self.session_start_wait_s or self.generation_timeout_s or START_WAIT_S
        session = PlaySession(
            self._session_command(request),
            self.generation_timeout_s,
            start_wait,
            self._environment(native),
        )
        session.start()
        self.slot.session, self.slot.shape = session, shape
        return session

    def _session_command(self, request: PlayRequest) -> list[str]:
        cap = () if self.node_heap_mb is None else (f"--max-old-space-size={self.node_heap_mb}",)
        return [
            self.node,
            *self.node_flags,
            *cap,
            str(self.repo / self.play_script),
            "--session",
            *("--config", str(self.config_path)),
            *("--run-dir", str(self.run_dir)),
            *("--engine-data", str(self.engine_data)),
            *("--encoder-version", self.encoder_version),
            *("--worker-python", self.worker_python),
            *self._counts(request.native),
            *native_flags(request.native),
            *(("--profile",) if self.profile else ()),
            *(("--batch-seam",) if self.batch_seam else ()),
            *(("--next-round-early",) if self.next_round_early else ()),
            *self._starts(),
        ]

    def reload(self, generation: int, preview: str, battle: str) -> None:
        """Ask the run's play session, if one is up, to make its service ready for the next
        generation (``PlaySession.reload``)."""
        if self.slot.session is not None:
            self.slot.session.reload(generation, preview, battle)

    def close(self) -> None:
        """End the run's play session, if one was started (the driver calls it when the run
        ends, by an error or by a signal). Safe to call again."""
        memory, self.slot.memory = self.slot.memory, None
        if memory is not None:
            memory.end()
        session, self.slot.session = self.slot.session, None
        if session is not None:
            session.close()

    def calibrate_population(self, request: PopulationCalibrationRequest) -> None:
        """Generation 0 of a population run: the anchors play each other (``--calibrate``)."""
        self.resource_usage.clear()
        out = self._run(
            self.play_script,
            *("--config", str(self.config_path)),
            *("--generation", "0"),
            "--calibrate",
            *("--run-dir", str(self.run_dir)),
            *("--engine-data", str(self.engine_data)),
            *("--encoder-version", self.encoder_version),
            *("--worker-python", self.worker_python),
            *("--out", str(request.out_dir)),
            heap_mb=self.node_heap_mb,
            timeout_s=self.generation_timeout_s,
        )
        self.resource_usage.update(_resource_usage(out))

    def play_population(self, request: PopulationPlayRequest) -> None:
        """One population generation: ``--member m<k>,PREVIEW,BATTLE,POLICY_ID`` per member.

        With ``game_processes`` above 1 the games are shared over further game processes, each
        with ``policy_workers`` workers for every member that plays in its slice (#1333); the
        generation's files are the same for any counts (operational, and absent at 1).
        """
        self._guard(len(request.members))
        self.resource_usage.clear()
        out = self._run(
            self.play_script,
            *("--config", str(self.config_path)),
            *("--generation", str(request.generation)),
            *("--run-dir", str(self.run_dir)),
            *("--engine-data", str(self.engine_data)),
            *("--encoder-version", self.encoder_version),
            *("--worker-python", self.worker_python),
            *("--out", str(request.out_dir)),
            *(
                arg
                for m in request.members
                for arg in ("--member", f"{m.member},{m.preview},{m.battle},{m.policy_id}")
            ),
            *(() if request.past_pool is None else ("--past-pool", str(request.past_pool))),
            *(("--policy-workers", str(self.policy_workers)) if self.policy_workers != 1 else ()),
            *(("--game-processes", str(self.game_processes)) if self.game_processes != 1 else ()),
            *self._starts(),
            heap_mb=self.node_heap_mb,
            timeout_s=self.generation_timeout_s,
        )
        self.resource_usage.update(_resource_usage(out))


def _descendants(pid: int) -> list[int]:
    """The pids below ``pid`` (Linux ``/proc``; empty where it cannot be read)."""
    parents: dict[int, int] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = Path(f"/proc/{name}/stat").read_text()
            parents[int(name)] = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    found: list[int] = []
    frontier = [pid]
    while frontier:
        below = [p for p, parent in parents.items() if parent in frontier]
        found.extend(below)
        frontier = below
    return found


def start_time(pid: int) -> int | None:
    """When ``pid`` started (Linux ``/proc`` clock ticks), or None where it cannot be read."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def kill_group(child: subprocess.Popen[str], known: Mapping[int, int] = {}) -> None:
    """SIGKILL the child and everything below it (game processes and policy workers), and the
    ``known`` processes (pid to start time: a tree seen earlier, which outlives a child that
    already exited).

    The child and what is found below it are signalled only while the child is still running:
    once it is reaped its pid is free and may belong to an unrelated process. A ``known`` pid
    whose start time changed was reused and is left alone.
    """
    targets = {pid for pid, began in known.items() if start_time(pid) == began}
    if child.poll() is None:
        targets |= {child.pid, *_descendants(child.pid)}
    for pid in targets:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


_USAGE_KEYS = {
    "game_process_peak_rss_bytes": "game_process",
    "policy_worker_peak_rss_bytes": "policy_worker",
}


def _resource_usage(stdout: str) -> dict[str, int]:
    """The ``resource_usage`` line of the play script's output; anything odd is ignored."""
    found: dict[str, int] = {}
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        usage = value.get("resource_usage") if isinstance(value, dict) else None
        if not isinstance(usage, dict):
            continue
        for key, name in _USAGE_KEYS.items():
            number = usage.get(key)
            if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
                found[name] = number
    return found


def _profile_line(stdout: str) -> dict[str, Any]:
    """The ``profile`` line of the play script's output; empty when there is none."""
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        found = value.get("profile") if isinstance(value, dict) else None
        if isinstance(found, dict):
            return found
    return {}


def _divergence_line(stdout: str) -> dict[str, Any]:
    """The ``inference_divergence`` line of the play script's output; empty when there is none."""
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        found = value.get("inference_divergence") if isinstance(value, dict) else None
        if isinstance(found, dict):
            return found
    return {}


def _sheet_cost_line(stdout: str) -> dict[str, int]:
    """The ``sheet_cost`` line of the play script's output; empty when there is none."""
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        found = value.get("sheet_cost") if isinstance(value, dict) else None
        if isinstance(found, dict):
            return found
    return {}


_STATS_COUNTS = ("device_batches", "cpu_batches", "allocation_fallbacks")


def read_inference_stats(directory: Path) -> dict[str, Any]:
    """The summed device counts the play workers of a GPU-inference run left in ``directory``.

    Each worker writes its own ``inference-<pid>-<token>.json`` (ADR-030 step 4, #1458; at its
    start, while it serves and when its session ends). A
    diagnostic: a file that cannot be read or is not of that shape is ignored, and no file at all
    gives an empty dict (no record). ``forced`` is true when any worker was rolled back.
    """
    found: dict[str, Any] = {}
    try:
        paths = sorted(directory.glob("inference-*.json"))
    except OSError:
        return found
    for path in paths:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _stats_shape(value):
            continue
        if not found:
            found = {"device": value["device"], "workers": 0, "forced": False}
            found.update(dict.fromkeys(_STATS_COUNTS, 0))
        if value["device"] != found["device"]:
            continue
        found["workers"] += 1
        found["forced"] = found["forced"] or value["forced"]
        for key in _STATS_COUNTS:
            found[key] += value[key]
    if not found:
        return found
    return {key: found[key] for key in ("device", "workers", *_STATS_COUNTS, "forced")}


def no_inference_stats(forced: bool) -> dict[str, Any]:
    """The record of a GPU-inference generation whose workers left no counts: zero workers."""
    return {
        "device": GPU_DEVICE,
        "workers": 0,
        **dict.fromkeys(_STATS_COUNTS, 0),
        "forced": forced,
    }


def _stats_shape(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"device", "forced", *_STATS_COUNTS}:
        return False
    if not isinstance(value["device"], str) or not isinstance(value["forced"], bool):
        return False
    return all(
        isinstance(value[key], int) and not isinstance(value[key], bool) and value[key] >= 0
        for key in _STATS_COUNTS
    )
