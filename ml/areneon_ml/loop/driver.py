"""The generation loop (ADR-010 §1): freeze, play, load, train, freeze.

Generation ``g`` plays the frozen pair ``P_(g-1)`` on A1 (the simulator side,
behind ``GenerationPlayer``), reads back the TrainingSet the training loader
wrote for the pair's own seats, runs PPO epochs on it and freezes ``P_g``. Its
files are built in a ``.partial`` directory and committed by one rename
(``layout.py``); a run that was killed discards the partial generation on its
next start and replays it from the plan, which is a pure function of the run
config. Generation 0 is the seeded random initialisation (ADR-010 §4) or, when the config
declares ``warm_start``, the cloned pair it names, frozen as it is with no learner step
(``warm_start.py``); the learner's Adam state then starts fresh from the cloned weights. With
``start_from`` it is a stored generation of an earlier run, with its Adam state or without
(``start_point.py``).
Resuming restores the learner from the last committed generation and refuses unless every hash
agrees: the state's, the checkpoints', the records'.

Determinism: with the CPU learner, the same config on the same machine and
software gives the same checkpoints, records and learner-state hashes, whether
or not the run was killed and resumed (tested end to end). Nothing is claimed
across machines or torch builds, and a CUDA learner is not bit-reproducible.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.backend_event import uncleared_taints
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import NativeCheckResultError

from areneon_ml import phase_log, stopwatch
from areneon_ml.checkpoint.binding import ADOPTION_NAME, BINDING_NAME, binding_bytes
from areneon_ml.checkpoint.files import (
    CheckpointFileError,
    checkpoint_bytes,
    checkpoint_id,
    load_checkpoint,
    write_checkpoint,
)
from areneon_ml.checkpoint.provenance import ProvenanceGraph
from areneon_ml.checkpoint.record import CheckpointRecord, read_record
from areneon_ml.learner.config import RunConfig, oldest_labels
from areneon_ml.learner.data import LearnerDataError, Trajectory, trajectories
from areneon_ml.learner.early import (
    DEFAULT_LIMIT_MB,
    Crew,
    EarlyLoad,
    Follow,
    SpoolDirectory,
)
from areneon_ml.learner.imitation import PendingFetch, TeacherSet, open_teacher
from areneon_ml.learner.labels import LabelReader, LabelStep
from areneon_ml.learner.parallel import load_workers
from areneon_ml.learner.state import adopt_state, pack_state, restore_state
from areneon_ml.learner.trainer import Learner, TrainReport, configure_learner
from areneon_ml.loop import layout, refused_games, teacher_prefetch, training_teams
from areneon_ml.loop.audit_schedule import FULL, Programs, audit_setting
from areneon_ml.loop.backend_events import (
    append_committed,
    assert_run_lock_held,
    cut_torn_line,
    known_events,
    on_showdown,
    read_run_log,
    reconcile_run,
    stage_events,
)
from areneon_ml.loop.environment_change import find_change
from areneon_ml.loop.kept_records import keep_records
from areneon_ml.loop.label_counts import LabelCountsError, read_label_counts
from areneon_ml.loop.league import (
    LeagueRecordError,
    LeagueRunRecord,
    check_generation_plan,
    read_league_run_record,
)
from areneon_ml.loop.machine_sizes import SizesError, bind_sizes
from areneon_ml.loop.metrics import (
    Counts,
    Peaks,
    build_metrics,
    driver_peak_rss_bytes,
    profile_record,
    write_metrics,
)
from areneon_ml.loop.native_check_rule import NativeCheckRuleError
from areneon_ml.loop.native_host import bind_host
from areneon_ml.loop.native_profile import ProfileError, bind_profile
from areneon_ml.loop.native_run import (
    DEFAULT_WRITERS,
    HISTORY,
    LEDGER_DELTA,
    NativeRequest,
    NativeRun,
    NativeStandingError,
    StandingEncoder,
    native_diagnostics,
    recover_aborted,
    rows_threads,
    standing_mark,
    standing_state,
    summary_dir,
)
from areneon_ml.loop.native_service import ServiceCommandError
from areneon_ml.loop.own_model_check import (
    OwnModelCheckError,
    hold_to_check,
    recorded_pass,
    settle,
    unrevoked_difference,
)
from areneon_ml.loop.play import GenerationPlayer, PlayError, PlayRequest
from areneon_ml.loop.play_round import PlayRound
from areneon_ml.loop.population_provenance import (
    PopulationProvenanceError,
    learner_steps,
    member_records,
    population_sources,
    verified_manifests,
)
from areneon_ml.loop.records import (
    RecordFacts,
    checkpoint_record,
    features_hash,
    native_simulators,
    policy_id,
    team_set_hash,
    team_set_manifest,
)
from areneon_ml.loop.round_ahead import (
    MARKER,
    StandingGoneError,
    lay_aside,
    must_show_again,
    unsettled,
)
from areneon_ml.loop.round_ahead import settle as settle_ahead
from areneon_ml.loop.routed_id import routed_policy_id_of
from areneon_ml.loop.sheet_cost import sheet_cost
from areneon_ml.loop.sheet_regimes import manifests_problem
from areneon_ml.loop.start_point import (
    Ancestry,
    StartPoint,
    StartPointError,
    ancestry,
    load_start_point,
)
from areneon_ml.loop.teacher import TEACHER_DIR, teacher_paths
from areneon_ml.loop.train_ahead import TrainAhead
from areneon_ml.loop.tree_hash import TreeHash
from areneon_ml.loop.warm_start import WarmPair, WarmStartError, load_warm_start
from areneon_ml.model.encoder import Encoder, encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, PolicyNetwork, init_network

StageHook = Callable[[int, str], None]
Clock = Callable[[], float]
#: The file of a generation that was trained with ``--learner-shared-parts``; others have none.
LEARNER_PATH = "learner-path.json"
#: What an audit of the native games compared, in words, by the name in the summary.
COMPARISONS = {
    "tensor_digest": "tensor digest",
    "sheet_block_hash": "opponent sheet hash",
    "offered_list": "native engine's list of choices",
}
#: What the run says when the check with its own model moves its play to Showdown.
_CHECK_WORDS = {
    "check_overdue": "WARNING: the check with this run's own model is overdue. The next "
    "generations are played on Showdown until it has passed and the owner switches back.",
    "check_difference": "WARNING: the check with this run's own model found a difference. This run "
    "is played on Showdown from here on.",
}


class LoopError(ValueError):
    """The loop cannot continue: a file or hash disagrees, or the simulator side failed."""


class ConfigRefusedError(LoopError):
    """The run cannot be run as asked: another try with the same config changes nothing."""


class LearnerMemoryError(LoopError):
    """The learner did not fit on the GPU; the generation is not committed."""


@dataclass(frozen=True)
class Frozen:
    """A committed generation: the frozen pair and the hashes recorded with it."""

    generation: int
    checkpoints: dict[str, str]
    learner_state_hash: str
    training_set_hash: str | None
    team_hashes: tuple[str, ...]
    #: The run's candidate feature set hash (ADR-022): in the pair's policy id; None without one.
    features: str | None = None
    #: The run's ``generation.play.temperature_ppm`` (ADR-023 section 1): the pair's policy id is
    #: the tempered one (sample mode); None is temperature 1 and today's id.
    temperature_ppm: int | None = None
    #: The run's ``generation.inference.max_batch`` (ADR-028 section 2 F2): the pair's policy id
    #: says its self-play forward pass is batched; None is batch 1 and today's id.
    inference_max_batch: int | None = None
    #: The run's ``generation.inference.device`` (ADR-030 step 4): ``"cuda"`` names the GPU worker
    #: in the pair's policy id; None is the CPU and #1195's id.
    inference_device: str | None = None

    @property
    def policy_id(self) -> str:
        return policy_id(
            self.checkpoints["preview"],
            self.checkpoints["battle"],
            temperature_ppm=self.temperature_ppm,
            features=self.features,
            inference=(
                None
                if self.inference_max_batch is None
                else {
                    "kind": "batched",
                    "max_batch": self.inference_max_batch,
                    **({} if self.inference_device is None else {"device": self.inference_device}),
                }
            ),
        )


@dataclass
class RunResult:
    """What one call of ``Loop.run`` did."""

    resumed_from: int | None
    discarded: list[str]
    generations: list[Frozen] = field(default_factory=list)
    reports: dict[int, dict[str, Any]] = field(default_factory=dict)

    def as_dict(self, final: Frozen) -> dict[str, Any]:
        return {
            "resumed_from": self.resumed_from,
            "discarded": self.discarded,
            "generation": final.generation,
            "checkpoints": final.checkpoints,
            "learner_state_hash": final.learner_state_hash,
            "policy_id": final.policy_id,
            "played": [g.generation for g in self.generations],
        }


@dataclass(frozen=True)
class Sealing:
    """What a generation was built from, for its records."""

    parents: dict[str, str] | None
    training_set_hash: str | None
    teams: tuple[str, ...]
    version_manifest: dict[str, Any]
    #: Records to write as they are (a warm start's clone records, for the warm-started roles
    #: only, or the earlier run's of a start from its generation) instead of building new ones.
    records: dict[str, CheckpointRecord] | None = None
    #: Hashes of the label sets (``label-set.json``, ADR-026 erratum E2) the update was trained on,
    #: listed with the training set in each record's ``training_set_hashes``.
    label_set_hashes: tuple[str, ...] = ()
    #: ``game_manifests`` of a run with ``sheet_regimes`` (ADR-027 5a): its two formats'
    #: version manifests, sorted by JCS bytes; ``version_manifest`` is the closed one.
    game_manifests: tuple[dict[str, Any], ...] | None = None
    #: ``simulators`` of a generation with native games (``records.native_simulators``).
    simulators: tuple[dict[str, Any], ...] | None = None


class Timing:
    """Wall-clock milliseconds per phase of one generation, for its run-metrics record."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self.phase_ms: dict[str, int] = {}
        self.counts = Counts()
        self.peak_memory: int | None = None
        self.peak_reserved: int | None = None
        #: Peak resident set (bytes) of the play phase's processes, when the simulator side says.
        self.play_rss: dict[str, int] = {}
        #: The profile of the generation (ADR-028 section 1) when the run asked for one.
        self.profile: dict[str, Any] | None = None
        #: The batched-inference divergence of the generation (ADR-028 section 2 F2) when the
        #: play script reported one.
        self.divergence: dict[str, Any] | None = None
        #: Where a GPU-inference run's workers answered (ADR-030 step 4) when the player read their
        #: counts.
        self.inference_device: dict[str, Any] | None = None
        #: What a native run's summary says of the tensor audit and of the opponent sheet blocks
        #: (``native_diagnostics``).
        self.tensor_audit: dict[str, Any] | None = None
        self.sheet_blocks: dict[str, Any] | None = None
        #: What the opponent sheet cost the generation (``sheet_cost``).
        self.sheet_cost: dict[str, int] | None = None
        #: What the learner's device held at the end of the training phase, every process counted.
        self.device_memory_at_end: dict[str, int] | None = None
        #: What the learner's minibatches held (``Learner.last_passes``).
        self.passes: dict[str, Any] | None = None
        #: What became of the Episodes encoded during play (``--early-load-workers``).
        self.early_load: dict[str, Any] | None = None

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        started = self._clock()
        try:
            with phase_log.phase("loop", name):
                yield
        finally:
            elapsed = int((self._clock() - started) * 1000)
            self.phase_ms[name] = self.phase_ms.get(name, 0) + max(elapsed, 0)


#: What the load phase's time is split into, in the order a decision passes them.
LOAD_PARTS = ("validate", "reduce", "encode")


def log_load_split(split: Mapping[str, Mapping[str, int]]) -> None:
    """One phase line per part of the load phase, process ``load`` (nothing when the log is off):
    the time of every load worker added up, so it can pass the phase's own wall time. A native
    run has no ``profile`` record, so this is where its split is written."""
    for part in LOAD_PARTS:
        spent = split.get(part, {})
        phase_log.record(
            "load",
            part,
            stopwatch.ms(spent.get("cpu_ns", 0)),
            stopwatch.ms(spent.get("wall_ns", 0)),
        )


def _learner_files(generation: int) -> tuple[str, str]:
    return f"learner-{generation}.safetensors", f"learner-{generation}.json"


class Loop:
    """One run directory, one config, one simulator side."""

    def __init__(
        self,
        config: RunConfig,
        run_dir: Path,
        game: GameData,
        player: GenerationPlayer,
        on_stage: StageHook | None = None,
    ) -> None:
        if config.population:
            # ADR-021: a population is run by ``PopulationLoop`` (loop/population.py); running it
            # as a single lineage would be a different run.
            raise ConfigRefusedError(
                "population: this driver runs a single lineage; "
                "a population config is run by PopulationLoop"
            )
        self.config = config
        self.run_dir = run_dir
        self.game = game
        self.player = player
        #: Worker processes that check and encode the generation's stream in the load phase
        #: (#1069). Operational: the trajectories, and so every hash, are the same for any number.
        self.load_processes = 1
        #: Size the workers at each load phase from the machine (``--load-processes auto``).
        self.load_auto = False
        #: A cap on the memory the load workers may add, in MB (``None``: no cap).
        self.load_memory_mb: int | None = None
        #: Time the phases and processes of each generation into its metrics file (#1191).
        self.profile = False
        #: ``--learner-micro-batch`` (operational, not a config field): the learner runs each
        #: minibatch in chunks of at most this many decisions. ``None``: one pass.
        self.learner_micro_batch: int | None = None
        #: ``--learner-resident-mb`` (operational): the megabytes of device memory the learner may
        #: use to hold a role's decisions; the weights are the same bytes with or without it.
        self.learner_resident_mb: int | None = None
        #: ``--learner-cuda-graphs`` (operational): replay the learner's steps and scoring passes
        #: as CUDA graphs, as the run config's ``learner.cuda_graphs`` does; bit-identical to the
        #: eager path, so it leaves every hash as it is.
        self.learner_cuda_graphs = False
        #: ``--learner-shared-parts`` (operational): see ``Learner.shared_parts``. It changes the
        #: rounding, so a run that goes on keeps its choice unless ``switch_learner_path`` is set.
        self.learner_shared_parts = False
        self.switch_learner_path = False
        #: ``--learner-ready-actions`` (operational): see ``Learner.ready_actions``; bit-identical.
        self.learner_ready_actions = False
        #: ``--keep-records`` (operational): keep a copy of the run's changing records beside the
        #: run before each generation, for the results push (``loop.kept_records``).
        self.keep_records = False
        self._on_stage = on_stage or (lambda _generation, _stage: None)
        #: Wall-clock source for the run-metrics record; a test replaces it.
        self.clock: Clock = time.monotonic
        #: The driver's peak resident set in bytes, for the run-metrics record; a test replaces it.
        self.rss_source: Callable[[], int] = driver_peak_rss_bytes
        self.device = configure_learner(config)
        self.encoder_version = encoder_version(game, config.model.encoder)
        self._encoders = {role: Encoder(game, config.model.encoder) for role in ROLES}
        self._learner: Learner | None = None
        self._frozen: Frozen | None = None
        self._teacher: TeacherSet | None = None
        #: ``--early-load-workers`` and ``--early-load-mb`` (operational: every file is the same
        #: bytes): workers that encode finished Episodes while the generation plays, and the
        #: memory their results may take in all. 0 reads everything in the load phase.
        self.early_load_workers = 0
        self.early_load_mb = DEFAULT_LIMIT_MB
        #: ``--keep-loaders`` (operational): with early load workers, fork them once for a call of
        #: ``run`` and give them one generation after another.
        self.keep_loaders = False
        #: One, or two with ``next_round_early``: two rounds are then loaded at once.
        self._crews: dict[int, Crew] = {}
        #: ``--share-loader-memory`` (operational): with early load workers, read their results
        #: where they wrote them instead of through a pipe.
        self.share_loader_memory = False
        #: ``--load-beside-checks`` (operational): with early load workers, read the stream while
        #: the checks after the games still run. Used only once they have passed.
        self.load_beside_checks = False
        #: ``--train-beside-checks`` (operational): with ``load_beside_checks``, make the update
        #: while those checks still run. Its result is used only once they have passed.
        self.train_beside_checks = False
        #: ``--train-before-stream`` (operational): with ``train_beside_checks``, start the update
        #: when the last game is finished. It counts only if the stream holds the same bytes.
        self.train_before_stream = False
        #: ``--hash-beside-training`` (operational): while the learner trains, another process
        #: flushes and hashes the generation's files for the commit.
        self.hash_beside_training = False
        #: ``--next-round-early`` (operational): with ``ppo.rounds_behind``, the games of the next
        #: round are played while this one is checked and trained on (``loop.round_ahead``).
        self.next_round_early = False
        self._upcoming: PlayRound | None = None
        #: ``--hand-over-early`` (operational): with ``train_before_stream``, take the early load
        #: workers' results over while games are still played.
        self.hand_over_early = False
        #: Fetch the teacher draw (``ppo.imitation``) while the generation plays instead of in the
        #: train phase (operational: every file is the same bytes; off keeps the fetch in train).
        self.prefetch_teacher = True
        #: The run's native battle backend (ADR-032, N7 S7f): its generations are played by the
        #: attempt machine and its events staged, committed and appended by this driver.
        self.native: NativeRun | None = None
        #: ``--early-start-check`` (operational): the inference service loads and checks the next
        #: pair while this generation is sealed; the games still wait for both.
        self.early_start_check = False
        #: The generation this call of ``run`` ends with.
        self._last = 0
        self._standing_encoder = StandingEncoder()
        #: What the newest round was asked with (``loop.audit_schedule``; the round keeps its own
        #: copy): the audit setting, the programs, and whether the checkout changed while it was
        #: played. And whether this process has played a native generation yet.
        self._audit: str | None = None
        self._programs: Programs | None = None
        self._changed_during_play = False
        self._played_native = False

    # -- the run directory ---------------------------------------------------

    def _bind_config(self) -> None:
        """Write the run config (canonical) or refuse a directory made under another."""
        path = self.run_dir / layout.CONFIG
        if path.exists():
            stored = layout.read_json(path)
            if sha256_hex(jcs(stored)) != self.config.hash:
                raise ConfigRefusedError("this run directory belongs to another TrainingRunConfig")
        else:
            layout.write_atomic(path, jcs(self.config.raw) + b"\n")

    def _new_learner(self, networks: dict[str, PolicyNetwork] | None = None) -> Learner:
        seeds = {"preview": self.config.init_preview, "battle": self.config.init_battle}
        # A role the warm start does not name starts from its seeded init, exactly as in a
        # scratch run (#1165); `networks` holds the warm-started roles only.
        built = {
            role: networks[role]
            if networks is not None and role in networks
            else init_network(role, self.game, self.config.model, seeds[role])
            for role in ROLES
        }
        anchors = None
        if self.config.ppo.anchor is not None:
            # The frozen warm-start pair is the anchor, loaded afresh from the run's store (a
            # second copy, never the learner's own networks) and checked as at generation 0.
            assert self.config.warm_start is not None  # the reader requires warm_start
            anchors = self._warm_pair(self.config.warm_start).networks
        resident = None if self.learner_resident_mb is None else self.learner_resident_mb << 20
        return Learner(
            self.config,
            built,
            self.device,
            anchors,
            self.learner_micro_batch,
            resident,
            cuda_graphs=self._cuda_graphs,
            shared_parts=self.learner_shared_parts,
            ready_actions=self.learner_ready_actions,
        )

    @property
    def _cuda_graphs(self) -> bool:
        return self.config.cuda_graphs or self.learner_cuda_graphs

    # -- run -----------------------------------------------------------------

    def run(self, generations: int) -> RunResult:
        """Continue the run until ``generations`` are committed; returns what this call did."""
        if generations < 0:
            raise ConfigRefusedError("the number of generations cannot be negative")
        if self._cuda_graphs and self.learner_micro_batch is None:
            raise ConfigRefusedError(
                "cuda_graphs needs --learner-micro-batch: the graphs capture micro-batch steps"
            )
        if self._cuda_graphs and self.learner_shared_parts:
            raise ConfigRefusedError(
                "cuda_graphs and --learner-shared-parts exclude each other: a graph is captured "
                "for one shape, and those of shared parts follow the decisions"
            )
        if self.learner_ready_actions and not (
            self.learner_shared_parts and self.learner_resident_mb is not None
        ):
            raise ConfigRefusedError(
                "--learner-ready-actions needs --learner-shared-parts and --learner-resident-mb"
            )
        self._refuse_training_ahead()
        self._refuse_next_round_early()
        if self.config.ppo.rounds_behind and self.native is not None and self.native.units > 1:
            raise ConfigRefusedError(
                "ppo.rounds_behind is for a run with one play unit: the others are told that the "
                "newest pair plays"
            )
        with layout.run_lock(self.run_dir):
            try:
                return self._run_locked(generations)
            finally:
                upcoming, self._upcoming = self._upcoming, None
                if upcoming is not None:
                    upcoming.close()
                # The run's play session ends with the run: on success, on an error and on a
                # signal (the lock is still held, so no second driver plays beside it).
                close = getattr(self.player, "close", None)
                try:
                    if close is not None:
                        close()
                finally:
                    for crew in self._crews.values():
                        crew.end()
                    self._crews = {}

    def _refuse_training_ahead(self) -> None:
        """``train_beside_checks`` where the update cannot be made from the games alone."""
        if self.hand_over_early and not self.train_before_stream:
            raise ConfigRefusedError("--hand-over-early needs --train-before-stream")
        if not self.train_beside_checks:
            if self.train_before_stream:
                raise ConfigRefusedError("--train-before-stream needs --train-beside-checks")
            return
        if not self.load_beside_checks or not self.early_load_workers:
            raise ConfigRefusedError("--train-beside-checks needs --load-beside-checks")
        if self._cuda_graphs:
            raise ConfigRefusedError("--train-beside-checks does not go with CUDA graphs")
        if self.config.ppo.imitation is not None or self.config.ppo.search_distill is not None:
            raise ConfigRefusedError(
                "--train-beside-checks: this update also needs labels or a teacher, which are "
                "read after the checks"
            )

    def _refuse_next_round_early(self) -> None:
        """``next_round_early`` where a round cannot be played before the newest pair is made, or
        where the play side cannot hold two."""
        if not self.next_round_early:
            return
        if not self.config.ppo.rounds_behind:
            raise ConfigRefusedError(
                "--next-round-early needs ppo.rounds_behind in the run config: without it a round "
                "is played by the pair that the round before it makes"
            )
        if (
            self.native is None
            or self.native.workers is None
            or self.native.units > 1
            or self.config.generation.inference_device is not None
        ):
            raise ConfigRefusedError(
                "--next-round-early is for a run with one play unit whose inference service lives "
                "for the run (--native-workers), with no policy workers on a GPU"
            )

    def _run_locked(self, generations: int) -> RunResult:
        self._last = generations
        layout.ensure_run_dirs(self.run_dir)
        self._bind_config()
        discarded = layout.discard_partials(self.run_dir)
        layout.discard_stale_checkpoint_files(self.run_dir)
        newest = layout.latest_complete(self.run_dir)
        result = RunResult(None if newest is None else newest.generation, discarded)
        if newest is not None and newest.generation > 0:
            self._keep_learner_path(newest)
        if self.native is not None:
            cut_torn_line(self.run_dir)
            settle(self.run_dir)
            try:
                last = newest.generation if newest else 0
                bind_host(self.run_dir, self.native, last)
                if self.native.workers is not None:
                    bind_profile(
                        summary_dir(self.run_dir),
                        self.native.profile,
                        last,
                        switch=self.native.switch_profile,
                        start=self.native.start,
                    )
                if self.native.sizes is not None:
                    bind_sizes(summary_dir(self.run_dir), self.native.sizes, last)
            except (NativeStandingError, ProfileError, SizesError) as error:
                raise LoopError(str(error)) from error
            # Events a committed generation staged and a crash kept out of the run log. They come
            # first: a later round was perhaps played before they were logged.
            reconcile_run(
                self.run_dir,
                [
                    layout.generation_dir(self.run_dir, g)
                    for g in range(1, (newest.generation if newest else 0) + 1)
                    if layout.generation_dir(self.run_dir, g).is_dir()
                ],
            )
            # Events an aborted generation wrote (a canary halt, revocations) that a crash kept out
            # the run log; this also drops the scratch files of a killed play.
            recover_aborted(self.run_dir)
            self._revoke_difference(self.native, newest.generation if newest else 0)
        if newest is None:
            with phase_log.whole("loop", "generation"):
                self._frozen = self._initial()
        else:
            self._frozen = self._resume(newest)
        while self._frozen.generation < generations:
            with phase_log.whole("loop", "generation"):
                self._frozen = self._generation(self._frozen, result)
            result.generations.append(self._frozen)
        return result

    def _keep_learner_path(self, newest: layout.Committed) -> None:
        """Refuse to go on with another learner path than the newest generation was trained with,
        unless the operator asked for the switch. The generation itself says which one it was, so
        a run that was stopped right after its commit, before its metrics, knows it too."""
        generation, before = newest.generation, (newest.path / LEARNER_PATH).exists()
        if before == self.learner_shared_parts:
            return
        words = {True: "with --learner-shared-parts", False: "without --learner-shared-parts"}
        told = (
            f"generation {generation} was trained {words[before]}, and this start is "
            f"{words[self.learner_shared_parts]}, which rounds the weights differently"
        )
        if not self.switch_learner_path:
            raise ConfigRefusedError(f"{told}; --switch-learner-path allows the change")
        print(f"{told}: changed from generation {generation + 1} on", file=sys.stderr)

    @property
    def frozen(self) -> Frozen:
        if self._frozen is None:
            raise LoopError("the loop has not run")
        return self._frozen

    # -- generation 0 --------------------------------------------------------

    def _initial(self) -> Frozen:
        records = None
        teams: tuple[str, ...] = ()
        played_with = None
        warm_ids = self.config.warm_start
        if self.config.start_from is not None:
            start = self._start_point()
            self._learner = self._adopted(start)
            records, teams, played_with = start.records, start.teams, start.training_teams
        elif warm_ids is None:
            self._learner = self._new_learner()
        else:
            # The cloned pair as it is, no learner step. The optimiser moments and the generator
            # start fresh (generation 1 is the first update): a cloning run's Adam state is the
            # supervised phase's, not the policy-gradient phase's, and is not carried over.
            warm = self._warm_pair(warm_ids)
            self._learner = self._new_learner(warm.networks)
            records = warm.records
        work = layout.partial_dir(self.run_dir, 0)
        work.mkdir(parents=True)
        training_teams.record(work, played_with)
        manifest = self.player.manifest(self.config.format_id)
        sheet = self.config.sheet_regimes
        game_manifests = (
            None
            if sheet is None
            else tuple(sorted([manifest, self.player.manifest(sheet.open_format)], key=jcs))
        )
        sealing = Sealing(None, None, teams, manifest, records, game_manifests=game_manifests)
        return self._seal(0, work, sealing, Timing(self.clock))

    def _warm_pair(self, warm_ids: Mapping[str, str]) -> WarmPair:
        try:
            return load_warm_start(
                self.config, warm_ids, self.game, self.run_dir, self.encoder_version
            )
        except WarmStartError as exc:
            raise LoopError(f"warm_start: {exc}") from exc

    def _start_point(self) -> StartPoint:
        try:
            return load_start_point(self.config, self.run_dir, self.encoder_version)
        except StartPointError as exc:
            raise ConfigRefusedError(f"start_from: {exc}") from exc

    def _adopted(self, point: StartPoint) -> Learner:
        """This run's learner with the earlier generation's networks and, if carried, its Adam
        state. The generator is seeded from this run's config, and generations count from 0."""
        start = self.config.start_from
        assert start is not None
        learner = self._new_learner()
        adopt_state(
            learner,
            point.tensors,
            point.sidecar,
            start["learner_state_hash"],
            run_config_hash=start["run_config_hash"],
            generation=start["generation"],
            optimiser=start["optimiser"] == "carried",
        )
        for role in ROLES:
            if checkpoint_id(checkpoint_bytes(learner.networks[role], self.game)) != start[role]:
                raise ConfigRefusedError(
                    f"start_from: the {role} network, written for this run's engine data, is not "
                    "the checkpoint the config names"
                )
        return learner

    # -- resume --------------------------------------------------------------

    def _given_roles(self, records: Mapping[str, CheckpointRecord]) -> frozenset[str]:
        """The roles whose generation 0 was given to the run, once their records are the imported
        ones."""
        warm_ids = self.config.warm_start
        if warm_ids is not None:
            # The records are the clone records, the pair is the one the run's checkpoint store
            # holds under the declared ids.
            warm = self._warm_pair(warm_ids)
            if {role: records[role] for role in warm_ids} != warm.records:
                raise LoopError("generation 0: its records are not the warm-start clone records")
            return frozenset(warm_ids)
        if self.config.start_from is None:
            return frozenset()
        if records != self._start_point().records:
            raise LoopError("generation 0: its records are not those of the earlier run")
        return frozenset(ROLES)

    def _resume(self, newest: layout.Committed) -> Frozen:
        facts = newest.manifest
        try:
            checkpoints = dict(facts["checkpoints"])
            state_hash = facts["learner_state_hash"]
            ts_hash = facts["training_set_hash"]
        except KeyError as exc:
            raise LoopError(f"generation {newest.generation}: its manifest lacks {exc}") from exc
        tensors_name, sidecar_name = _learner_files(newest.generation)
        learner = self._new_learner()
        restore_state(
            learner,
            (newest.path / tensors_name).read_bytes(),
            (newest.path / sidecar_name).read_bytes(),
            state_hash,
        )
        if learner.generation != newest.generation:
            raise LoopError("the learner state is of another generation than its directory")
        records = {role: self._read_record(newest.path, role) for role in ROLES}
        given_roles = self._given_roles(records) if newest.generation == 0 else frozenset()
        for role in ROLES:
            found = checkpoint_bytes(learner.networks[role], self.game)
            record = records[role]
            if checkpoint_id(found) != checkpoints.get(role):
                raise LoopError(
                    f"generation {newest.generation}: the {role} weights differ from its checkpoint"
                )
            if record.checkpoint_id != checkpoints[role]:
                raise LoopError(
                    f"generation {newest.generation}: the {role} record names another checkpoint"
                )
            if role in given_roles:
                # The records are the clone run's or the earlier run's: their training sets, state
                # hash and run config hash are not this run's, and equality with the imported
                # records above is the check.
                write_checkpoint(self.run_dir, found)
                continue
            if record.training_set_hashes != tuple(
                _record_sets(ts_hash, tuple(facts.get("label_set_hashes", ())))
            ):
                raise LoopError(
                    f"generation {newest.generation}: the {role} record's training sets "
                    "differ from its manifest"
                )
            # The store may have lost the file (the worker reads it by id): the weights are
            # verified above, so write them again.
            write_checkpoint(self.run_dir, found)
            if (
                record.learner_state_hash != state_hash
                or record.run_config_hash != self.config.hash
            ):
                raise LoopError(
                    f"generation {newest.generation}: the {role} record disagrees with the state"
                )
        teams = layout.read_json(newest.path / "team-set.json")
        if team_set_hash(teams) != facts.get("team_set_manifest_hash"):
            raise LoopError(f"generation {newest.generation}: its team-set manifest differs")
        self._learner = learner
        return Frozen(
            newest.generation,
            checkpoints,
            state_hash,
            ts_hash,
            tuple(teams["teams"]),
            features_hash(self.config),
            self.config.generation.temperature_ppm,
            self.config.generation.inference_max_batch,
            self.config.generation.inference_device,
        )

    def _read_record(self, path: Path, role: str) -> CheckpointRecord:
        record = read_record(layout.read_json(path / "records" / f"{role}.json"))
        if record.role != role:
            raise LoopError(f"records/{role}.json holds a {record.role} record")
        return record

    # -- generation g --------------------------------------------------------

    def _generation(self, previous: Frozen, result: RunResult) -> Frozen:
        """The round after ``previous``. One whose games were played too early to be kept is played
        again, now that every round before it is committed: that can happen once."""
        try:
            return self._round(previous, result)
        except StandingGoneError as gone:
            sys.stderr.write(
                f"areneon loop: generation {previous.generation + 1} is played again: {gone}\n"
            )
            sys.stderr.flush()
            self._drop_upcoming(previous.generation)
            self._drop_scratch(previous.generation + 1)
            layout.discard_partials(self.run_dir)
        return self._round(previous, result)

    def _round(self, previous: Frozen, result: RunResult) -> Frozen:
        learner = self._learner
        assert learner is not None  # set by _initial or _resume
        if self.keep_records:
            keep_records(self.run_dir, previous.generation)
        plays = self._plays(previous)
        ready = self._upcoming
        if ready is not None:
            self._still_holds(ready, plays, previous.generation)
        teacher = self._teacher_set() if self.prefetch_teacher else None
        pending = None
        if teacher is not None:
            # Forked before this generation's play. From generation 2 the play session's reader
            # thread and child pipes already exist; the workers only read the teacher file.
            teacher.processes = load_workers(
                self.load_processes, self.load_auto, self.load_memory_mb
            )
            pending = teacher_prefetch.start(
                teacher,
                [
                    (
                        learner,
                        teacher_prefetch.previous_battle_steps(
                            layout.generation_dir(self.run_dir, previous.generation)
                            / "train-report.json"
                        ),
                    )
                ],
            )
        played = None
        try:
            played, self._upcoming = ready or self._begin_round(plays, previous.generation), None
            if ready is None:
                self._start_loading(played)
            if self.next_round_early:
                if ready is None:
                    self._send(played)
                if played.generation < self._last:
                    # It is played by the newest pair there is: the round in between makes the next.
                    upcoming = self._begin_round(previous, previous.generation, ahead=1)
                    self._upcoming = upcoming
                    self._start_loading(upcoming)
                    try:
                        self._send(upcoming)
                    except PlayError:
                        self._play_round(played)  # if this one has failed, that is the cause
                        raise
            played.may_train.set()  # the learner has the networks and the older pair of this round
            return self._play_and_train(previous, played, result, pending)
        finally:
            with phase_log.phase("loop", "end_loaders"):
                if played is not None:
                    played.close()
                teacher_prefetch.finish(teacher, pending)

    def _plays(self, previous: Frozen) -> Frozen:
        """The pair that plays the round after ``previous``, and the learner told so: ``previous``
        itself, or with ``ppo.rounds_behind`` the pair of so many rounds before it (the first one
        when there are not that many). That pair's checkpoints are read from the run's store."""
        learner = self._learner
        assert learner is not None
        behind = self.config.ppo.rounds_behind
        older = max(0, previous.generation - behind)
        if older == previous.generation:
            learner.play_with(None)
            return previous
        facts = layout.read_json(layout.generation_dir(self.run_dir, older) / layout.MANIFEST)
        networks = {}
        for role, name in facts["checkpoints"].items():
            try:
                data = (self.run_dir / "checkpoints" / f"{name}.safetensors").read_bytes()
                networks[role] = load_checkpoint(
                    data, self.game, name, role, configured=self.config.model
                )
            except (OSError, CheckpointFileError) as exc:
                raise LoopError(
                    f"generation {older}: its {role} checkpoint, which plays generation "
                    f"{previous.generation + 1}, cannot be read: {exc}"
                ) from exc
        learner.play_with(networks)
        return replace(previous, checkpoints=dict(facts["checkpoints"]))

    def _label_options(self) -> dict[str, Any]:
        """The class of set the run trains on, and what its config asks the loader to read."""
        ppo = self.config.ppo
        return {
            "private_pool": self.config.data_class == "private",
            "shaping": ppo.shaping is not None,
            "aux_moves": ppo.aux_moves is not None,
            "aux_opponent": ppo.aux_opponent.heads if ppo.aux_opponent is not None else (),
        }

    def _start_loading(self, played: PlayRound) -> None:
        """Start what loads the round while it is played, and trains on it once that is allowed.
        Call it before the play side is asked for the round."""
        learner = self._learner
        assert learner is not None
        if self.train_beside_checks:
            played.update = TrainAhead(learner, self.config.threads)
        with phase_log.phase("loop", "start_loaders"):
            played.early = self._early_load(played.generation, played.update, played.may_train)

    def _loaders(self, generation: int) -> Crew | None:
        """The processes that are kept for this round's loading; None: it starts its own. Two rounds
        that overlap have different ones, and they are kept in any case then: new ones would be
        forked beside the threads of the round in front."""
        if not self.keep_loaders and not self.next_round_early:
            return None
        return self._crews.setdefault(generation % 2 if self.next_round_early else 0, Crew())

    def _early_load(
        self, generation: int, ahead: TrainAhead | None, may_train: threading.Event
    ) -> EarlyLoad | None:
        """The workers that encode this generation's Episodes while it plays, when asked for."""
        if not self.early_load_workers:
            return None
        found = EarlyLoad.start(
            SpoolDirectory(layout.partial_dir(self.run_dir, generation)),
            self._encoders,
            workers=self.early_load_workers,
            limit_mb=self.early_load_mb,
            crew=self._loaders(generation),
            share=self.share_loader_memory,
            **self._label_options(),
        )
        if found is None:
            raise LoopError("early loading needs a platform with fork")
        if self.load_beside_checks:
            marker = self._played_marker(generation)
            stream = Follow(marker, marker.with_name(f".stream-g{generation:06d}.jsonl"))
            if ahead is None:
                found.follow(stream)
            else:
                word = self._finished_marker(generation)
                games = Follow(word, word.with_name(f".episode-g{generation:06d}.jsonl"))
                asked = games if self.train_before_stream else None
                over = self.hand_over_early
                found.follow(stream, ahead.begin, ahead.close, asked, over, may_train)
        return found

    def _played_marker(self, generation: int) -> Path:
        """Where the play side leaves word that a stream is written: scratch of the run."""
        return summary_dir(self.run_dir.resolve()) / f".played-g{generation:06d}.json"

    def _words_asked(self, generation: int) -> dict[str, str]:
        """What the play side is to leave word of, and where."""
        asked = {}
        if self.load_beside_checks:
            asked["played"] = str(self._played_marker(generation))
        if self.train_before_stream:
            asked["finished"] = str(self._finished_marker(generation))
        return asked

    def _finished_marker(self, generation: int) -> Path:
        """Where the play side leaves word that the last game is finished: scratch of the run."""
        return summary_dir(self.run_dir.resolve()) / f".finished-g{generation:06d}.json"

    def _play_and_train(  # noqa: PLR0915
        self,
        previous: Frozen,
        played: PlayRound,
        result: RunResult,
        pending: PendingFetch | None,
    ) -> Frozen:
        learner = self._learner
        assert learner is not None  # set by _initial or _resume
        early = played.early
        generation, work, pair, timing = played.generation, played.work, played.pair, played.timing
        with timing.phase("play"):
            self._play_round(played)
            self._take_over(played, previous.generation)
        native_summary = played.summary
        timing.play_rss = dict(getattr(self.player, "resource_usage", None) or {})
        timing.divergence = dict(getattr(self.player, "last_divergence", None) or {}) or None
        timing.inference_device = (
            dict(getattr(self.player, "last_inference_device", None) or {}) or None
        )
        timing.tensor_audit, timing.sheet_blocks = native_diagnostics(native_summary)
        timing.sheet_cost = sheet_cost(
            getattr(self.player, "last_sheet_cost", None) or {}, native_summary
        )
        self._on_stage(generation, "played")
        timed = self.profile or phase_log.enabled()
        if timed:
            stopwatch.enable()
        try:
            with timing.phase("load"):
                summary = layout.read_json(work / "generation.json")
                training_set = layout.read_json(work / "training-set.json")
                if summary.get("generation") != generation:
                    raise LoopError("the simulator side played another generation than asked")
                league = self._check_league_run(work, generation, pair, summary)
                game_manifests = self._check_game_manifests(summary, league)
                if sha256_hex(jcs(training_set)) != summary.get("training_set_hash"):
                    raise LoopError(
                        "the TrainingSet differs from the hash the simulator side reported"
                    )
                # The stream goes in by path: a generation's is over a gigabyte (#998).
                found = trajectories(
                    work / "stream.jsonl",
                    training_set,
                    self._encoders,
                    pair,
                    load_workers(self.load_processes, self.load_auto, self.load_memory_mb),
                    routed_behaviour_policy_id=(
                        None if self.native is None else routed_policy_id_of(pair)
                    ),
                    early=early,
                    **self._label_options(),
                )
                if early is not None and early.report is not None:
                    timing.early_load = early.report.record()
                    print(f"generation {generation}: {early.report.words()}", file=sys.stderr)
                labels, label_sets = self._load_labels(generation, work, summary, pair)
                teacher, label_sets = self._load_teacher(label_sets)
                if pending is not None:
                    pending.join()
            split = stopwatch.take()
            log_load_split(split)
            if self.profile:
                timing.profile = profile_record(
                    dict(getattr(self.player, "last_profile", None) or {}), split
                )
        finally:
            if timed:
                stopwatch.disable()
        if self.hash_beside_training:
            # The play has returned and the games are loaded: nobody writes those files again.
            played.hashing = TreeHash(work)
        with timing.phase("train"):
            report = self._update(generation, played.update, found, labels, teacher)
        if self.device.type == "cuda":
            timing.peak_memory = int(torch.cuda.max_memory_allocated(self.device))
            timing.peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
            # Read while the learner still holds its cache: a resident inference service shares
            # the device, and the two must fit together.
            # A diagnostic: a driver that cannot answer leaves the field out and ends nothing.
            with suppress(RuntimeError):
                free, total = torch.cuda.mem_get_info(self.device)
                timing.device_memory_at_end = {"in_use": int(total - free), "total": int(total)}
            # The tensors of a generation are on the CPU and only a minibatch is on the device:
            # give the allocator's cache back, so the next phase and any other process on the
            # device start from what is in use (#1069). It changes no value.
            torch.cuda.empty_cache()
        timing.passes = learner.last_passes()
        roles = report.roles.values()
        timing.counts = Counts(
            league.games, sum(r.steps for r in roles), sum(r.optimiser_steps for r in roles)
        )
        result.reports[generation] = report.as_dict()
        with timing.phase("write"):
            layout.write_json(work / "train-report.json", report.as_dict())
            if self.learner_shared_parts:
                layout.write_json(work / LEARNER_PATH, {"learner_shared_parts": True})
        self._on_stage(generation, "trained")
        teams = sorted(set(previous.team_hashes) | set(summary["team_hashes"]))
        sealing = Sealing(
            previous.checkpoints,
            summary["training_set_hash"],
            tuple(teams),
            summary["manifest"],
            label_set_hashes=label_sets,
            game_manifests=game_manifests,
            simulators=self._simulators(league),
        )
        return self._finish_native(
            played, self._seal(generation, work, sealing, timing, played.hashing)
        )

    def _simulators(self, league: LeagueRunRecord) -> tuple[dict[str, Any], ...] | None:
        """The generation's native simulator, with the run's passed check of it once recorded."""
        # Only the wave path audits the tensors of its native games.
        audited = self.native is None or self.native.wave
        found = native_simulators(self.config, league.native, audited=audited)
        passed = None if found is None else recorded_pass(self.run_dir)
        if found is None or passed is None:
            return found
        return tuple({**simulator, "own_model_check": passed} for simulator in found)

    def _memory_words(self) -> str:
        """What the operator can do about a learner that did not fit on the GPU."""
        mib = 1 << 20
        free, total = torch.cuda.mem_get_info(self.device)
        most = torch.cuda.max_memory_allocated(self.device) // mib
        reserved = torch.cuda.max_memory_reserved(self.device) // mib
        words = (
            f"the learner ran out of GPU memory: {torch.cuda.memory_allocated(self.device) // mib} "
            f"MiB were its own, {free // mib} of {total // mib} MiB are free; at most it had "
            f"{most} MiB in use and {reserved} MiB reserved. Nothing of the "
            "generation is committed; a resume plays it again."
        )
        if self.native is not None and self.native.workers is not None:
            words += (
                " The run's inference service stays on the same GPU while the learner trains: "
                "give it fewer game slots (--slots), or a new run's learner a smaller minibatch."
            )
        return words

    # -- native generations (N7 S7f) -----------------------------------------

    def _update(
        self,
        generation: int,
        ahead: TrainAhead | None,
        found: list[Trajectory],
        labels: list[LabelStep] | None,
        teacher: TeacherSet | None,
    ) -> TrainReport:
        """The learner's update on ``found``: the one made beside the checks, or a new one.

        Every check has passed here: the play call has returned, and these are the committed games.
        ``ahead`` undoes an update that was made from others."""
        report = None if ahead is None else ahead.report(found)
        if ahead is not None and report is not None:
            line = f"trained beside the checks in {ahead.seconds:.0f} s"
            print(f"generation {generation}: {line}", file=sys.stderr)
            return report
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        assert self._learner is not None
        try:
            return self._learner.train(found, labels, teacher)
        except torch.cuda.OutOfMemoryError as error:
            raise LearnerMemoryError(self._memory_words()) from error

    def _begin_round(self, plays: Frozen, last_committed: int, ahead: int = 0) -> PlayRound:
        """The round after ``last_committed``, or the one ``ahead`` of it, with an empty directory
        of its own."""
        generation = last_committed + 1 + ahead
        work = layout.begin_generation(self.run_dir, generation)
        return PlayRound(generation, plays, work, Timing(self.clock), last_committed)

    def _ask(self, played: PlayRound) -> PlayRequest:
        """Make the request of the round, on the standing that holds now."""
        played.teams = self._training_teams(played.last_committed)
        with phase_log.phase("loop", "play_standing"):
            native = self._native_request(played.generation, played.pair, played.last_committed)
            if self.native is not None:
                played.standing = standing_mark(self.native, self.run_dir, played.last_committed)
                played.audit, played.programs = self._audit, self._programs
        names = played.plays.checkpoints
        played.request = PlayRequest(
            played.generation, played.pair, names["preview"], names["battle"], played.work, native
        )
        return played.request

    def _send(self, played: PlayRound) -> None:
        """Ask the play side for the round without waiting for it."""
        request = self._ask(played)
        if played.ahead:
            marker = summary_dir(self.run_dir) / MARKER.format(played.generation)
            layout.write_json(marker, {"knew": played.last_committed})
        self.player.send(request)  # type: ignore[attr-defined]
        played.sent = True

    def _play_round(self, played: PlayRound) -> None:
        """Let the play side play the round on the standing that holds now, or wait for the end of
        one that was sent."""
        request = played.request or self._ask(played)
        try:
            with phase_log.phase("loop", "play_session"):
                if played.sent:
                    self.player.receive(request)  # type: ignore[attr-defined]
                else:
                    self.player.play(request)
        except Exception as play_error:
            # A generation that did not commit still leaves its events: a canary halt must survive.
            if request.native is not None:
                try:
                    assert_run_lock_held(self.run_dir)
                    recover_aborted(self.run_dir)
                except Exception as recovery:
                    # The play's own failure is what the operator must see.
                    raise play_error from recovery
            raise

    def _still_holds(self, played: PlayRound, plays: Frozen, last_committed: int) -> None:
        """Refuse the games of a round that was sent before ``last_committed`` was committed, when
        today's order would play it otherwise. What that order does before a round is done first:
        the deadline of the check with the run's own model may halt native play."""
        native = self.native
        assert native is not None  # refused without one
        assert plays.checkpoints == played.plays.checkpoints  # the newest when it was sent
        self._hold_to_check(last_committed)
        gone = None
        if standing_mark(native, self.run_dir, last_committed) != played.standing:
            gone = "the round before it changed the ledger or how the run plays"
        elif played.programs is not None and played.audit != FULL:
            now = audit_setting(self.run_dir, last_committed, played.programs, first=False)
            if now == FULL:
                gone = "after the round before it, its tensors have to be audited in full"
        if gone is not None:
            raise StandingGoneError(gone)

    def _drop_upcoming(self, last_committed: int) -> None:
        """Wait for the round that was sent ahead, if there is one, and keep what it found."""
        dropped, self._upcoming = self._upcoming, None
        if dropped is not None:
            dropped.close()
            self._play_round(dropped)
            self._settle(dropped, last_committed)
            self._drop_scratch(dropped.generation)

    def _settle(self, played: PlayRound, last_committed: int) -> dict[str, Any]:
        """Keep what a round found that was sent ahead. The run stops if native play has halted."""
        assert played.request is not None
        assert played.request.native is not None
        summary: dict[str, Any] = layout.read_json(played.request.native.summary_path)
        cause = settle_ahead(
            self.run_dir,
            summary_dir(self.run_dir),
            played.generation,
            summary,
            knew=played.last_committed,
            committed=last_committed,
        )
        if cause is not None:
            self._drop_scratch(played.generation)  # or the next start would log it again
            raise LoopError(
                f"generation {played.generation}, which was played before the one in front of it "
                f"was committed, has halted native play ({cause}). Its games are not kept and the "
                "halt is in the run's log: a resume plays on Showdown."
            )
        return summary

    def _take_over(self, played: PlayRound, last_committed: int) -> None:
        """Make the played round the one that follows ``last_committed``: what it was played on
        still holds, and its events are staged. A training teams file is recorded with it."""
        if played.ahead and self._settle(played, last_committed).get("events"):
            raise StandingGoneError("it found a difference before it knew of the round before it")
        native = self.native
        if (
            native is not None
            and standing_mark(native, self.run_dir, last_committed) != played.standing
        ):
            raise LoopError(
                f"generation {played.generation} was played on a standing that no longer holds: "
                "the run log or the ledger has changed since. Nothing of it is committed; a "
                "resume plays it again."
            )
        with phase_log.phase("loop", "play_stage"):
            self._stage_native(played)
        if self._training_teams(last_committed) != played.teams:
            raise LoopError("the training teams file changed while a generation was played")
        training_teams.record(played.work, played.teams)

    def _training_teams(self, last: int) -> str | None:
        try:
            directory = layout.generation_dir(self.run_dir, last)
            return training_teams.same_file(self.config, self.run_dir, directory)
        except training_teams.TrainingTeamsError as exc:
            raise LoopError(str(exc)) from exc

    def _revoke_difference(self, native: NativeRun, last_committed: int) -> None:
        """After a difference in the check with the run's own model: revoke what was active in it
        and taint the generations that played it, once. The answer is kept like an aborted
        generation's summary, so a crash at any point is repaired by the next start."""
        try:
            result = unrevoked_difference(self.run_dir)
            if result is None:
                return
            standing = standing_state(native, self.run_dir, last_committed)
        except (OwnModelCheckError, NativeCheckResultError, NativeStandingError) as error:
            raise LoopError(str(error)) from error
        revocation = getattr(self.player, "revocation", None)
        if revocation is None:
            raise LoopError("the play side cannot revoke what the check found")
        directory = summary_dir(self.run_dir)
        name = f"g{last_committed + 1:06d}.json"
        state_path = directory / f".state-{name}"
        layout.write_atomic(state_path, self._standing_encoder.encode(standing))
        found = revocation(state_path, result, int(time.time()))
        layout.write_atomic(directory / f".summary-{name}", jcs(found) + b"\n")
        recover_aborted(self.run_dir)

    def _native_request(
        self, generation: int, pair: str, last_committed: int
    ) -> NativeRequest | None:
        """The standing file for the play script, or None for a run with no native backend."""
        if self.native is None:
            return None
        self._hold_to_check(last_committed)
        directory = summary_dir(self.run_dir)
        directory.mkdir(exist_ok=True)
        state_path = directory / f".state-g{generation:06d}.json"
        try:
            standing = standing_state(self.native, self.run_dir, last_committed)
        except NativeStandingError as error:
            raise LoopError(str(error)) from error
        if self.native.threads is not None:
            standing["threads"] = self.native.threads
        if self.native.profile is not None and self.native.profile.writers is not None:
            standing["writers"] = self.native.profile.writers
        asked = {
            "parallel_checks": self.native.parallel_checks,
            "rescore_every_graph": self.native.rescore_every_graph,
            "writer_threads": self.native.writer_threads,
            "keep_writer_threads": self.native.keep_writer_threads,
            "early_checks": self.native.early_checks,
        }
        standing |= {name: True for name, given in asked.items() if given}
        standing |= self._words_asked(generation)
        if self.native.check_processes > 1:
            standing["check_processes"] = self.native.check_processes
        if self.native.rows_check_threads is not None:
            standing["rows_check_threads"] = self.native.rows_check_threads
        if self.native.programs is not None:
            before = self._programs
            try:
                self._programs = self.native.programs.read(
                    None if self.native.per_generation else before
                )
            except ServiceCommandError as error:
                raise LoopError(str(error)) from error
            changed = before and before.audited_code_sha256 != self._programs.audited_code_sha256
            if changed and not self._changed_during_play:  # that one was said already
                self._say_checkout_changed(f"before generation {generation}")
            self._audit = standing["audit"] = audit_setting(
                self.run_dir, last_committed, self._programs, first=not self._played_native
            )
        layout.write_atomic(state_path, self._standing_encoder.encode(standing))
        return NativeRequest(
            state_path,
            directory / f".summary-g{generation:06d}.json",
            routed_policy_id_of(pair),
            self.native.wave,
            self.native.routed,
            self.native.workers,
            self.native.threads,
            None if self.native.profile is None else self.native.profile.service_slots,
            None if self.native.profile is None else self.native.profile.service_rows,
            standing.get("writers", DEFAULT_WRITERS),
            "opponent_sheet" in self.config.raw["model"]["encoder"].get("options", {}),
            self.native.units,
            self.native.check_processes,
            rows_threads(self.native, features_hash(self.config) is not None),
            self.native.writer_threads,
            self.native.overlap,
            self.native.keep_writer_threads,
        )

    def _hold_to_check(self, last_committed: int) -> None:
        """What is due before the round after ``last_committed`` (``own_model_check``)."""
        try:
            cause = hold_to_check(self.run_dir, self.config, last_committed)
        except (OwnModelCheckError, NativeCheckRuleError) as error:
            raise LoopError(str(error)) from error
        if cause is not None:
            sys.stderr.write(f"areneon loop: {_CHECK_WORDS[cause]}\n")

    def _say_checkout_changed(self, when: str) -> None:
        """A run plays on when its checkout changes under it, but never without a word."""
        sys.stderr.write(
            f"areneon loop: WARNING: the checkout this run was started from changed {when}: the "
            "processes that were already running keep the old files and new ones read the new "
            "files, so the tensor audit is full again. Stop the run and start it again to have "
            "one version throughout.\n"
        )
        sys.stderr.flush()

    def _note_environment(self, generation: int, work: Path, request: NativeRequest) -> None:
        """A run goes on in another inference environment, but says so and records it with the
        generation. One whose generations are divided over several play units does not go on:
        their shares have equal bytes only in one environment."""
        found = find_change(self.run_dir, generation, work)
        if found is None:
            return
        change, words = found
        if request.units > 1:
            raise LoopError(
                f"generation {generation} was played in another environment than generation "
                f"{change.after_generation}: {', '.join(change.fields)} differ, and a run with "
                f"{request.units} play units keeps one environment. Nothing of the generation is "
                "committed. Start the run again on machines like the ones before."
            )
        audited = self.native is not None and self.native.programs is not None
        sys.stderr.write(
            f"areneon loop: WARNING: generation {generation} was played in another environment "
            f"than generation {change.after_generation}: {words}. The run goes on: the "
            "row-invariance check passed in the new environment"
            + (", and the tensor audit is full for five generations" if audited else "")
            + ". Playing a generation again gives equal bytes only in the environment it was "
            "played in.\n"
        )
        sys.stderr.flush()
        change.write(work)

    def _say_on_showdown(self, summary: dict[str, Any]) -> None:
        """A generation that moved the run to Showdown says so, and the decision when an audited
        one differed."""
        moved = any(
            event["kind"] == "mode" and event["backend_mode"] == "showdown"
            for event in summary["events"]
        )
        found = on_showdown(read_run_log(self.run_dir)) if moved else None
        if found is None:
            return
        words = ""
        for seen in summary.get("audit_failures", []):
            what = COMPARISONS.get(seen["comparison"], f"comparison {seen['comparison']}")
            requests = ", ".join(str(seq) for seq in seen["request_seqs"][:10])
            words += (
                f"\ngeneration {found.generation}, attempt {seen['attempt']}: the {what} of game "
                f"{seen['plan_index']}, {seen['player']}, differs at requests {requests}"
            )
        sys.stderr.write(f"areneon loop: WARNING: {found.text()}{words}\n")
        sys.stderr.flush()

    def _stage_native(self, played: PlayRound) -> None:
        """Read what the play script says it did, and stage the generation's part of it: the
        whole event chain so far (the contract's reader needs a chain from seq 0) and the native
        entities a later revocation taints. Both are part of the generation, so hashed with it."""
        generation, work = played.generation, played.work
        request = None if played.request is None else played.request.native
        if request is None:
            return
        self._played_native = True
        played.changed_during_play = self._changed_during_play = (
            played.programs is not None
            and self.native is not None
            and self.native.programs is not None
            and self.native.programs.code_digest() != played.programs.audited_code_sha256
        )
        if played.changed_during_play:
            self._say_checkout_changed("while a generation played")
        self._note_environment(generation, work, request)
        summary = layout.read_json(request.summary_path)
        assert_run_lock_held(self.run_dir)
        found_early = must_show_again(self.run_dir, summary_dir(self.run_dir), generation)
        if found_early and not summary["events"]:
            raise LoopError(
                f"generation {generation} found a difference when it was played before the one in "
                "front of it was committed, and none when it was played again. Look at "
                f"{unsettled(summary_dir(self.run_dir), generation)} and remove it to go on."
            )
        chain = [*read_run_log(self.run_dir), *summary["events"]]
        stage_events(work, chain)
        if summary.get("ledger_delta") is not None:
            layout.write_json(
                work / LEDGER_DELTA, {"after_seq": len(chain), "delta": summary["ledger_delta"]}
            )
        if summary.get("history") is not None:
            layout.write_json(work / HISTORY, summary["history"])
        played.summary = summary

    def _finish_native(self, played: PlayRound, frozen: Frozen) -> Frozen:
        """After the commit: append the staged events to the run log, then record the summary
        (audit cost and attempts: outside every hash) and drop the scratch files."""
        generation, summary = played.generation, played.summary
        if summary is None:
            return frozen
        with phase_log.phase("loop", "record_native"):
            append_committed(self.run_dir, layout.generation_dir(self.run_dir, generation))
        self._say_on_showdown(summary)
        directory = summary_dir(self.run_dir)
        if played.programs is not None:
            audit: dict[str, Any] = {"setting": played.audit, **asdict(played.programs)}
            if played.programs.played_code_sha256 != played.programs.audited_code_sha256:
                audit["checkout_changed"] = True
            if played.changed_during_play:
                audit["checkout_changed_during_play"] = True
            summary = {**summary, "audit": audit}
        layout.write_atomic(directory / f"g{generation:06d}.json", jcs(summary) + b"\n")
        lay_aside(directory, generation)
        self._drop_scratch(generation)
        return frozen

    def _drop_scratch(self, generation: int) -> None:
        for scratch in summary_dir(self.run_dir).glob(f".*-g{generation:06d}.json"):
            scratch.unlink()

    def _load_teacher(
        self, label_sets: tuple[str, ...]
    ) -> tuple[TeacherSet | None, tuple[str, ...]]:
        """The teacher's Battle steps (``ppo.imitation``, ADR-010 erratum A11.3) and the hash list
        a record names: the label sets plus the teacher set (an outside source in the registry).

        ``None`` without the block. The stream is the one ``import-teacher`` copied into the run
        directory; it is checked once through the stream reader with its manifest and the encoder
        (every refusal of the erratum is a ``LearnerDataError``), and only a light index of the
        Battle examples (byte offsets) is kept for the process: each update encodes just the
        examples it draws. A resumed run indexes again.
        """
        teacher = self._teacher_set()
        if teacher is None:
            return None, label_sets
        settings = self.config.ppo.imitation
        assert settings is not None  # a set is opened only under the block
        # The draw is encoded in the train phase: by as many workers as the load (operational).
        teacher.processes = load_workers(self.load_processes, self.load_auto, self.load_memory_mb)
        return teacher, tuple(sorted({*label_sets, settings.training_set_hash}))

    def _teacher_set(self) -> TeacherSet | None:
        """The teacher's index, opened on first use (``None`` without ``ppo.imitation``)."""
        settings = self.config.ppo.imitation
        if settings is None:
            return None
        if self._teacher is None:
            stream, manifest_path = teacher_paths(self.run_dir, settings.training_set_hash)
            if not stream.is_file() or not manifest_path.is_file():
                raise LearnerDataError(
                    "the teacher stream is not in the run directory: "
                    "run `python -m areneon_ml.loop import-teacher` first"
                )
            self._teacher = open_teacher(
                stream,
                layout.read_json(manifest_path),
                settings.training_set_hash,
                self._encoders,
            )
        return self._teacher

    def _load_labels(
        self, generation: int, work: Path, summary: dict[str, Any], pair: str
    ) -> tuple[list[LabelStep] | None, tuple[str, ...]]:
        """The usable search labels of the current and the previous aggregated generations
        (``ppo.search_distill``, ADR-026 erratum E2), and the hashes of the label sets read.

        ``None`` without the block. Before ``generation.search_labels.start_generation`` there are
        none yet (an empty list). From it, each generation's ``generation.json`` must state a
        ``search_labels`` block (hashes and counts) whose label config hash is the run config's.
        A generation in which nothing was labelled has no label files (the contract holds at least
        one example) and its block says ``labelled`` 0; one that labelled has both files, made under
        the identity its block states, and its count is the manifest's. An older generation is read
        only after its manifest verifies.
        """
        settings = self.config.ppo.search_distill
        if settings is None:
            return None, ()
        generation_settings = self.config.generation
        start = generation_settings.search_start_generation
        assert start is not None  # the config reader requires both blocks together
        if generation < start:
            return [], ()
        reader = LabelReader(
            self._encoders["battle"], settings, generation_settings.temperature_ppm
        )
        steps: list[LabelStep] = []
        hashes: set[str] = set()
        oldest = max(start, oldest_labels(generation, settings.aggregate_generations))
        for g in range(oldest, generation + 1):
            if g == generation:
                where, stated, played_by = work, summary, pair
            else:
                # An older generation is read only once its own manifest verifies (every file
                # hashes as committed), then against its own summary and its own pair.
                where = layout.generation_dir(self.run_dir, g)
                layout.verify_generation(where, g)
                stated = layout.read_json(where / "generation.json")
                played_by = layout.read_json(where / "league-run.json")["pair_policy_id"]
            try:
                block = read_label_counts(stated.get("search_labels"))
            except LabelCountsError as exc:
                raise LoopError(f"generation {g}: {exc}") from exc
            if block.search_config_hash != generation_settings.search_config_hash:
                raise LoopError(
                    f"generation {g}: generation.json does not state the run's label search "
                    "config hash and identity"
                )
            present = (where / "label-set.json").is_file(), (where / "labels.jsonl").is_file()
            if block.labelled == 0:
                # Nothing was labelled (the counts show how many decisions were selected and why
                # they were refused): no label files, and none may be there.
                if any(present):
                    raise LoopError(
                        f"generation {g}: label files exist for a generation with no label"
                    )
                continue
            if not all(present):
                raise LoopError(f"generation {g}: its label stream is missing")
            manifest = layout.read_json(where / "label-set.json")
            found = reader.read(
                where / "labels.jsonl", manifest, played_by, block.search_identity_hash
            )
            if manifest["examples"] != block.labelled:
                raise LoopError(
                    f"generation {g}: generation.json counts other labels than the manifest"
                )
            steps.extend(found.steps)
            hashes.add(sha256_hex(jcs(manifest)))
        return steps, tuple(sorted(hashes))

    def _check_league_run(
        self, work: Path, generation: int, pair: str, summary: dict[str, Any]
    ) -> LeagueRunRecord:
        """The record is this run's and generation's, and the plan's seeds are the run key's."""
        try:
            record = read_league_run_record(layout.read_json(work / "league-run.json"), self.config)
            check_generation_plan(record, layout.read_json(work / "plan.json"), self.config)
        except LeagueRecordError as exc:
            raise LoopError(f"league-run.json: {exc}") from exc
        if record.generation != generation or record.pair_policy_id != pair:
            raise LoopError("league-run.json names another generation or pair than the one played")
        if record.forfeits != summary.get("forfeits"):
            raise LoopError("league-run.json counts other forfeits than generation.json")
        if dict(record.forfeit_causes) != (summary.get("forfeit_causes") or {}):
            raise LoopError("league-run.json counts other forfeit causes than generation.json")
        return record

    def _check_game_manifests(
        self, summary: dict[str, Any], league: LeagueRunRecord
    ) -> tuple[dict[str, Any], ...] | None:
        """A mixed-format run's manifests (ADR-027 5a): ``generation.json`` and ``league-run.json``
        hold the same sorted list, the closed format's manifest among them; any other run has
        none."""
        found = summary.get("game_manifests")
        if self.config.sheet_regimes is None:
            if found is not None:
                raise LoopError(
                    "generation.json lists game_manifests, but the config has no sheet_regimes"
                )
            return None
        if found is None:
            raise LoopError("generation.json lacks game_manifests: the config has sheet_regimes")
        problem = manifests_problem(found, self.config, summary["manifest"])
        if problem is not None:
            raise LoopError(f"generation.json: {problem}")
        if league.raw.get("game_manifests") != found:
            raise LoopError("league-run.json lists other game_manifests than generation.json")
        return tuple(found)

    # -- freezing a generation -----------------------------------------------

    def _seal(
        self,
        generation: int,
        work: Path,
        sealing: Sealing,
        timing: Timing,
        hashing: TreeHash | None = None,
    ) -> Frozen:
        """Store the pair, write the learner state, records and team set, and commit.

        The run-metrics record is written last, after the commit and outside every hash
        (ADR-010 erratum A1): a crash before it loses this generation's timings only.
        """
        learner = self._learner
        assert learner is not None
        with timing.phase("write"):
            checkpoints = {
                role: write_checkpoint(
                    self.run_dir, checkpoint_bytes(learner.networks[role], self.game)
                )
                for role in ROLES
            }
            # With --next-round-early the next generation has its weights loaded already.
            ahead = self.next_round_early
            if self.early_start_check and generation < self._last and not ahead:
                # Its answer is read by the next generation, after this one is committed.
                reload = getattr(self.player, "reload", None)
                if reload is not None:
                    # A round behind, the pair this generation was made from plays the next one.
                    behind = self.config.ppo.rounds_behind and sealing.parents
                    plays = behind or checkpoints
                    reload(generation + 1, plays["preview"], plays["battle"])
            packed = pack_state(learner)
            tensors_name, sidecar_name = _learner_files(generation)
            layout.write_file(work / tensors_name, packed.tensors)
            layout.write_file(work / sidecar_name, packed.sidecar)
            manifest = team_set_manifest(sealing.teams)
            layout.write_json(work / "team-set.json", manifest)
            for role in ROLES:
                if sealing.records is not None and role in sealing.records:
                    layout.write_json(
                        work / "records" / f"{role}.json", sealing.records[role].to_json()
                    )
                    continue
                record = checkpoint_record(
                    self.config,
                    RecordFacts(
                        role=role,
                        checkpoint_id=checkpoints[role],
                        parent=None if sealing.parents is None else sealing.parents[role],
                        training_set_hashes=_record_sets(
                            sealing.training_set_hash, sealing.label_set_hashes
                        ),
                        team_set_manifest_hash=team_set_hash(manifest),
                        learner_state_hash=packed.hash,
                        encoder_version=self.encoder_version,
                        manifest=sealing.version_manifest,
                        game_manifests=sealing.game_manifests,
                        simulators=sealing.simulators,
                    ),
                )
                layout.write_json(work / "records" / f"{role}.json", record.to_json())
        self._on_stage(generation, "written")
        with timing.phase("seal"):
            layout.commit_generation(
                self.run_dir,
                generation,
                {
                    "checkpoints": checkpoints,
                    "learner_state_hash": packed.hash,
                    "training_set_hash": sealing.training_set_hash,
                    "team_set_manifest_hash": team_set_hash(manifest),
                    "run_config_hash": self.config.hash,
                    # Only with a label stream: every other run keeps its bytes.
                    **(
                        {"label_set_hashes": list(sealing.label_set_hashes)}
                        if sealing.label_set_hashes
                        else {}
                    ),
                },
                None if hashing is None else hashing.take(),
            )
        self._on_stage(generation, "committed")
        with phase_log.phase("loop", "metrics"):
            write_metrics(
                self.run_dir,
                build_metrics(
                    self.config,
                    generation,
                    timing.phase_ms,
                    timing.counts,
                    Peaks(
                        timing.peak_memory,
                        timing.peak_reserved,
                        {**timing.play_rss, "driver": self.rss_source()},
                        timing.profile,
                        timing.divergence,
                        self.learner_micro_batch,
                        timing.inference_device,
                        timing.tensor_audit,
                        timing.sheet_blocks,
                        timing.device_memory_at_end,
                        timing.passes,
                        timing.early_load,
                        self.learner_shared_parts,
                        timing.sheet_cost,
                    ),
                ),
            )
        folder = layout.generation_dir(self.run_dir, generation)
        for line in refused_games.alerts(folder, generation):
            print(line, file=sys.stderr, flush=True)
        return Frozen(
            generation,
            checkpoints,
            packed.hash,
            sealing.training_set_hash,
            sealing.teams,
            features_hash(self.config),
            self.config.generation.temperature_ppm,
            self.config.generation.inference_max_batch,
            self.config.generation.inference_device,
        )


def _record_sets(training_set_hash: str | None, label_sets: tuple[str, ...]) -> list[str]:
    """A record's ``training_set_hashes``: the PPO set and the label sets, sorted and unique."""
    held = set(label_sets)
    if training_set_hash is not None:
        held.add(training_set_hash)
    return sorted(held)


def _ancestry(run_dir: Path) -> Ancestry | None:
    try:
        return ancestry(run_dir)
    except StartPointError as exc:
        raise LoopError(f"start_from: {exc}") from exc


def sources_registry(
    run_dir: Path, *, allow_pruned: bool = False, last: int | None = None
) -> dict[str, list[str]]:
    """Training-set hash to the checkpoints that generated it (the C1/C6 checker's registry).

    Generation ``g``'s set was played by the pair frozen at ``g - 1``, or with
    ``ppo.rounds_behind`` by the one of so many generations before that. ``allow_pruned`` (read-only
    evaluation only) lets a generation older than the newest lack its bulk files. ``last`` ends the
    registry of a single lineage at an earlier generation. A run that started from a generation of
    an earlier one begins with that run's registry.
    """
    registry: dict[str, list[str]] = {}
    newest = layout.latest_complete(run_dir)
    if newest is None:
        return registry
    if "members" in newest.manifest:
        return _population_inputs(run_dir, newest, allow_pruned=allow_pruned)[1]
    before = _ancestry(run_dir)
    if before is not None:
        registry.update(before.sources)
    config = layout.read_json(run_dir / layout.CONFIG)
    behind = config["ppo"].get("rounds_behind", 0)
    frozen: list[dict[str, str]] = []
    for generation in range((newest.generation if last is None else last) + 1):
        path = layout.generation_dir(run_dir, generation)
        facts = layout.verify_without_games(
            run_dir, generation, allow_pruned=allow_pruned and generation < newest.generation
        )
        if generation == 0 and before is None:
            # A warm start's generation 0 holds the clone records: their training sets are
            # outside behaviour-cloning sources (an empty list), the teacher in the ancestry.
            for role in ROLES:
                for held in read_record(
                    layout.read_json(path / "records" / f"{role}.json")
                ).training_set_hashes:
                    registry[held] = []
        if facts["training_set_hash"] is not None:
            assert frozen  # generation 0 has no training set
            played = frozen[max(0, generation - 1 - behind)]
            registry[facts["training_set_hash"]] = sorted(played.values())
        # A label set (ADR-026 erratum E2) was played AND labelled by the same pair as the set.
        if (path / "label-set.json").is_file():
            assert frozen
            registry[sha256_hex(jcs(layout.read_json(path / "label-set.json")))] = sorted(
                frozen[-1].values()
            )
        frozen.append(dict(facts["checkpoints"]))
    # A teacher stream imported for ``ppo.imitation`` (ADR-010 erratum A11.3) is an outside
    # behaviour-cloning source, like a warm start's teacher set: it maps to no checkpoint.
    for manifest in sorted((run_dir / TEACHER_DIR).glob("*/training-set.json")):
        registry[sha256_hex(jcs(layout.read_json(manifest)))] = []
    return registry


def _population_inputs(
    run_dir: Path, newest: layout.Committed, *, allow_pruned: bool = False
) -> tuple[list[tuple[CheckpointRecord, Path]], dict[str, list[str]]]:
    """A population run's records and sources registry; every manifest is verified once."""
    try:
        manifests = verified_manifests(run_dir, newest, allow_pruned=allow_pruned)
        found = member_records(run_dir, manifests)
        return found, population_sources(manifests, found)
    except (PopulationProvenanceError, layout.RunDirError) as exc:
        raise LoopError(f"population: {exc}") from exc


def lineage_paths(run_dir: Path, newest: int) -> list[Path]:
    """The record files of a single lineage's committed generations up to ``newest``, after those
    of the earlier run it started from, if any. Each checkpoint has one."""
    before = _ancestry(run_dir)
    own = [
        layout.generation_dir(run_dir, g) / "records" / f"{role}.json"
        for g in range(newest + 1)
        for role in ROLES
    ]
    return own if before is None else [*before.records, *own]


def _lineage_records(run_dir: Path, newest: int) -> list[CheckpointRecord]:
    """The records of a single lineage's committed generations."""
    return [read_record(layout.read_json(path)) for path in lineage_paths(run_dir, newest)]


def provenance_inputs(
    run_dir: Path, *, allow_pruned: bool = False
) -> tuple[list[CheckpointRecord], dict[str, list[str]]]:
    """The records of every committed generation of a run (a population's members' included) and
    its sources registry: what the C1/C6 checker reads, for a comparison across two runs.

    ``allow_pruned`` (an operator flag of the read-only evaluation commands, never training or
    resume) lets a generation older than the newest lack its bulk files (``layout.prunable``).
    """
    newest = layout.latest_complete(run_dir)
    if newest is None:
        raise LoopError("the run directory holds no committed generation")
    if "members" in newest.manifest:
        found, registry = _population_inputs(run_dir, newest, allow_pruned=allow_pruned)
        return [record for record, _ in found], registry
    records = _lineage_records(run_dir, newest.generation)
    return records, sources_registry(run_dir, allow_pruned=allow_pruned)


def provenance_graph(run_dir: Path, *, allow_pruned: bool = False) -> ProvenanceGraph:
    """The C1/C6 provenance graph of every committed generation of a run. ``allow_pruned``: as in
    ``sources_registry``."""
    newest = layout.latest_complete(run_dir)
    if newest is None:
        raise LoopError("the run directory holds no committed generation")
    if "members" in newest.manifest:
        found, registry = _population_inputs(run_dir, newest)
        return ProvenanceGraph(
            [record for record, _ in found], registry, _tainted_checkpoints(run_dir, found)
        )
    held = [
        (read_record(layout.read_json(path)), path)
        for path in lineage_paths(run_dir, newest.generation)
    ]
    return ProvenanceGraph(
        [record for record, _ in held],
        sources_registry(run_dir, allow_pruned=allow_pruned),
        _tainted_checkpoints(run_dir, held),
    )


def _tainted_checkpoints(
    run_dir: Path, held: Iterable[tuple[CheckpointRecord, Path]]
) -> frozenset[str]:
    """The checkpoints trained on the games of a tainted, uncleared generation of the run: those
    whose record is in that generation's directory."""
    folders = [
        layout.generation_dir(run_dir, g) for g in uncleared_taints(known_events(run_dir).events)
    ]
    return frozenset(
        record.checkpoint_id
        for record, path in held
        if any(path.is_relative_to(folder) for folder in folders)
    )


def native_generations(run_dir: Path, newest: int) -> dict[int, bool]:
    """The committed generations of a single lineage with natively played games, and whether both
    records say so: a run from before the loop wrote ``simulators`` has records that do not."""
    found = {}
    for generation in range(1, newest + 1):
        directory = layout.generation_dir(run_dir, generation)
        counts = layout.read_json(directory / "league-run.json").get("native")
        if counts is not None and counts["native_games"] > 0:
            records = (directory / "records" / f"{role}.json" for role in ROLES)
            found[generation] = all("simulators" in layout.read_json(path) for path in records)
    return found


def export_provenance(run_dir: Path, out_dir: Path, adoption: bytes | None = None) -> str:
    """Write ``records/`` and ``sources.json`` into ``out_dir`` for the checkpoint CLI.

    ``adoption``: the answer that goes with a run with natively played games
    (``loop.adoption.export_run`` is the way to export one).

    Returns the registry's hash. The registry is derived from the run's own manifests here, so
    it is no longer a hand-supplied input.
    """
    newest = layout.latest_complete(run_dir)
    if newest is None:
        raise LoopError("the run directory holds no committed generation")
    if "members" in newest.manifest:
        found, sources = _population_inputs(run_dir, newest)  # each manifest verified once
        ProvenanceGraph([record for record, _ in found], sources)  # refuse a broken graph
        shutil.rmtree(out_dir, ignore_errors=True)
        (out_dir / "records").mkdir(parents=True)
        # One record per checkpoint id: the clone record every member shares is written once.
        for record, source in found:
            (out_dir / "records" / f"{record.checkpoint_id}.json").write_bytes(source.read_bytes())
        registry = jcs(sources)
        (out_dir / "sources.json").write_bytes(registry)
        _write_binding(out_dir, registry)
        return str(sha256_hex(registry))
    provenance_graph(run_dir)  # refuse a run whose records do not form a graph
    if adoption is None and native_generations(run_dir, newest.generation):
        raise LoopError("a run with natively played games is exported with its adoption answer")
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "records").mkdir(parents=True)
    for source in lineage_paths(run_dir, newest.generation):
        record = read_record(layout.read_json(source))
        (out_dir / "records" / f"{record.checkpoint_id}.json").write_bytes(source.read_bytes())
    registry = jcs(sources_registry(run_dir))
    (out_dir / "sources.json").write_bytes(registry)
    if adoption is not None:
        (out_dir / ADOPTION_NAME).write_bytes(adoption)
    _write_binding(out_dir, registry, adoption)
    digest: str = sha256_hex(registry)
    return digest


def _write_binding(out_dir: Path, registry: bytes, adoption: bytes | None = None) -> None:
    """``provenance.json``: the registry's hash and each exported record's (#853)."""
    files = {path.stem: path.read_bytes() for path in sorted((out_dir / "records").glob("*.json"))}
    (out_dir / BINDING_NAME).write_bytes(binding_bytes(files, registry, adoption))


def population_learner_steps(run_dir: Path) -> dict[str, int]:
    """Cumulative learner steps per checkpoint of a population run (ADR-010 G1 and G3b).

    A copied slot's count is its donor's plus its own (the copy takes the Adam step counts).
    Empty for a run that is not a population: its outputs keep their bytes.
    """
    newest = layout.latest_complete(run_dir)
    if newest is None or "members" not in newest.manifest:
        return {}
    try:
        return learner_steps(run_dir, verified_manifests(run_dir, newest))
    except (PopulationProvenanceError, layout.RunDirError) as exc:
        raise LoopError(f"population: {exc}") from exc
