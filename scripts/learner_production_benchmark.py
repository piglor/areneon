"""The production learner step on a cloud GPU, on synthetic data only (the Colab benchmark, #1689).

``scripts/learner_benchmark.py`` times a simplified ``Learner.train`` (no teacher draw, no frozen
anchor, no micro-batch). This module times the step a lineage run really takes: the repo's own
``Learner.train`` with the settings of the l1 lineage run (shared trunk, a warm-started Battle
network with its frozen anchor, the teacher imitation mix, value warm-up past, ``target_kl``,
two epochs of minibatches of 256 cut into micro-batches of 64), so the teacher draw (read, parse
and encode the drawn teacher examples from a stream file), the frozen scoring passes and the
micro-batched forward and backward are all in the measured step. Nothing is re-implemented: the
code under test is ``Learner.train`` and ``TeacherSet.fetch``.

The data are synthetic: the committed random-play corpus of the active format (``fixtures``),
repeated, for both the generation's decisions and the teacher's stream (written to a temporary
directory, with a manifest that says ``synthetic``). No real team, no run directory and nothing
under ``private-data/`` is read or written, nothing is downloaded and no weight or checkpoint is
written. The encoder options of the lineage run that need data the corpus does not carry (candidate
features) are not on; the model sizes are the production ones.

Swept per configuration: the data placement (``host``: every minibatch is padded and copied per
step; ``resident``: the learner's own device-resident store, ``--learner-resident-mb``) and the
teacher fetch's worker processes (``--load-processes``). Precision is fp32 unless the matrix
(``--matrix``) asks for the TF32 and bf16 measurements.

The teacher's encoded examples are cached beside the stream (``teacher_cache``): the first
``fetch`` of a stream encodes all of them and writes the cache, every later one reads only the
drawn examples. The first (warm-up) iteration of the first configuration pays that one-time build,
so keep ``--warmup`` at 1 or more for timed figures. ``--score-batch`` sets the decisions per
no-gradient scoring pass independently of the micro-batch.

The teacher's encoded examples are cached beside the stream (``teacher_cache``): the first
``fetch`` of a stream encodes all of them and writes the cache, every later one reads only the
drawn examples. The first (warm-up) iteration of the first configuration pays that one-time build,
so keep ``--warmup`` at 1 or more for timed figures. ``--score-batch`` sets the decisions per
no-gradient scoring pass independently of the micro-batch.

Each configuration reports the median seconds per generation-sized set, decisions per second, GPU
utilisation, peak memory and, from separate profiled runs, a phase split taken with device
synchronised timers (the synchronising slows the step, so the split is a share of that run's own
total, not of the median above).

The Colab notebook (``notebooks/learner-production-benchmark.ipynb``) pins the commit it runs in
its first cell. ``python -m scripts.learner_production_benchmark --help``, from the repo root, runs
the same sweep.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import functools
import gc
import hashlib
import json
import math
import os
import random
import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner import trainer
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import LearnerDataError, Step, Trajectory
from areneon_ml.learner.imitation import (
    DrawStream,
    TeacherSet,
    check_teacher_manifest,
    open_teacher,
)
from areneon_ml.learner.ppo import temper
from areneon_ml.learner.trainer import Learner, TrainReport, configure_learner, to_device
from areneon_ml.model.batch import ResidentQueries, collate
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, PolicyNetwork, PolicyOutput, init_network
from areneon_ml.model.options import sheet_set
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_benchmark as base
from scripts import learner_benchmark_matrix as matrix
from tests.ml.learner.support import episode_lines, stream_of
from tests.ml.model.support import RANDOM, SAMPLES

ROOT = base.ROOT
BenchmarkError = base.BenchmarkError
RESULT_FORMAT = 1
PLACEMENTS = base.PLACEMENTS
#: ``fp32`` is the learner as it is; ``tf32`` lets float32 matmuls and convolutions use TF32 tensor
#: cores; ``bf16`` runs ``Learner.train`` under bfloat16 autocast. The last two are measurements:
#: the learner's own default never changes.
PRECISIONS = matrix.PRECISIONS

#: The settings of the l1 lineage run's learner that the step's cost depends on (the run config
#: of ``public-l1-lineage-001``, the ``ppo`` block; ``epochs`` and ``minibatch_size`` are the
#: sweep's own arguments, defaulting to the values here). ``imitation.training_set_hash`` is filled
#: from the synthetic teacher stream.
PRODUCTION_PPO: dict[str, Any] = {
    "epochs": 2,
    "minibatch_size": 256,
    "learning_rate_micro": 150,
    "discount_micro": 1000000,
    "gae_lambda_micro": 950000,
    "clip_micro": 200000,
    "value_coef_micro": 500000,
    "entropy_coef_micro": 10000,
    "max_grad_norm_micro": 500000,
    "adam_beta1_micro": 900000,
    "adam_beta2_micro": 999000,
    "adam_eps_nano": 10,
    "normalize_advantages": True,
    "value_warmup": {"generations": 2},
    "anchor": {
        "kl_micro": 100000,
        "schedule": {"kind": "linear", "final_micro": 0, "generations": 8},
    },
    "target_kl_micro": 100000,
    "imitation": {
        "coef_micro": 100000,
        "share_ppm": 250000,
        "schedule": {"kind": "constant"},
    },
}
#: The run config the ``md`` recipe takes its ``ppo``, ``learner`` and ``model`` blocks from: the
#: M-D run's, which trains two fresh networks and has no anchor, no teacher and no shared trunk.
MD_CONFIG = base.MD_CONFIG
RECIPES = ("lineage", "md")
#: The warm start the lineage run's config names; a placeholder id here (no checkpoint is read:
#: the networks are seeded and the anchor is a second copy of the Battle network).
WARM_START = {"battle": "b" * 64}
#: The update index the learner is set to, so the value warm-up is over, as in the lineage run at
#: generation 300 (``Learner.generation`` is the learner's own counter).
PRODUCTION_GENERATION = 300
#: The ``--learner-micro-batch`` of a production run: the whole minibatch in one chunk. On an L4
#: (24 GB) it trained 1.9 times as fast as 64 with an update equal to 64's (policy KL 6e-8).
MICRO_BATCH = 256
#: The teacher examples' policy id: a scripted-teacher shape (``<name>@<version>``).
TEACHER_POLICY = "random-play-corpus@v1"
#: Phases of the split, in the order they are reported; ``other`` is what the rest of the step took
#: (advantages, tables, reports, Python between calls).
PHASES = (
    "teacher_fetch",
    "teacher_frozen_ce",
    "scoring_passes",
    "forward_loss",
    "backward",
    "collate_copy",
    "optimiser",
)
#: What must be equal for an earlier run's result to stand for this one's (``run_matrix``).
STAMPED_FACTS = ("commit", "gpu_name", "driver_version", "torch", "cuda", "device")
#: The statuses of a case or pair that was really measured. Running out of memory is a finding; a
#: case skipped for time, one the device cannot run and an error are none, and are tried again.
MEASURED = ("ok", "resident_over_budget", "out_of_memory")
#: The directory name the benchmark never touches.
PRIVATE_DIRECTORY = "private-data"


# ---------------------------------------------------------------- synthetic-only guard


def refuse_private_path(path: Path, root: Path = ROOT) -> None:
    """Refuse a path under ``private-data/`` (the repo's, or any directory of that name)."""
    resolved = path.resolve()
    private = (root / PRIVATE_DIRECTORY).resolve()
    if private in (resolved, *resolved.parents) or PRIVATE_DIRECTORY in resolved.parts:
        raise BenchmarkError("the benchmark never reads or writes under private-data/")


def refuse_unless_synthetic(manifest: dict[str, Any]) -> None:
    """The teacher manifest must be a synthetic scripted-teacher set (the learner's own rule)."""
    try:
        check_teacher_manifest(manifest, None)
    except LearnerDataError as error:
        raise BenchmarkError(f"the benchmark's teacher data must be synthetic: {error}") from error


def refuse_unless_corpus(paths: Sequence[Path], root: Path = ROOT) -> None:
    """Every source file of the synthetic data lies in the committed fixtures."""
    fixtures = (root / "fixtures").resolve()
    if not paths or any(fixtures not in p.resolve().parents for p in paths):
        raise BenchmarkError("the synthetic data come from the committed fixtures only")


# ---------------------------------------------------------------- the inputs


@dataclasses.dataclass(frozen=True)
class Inputs:
    """What every configuration of a sweep shares: the generation's set and the teacher."""

    game: GameData
    steps: list[Trajectory]
    per_role: dict[str, int]
    teacher: TeacherSet
    teacher_hash: str
    teacher_examples: int


def teacher_examples_for(
    steps: Sequence[Trajectory], share_ppm: int, available: int | None = None
) -> int:
    """How many Battle examples the teacher stream holds: twice what one update draws, so the
    draw is a real subset (``available`` overrides)."""
    battle = sum(len(t.steps) for t in steps if t.role == "battle")
    drawn = share_ppm * battle // 1_000_000
    return available if available is not None else max(2 * drawn, 1)


def teacher_stream(
    battle_target: int, seed: int = 0, sheets: GameData | None = None
) -> tuple[str, dict[str, Any], list[Path]]:
    """The text and manifest of a synthetic teacher stream of at least ``battle_target`` Battle
    examples: the random-play corpus from both seats, repeated, each repeat its own Episodes. With
    ``sheets`` (the game data of a model with the opponent sheet) every example carries a
    synthetic sheet block (``base.with_sheets``)."""
    refuse_unless_corpus(RANDOM)
    picker = random.Random(seed)
    base_examples = [
        example
        for index in range(len(RANDOM))
        for player in ("p1", "p2")
        for example in episode_lines(index, player, picker)
    ]
    per_pass = sum(1 for e in base_examples if e["observation"]["kind"] == "battle")
    if per_pass == 0:
        raise BenchmarkError("the synthetic corpus gave no Battle decisions")
    examples: list[dict[str, Any]] = []
    for k in range(math.ceil(battle_target / per_pass)):
        for example in base_examples:
            copied = copy.deepcopy(example)
            copied["episode_hash"] = hashlib.sha256(
                f"{example['episode_hash']}#{k}".encode()
            ).hexdigest()
            examples.append(copied)
    if sheets is not None:
        examples = base.with_sheets(sheets, examples)
    text, manifest = stream_of(examples, TEACHER_POLICY)
    return text, manifest, list(RANDOM)


def build_inputs(
    model: str,
    decisions: int,
    directory: Path,
    teacher_examples: int | None = None,
    recipe: str = "lineage",
) -> Inputs:
    """The generation's encoded set and the teacher's stream (written under ``directory``)."""
    refuse_private_path(directory)
    config = base.benchmark_config(
        model, PRODUCTION_PPO["minibatch_size"], 1, "cpu", source=recipe_config(recipe)
    )
    game = GameData.from_table(json.loads(engine_data_path(ACTIVE_FORMAT).read_text()))
    steps, per_role = base.synthetic_set(config, game, decisions)
    count = teacher_examples_for(steps, PRODUCTION_PPO["imitation"]["share_ppm"], teacher_examples)
    sheets = game if sheet_set(config.model.encoder.options) is not None else None
    text, manifest, _ = teacher_stream(count, sheets=sheets)
    refuse_unless_synthetic(manifest)
    stream = directory / "teacher.jsonl"
    stream.write_text(text)
    digest = sha256_hex(jcs(manifest))
    encoders = {role: Encoder(game, config.model.encoder) for role in ROLES}
    teacher = open_teacher(stream, manifest, digest, encoders)  # the full pass, untimed
    return Inputs(game, steps, per_role, teacher, digest, len(teacher))


def recipe_config(recipe: str) -> str:
    """The committed run config a recipe's sizes and learner block come from."""
    return MD_CONFIG if recipe == "md" else base.PUBLIC_CONFIG


def recipe_ppo(recipe: str, root: Path = ROOT) -> dict[str, Any]:
    """The ``ppo`` block of a recipe, a copy."""
    if recipe == "md":
        ppo: dict[str, Any] = json.loads((root / MD_CONFIG).read_text(encoding="utf-8"))["ppo"]
        return ppo
    return copy.deepcopy(PRODUCTION_PPO)


def production_config(  # noqa: PLR0913, PLR0917
    model: str,
    minibatch: int,
    epochs: int,
    device: str,
    teacher_hash: str,
    root: Path = ROOT,
    recipe: str = "lineage",
) -> RunConfig:
    """The lineage run's learner config on the repo's model sizes (``model="public"``) or the tiny
    sample's: shared trunk, warm start, anchor, imitation, only the minibatch, epochs and device
    set for the measurement. The ``md`` recipe takes ``ppo``, ``learner`` and ``model`` from
    ``MD_CONFIG`` (a tiny model keeps its own sizes)."""
    if recipe not in RECIPES:
        raise BenchmarkError(f"the recipe is one of {RECIPES}, not {recipe!r}")
    raw = json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
    source = recipe_config(recipe)
    raw["model"] = base.model_block(model, raw["model"], root, source)
    if base.MODELS[model][0] == "public":
        committed = json.loads((root / source).read_text(encoding="utf-8"))
        raw["learner"] = committed["learner"]
    if recipe == "md":
        raw["ppo"] = recipe_ppo(recipe, root)
    else:
        raw["model"] = {**raw["model"], "options": {"shared_trunk": True}}
        raw["ppo"] = recipe_ppo(recipe, root)
        raw["ppo"]["imitation"]["training_set_hash"] = teacher_hash
        raw["warm_start"] = dict(WARM_START)
    raw["ppo"]["minibatch_size"] = minibatch
    raw["ppo"]["epochs"] = epochs
    raw["learner"] = {**raw["learner"], "device": device}
    return read_run_config(raw)


def build_learner(  # noqa: PLR0913, PLR0917
    config: RunConfig,
    game: GameData,
    device: torch.device,
    micro_batch: int | None,
    resident_bytes: int | None,
    score_batch: int | None = None,
    prefetch: bool = False,
    fused_adam: bool = False,
    cuda_graphs: bool = False,
    graph_scoring: bool = True,
) -> Learner:
    """A seeded learner as the loop builds one: both networks, the frozen anchor of the warm-started
    Battle network, the micro-batch and the resident budget, at the lineage run's update index."""
    seeds = {"preview": config.init_preview, "battle": config.init_battle}
    networks = {r: init_network(r, game, config.model, seeds[r]) for r in ROLES}
    anchored = sorted(WARM_START) if config.ppo.anchor is not None else []
    anchors: dict[str, PolicyNetwork] = {
        role: init_network(role, game, config.model, seeds[role]) for role in anchored
    }
    learner = Learner(
        config,
        networks,
        device,
        anchors or None,
        micro_batch,
        resident_bytes,
        score_batch,
        prefetch=prefetch,
        fused_adam=fused_adam,
        cuda_graphs=cuda_graphs,
        graph_scoring=graph_scoring,
    )
    learner.generation = PRODUCTION_GENERATION
    return learner


# ---------------------------------------------------------------- precision and the teacher cache


def precision_supported(precision: str, device: torch.device) -> bool:
    """Whether ``device`` can run ``precision``: TF32 needs a CUDA device of compute capability 8
    or more, bf16 needs native bf16 on a CUDA device (anything on the CPU)."""
    if precision == "tf32":
        return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8  # noqa: PLR2004
    return base.precision_supported(precision, device)


@contextlib.contextmanager
def precision_context(precision: str, device: torch.device) -> Iterator[None]:
    """Run the block in ``precision`` and leave the process-wide matmul settings as they were."""
    if precision not in PRECISIONS:
        raise BenchmarkError(f"the precision is one of {PRECISIONS}, not {precision!r}")
    if precision == "bf16":
        # The networks' outputs are widened to float32, as mixed-precision training does with the
        # loss inputs: the matmuls run in bf16, the loss and the stored log-probabilities do not.
        forward = PolicyNetwork.forward

        def widened(self: PolicyNetwork, batch: Any) -> PolicyOutput:
            out = forward(self, batch)
            return PolicyOutput(out.logits.float(), out.value.float())

        PolicyNetwork.forward = widened  # type: ignore[method-assign]
        try:
            # The weight-cast cache lives as long as the autocast block, which here spans every
            # optimiser step of the update: left on, the forward keeps reading the bf16 copies of
            # the weights from before the first step, so the policy never moves in the loss.
            with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
                yield
        finally:
            PolicyNetwork.forward = forward  # type: ignore[method-assign]
    elif precision == "tf32":
        matmul, cudnn = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(matmul)
            torch.backends.cudnn.allow_tf32 = cudnn
    else:
        yield


def uncached_teacher(teacher: TeacherSet) -> TeacherSet:
    """The same teacher stream without its encoded-example cache: every fetch reads and encodes
    from the stream, as a run did before the cache. The original keeps its cache."""
    plain = copy.copy(teacher)
    plain._cache_key = None
    plain._cache = None
    plain._ready = {}
    return plain


# ---------------------------------------------------------------- the phase split


class PhaseTimer:
    """Exclusive, device-synchronised phase clocks.

    ``enter``/``leave`` nest: while an inner phase runs the outer one is paused, so the phases
    partition the time spent inside a named call and a phase is never counted twice. The device
    is synchronised at every boundary so asynchronous kernels land in the phase that launched them.
    """

    def __init__(
        self, device: torch.device, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.device = device
        self.clock = clock
        self.totals: dict[str, float] = defaultdict(float)
        self._stack: list[list[Any]] = []

    def _now(self) -> float:
        base._synchronise(self.device)
        return self.clock()

    def enter(self, name: str) -> None:
        now = self._now()
        if self._stack:
            outer = self._stack[-1]
            self.totals[outer[0]] += now - outer[1]
        self._stack.append([name, now])

    def leave(self) -> None:
        now = self._now()
        name, mark = self._stack.pop()
        self.totals[name] += now - mark
        if self._stack:
            self._stack[-1][1] = now

    def wrap(self, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(function)
        def timed(*args: Any, **kwargs: Any) -> Any:
            self.enter(name)
            try:
                return function(*args, **kwargs)
            finally:
                self.leave()

        return timed


class TimedTeacher:
    """The teacher source with its ``fetch`` (read, parse, encode) timed as one phase, and what
    the fetch's time went to (``detail``): the Python garbage collections that ran inside it (per
    generation, and their seconds), the process CPU seconds it used (well below the phase's own
    seconds means waiting, e.g. on reads) and the objects the collector tracked as it began (the
    fetch makes many small objects, so its collections cost what else the process keeps alive)."""

    def __init__(self, source: TeacherSet, timer: PhaseTimer) -> None:
        self.source = source
        self.timer = timer
        self.detail: dict[str, Any] = {
            "gc_collections": [0, 0, 0],
            "gc_seconds": 0.0,
            "cpu_seconds": 0.0,
            "tracked_objects": 0,
        }

    def __len__(self) -> int:
        return len(self.source)

    def fetch(self, indices: Sequence[int]) -> tuple[Step, ...]:
        self.detail["tracked_objects"] = len(gc.get_objects())
        started: list[float] = []

        def count(phase: str, info: dict[str, Any]) -> None:
            if phase == "start":
                started.append(time.perf_counter())
            elif started:
                self.detail["gc_collections"][info["generation"]] += 1
                self.detail["gc_seconds"] += time.perf_counter() - started.pop()

        self.timer.enter("teacher_fetch")
        gc.callbacks.append(count)
        cpu = time.process_time()
        try:
            return self.source.fetch(indices)
        finally:
            self.detail["cpu_seconds"] += time.process_time() - cpu
            gc.callbacks.remove(count)
            self.timer.leave()


def _targets() -> list[tuple[Any, str, str]]:
    """(owner, attribute, phase) of every call the split times."""
    return [
        (Learner, "_imitation_eval", "teacher_frozen_ce"),
        (Learner, "_score", "scoring_passes"),
        (Learner, "_anchor_scores", "scoring_passes"),
        (Learner, "_uniform_frozen", "scoring_passes"),
        (Learner, "_minibatch_loss", "forward_loss"),
        (torch.autograd, "backward", "backward"),
        (Learner, "_resident", "collate_copy"),
        (ResidentQueries, "gather", "collate_copy"),
        (trainer, "collate", "collate_copy"),
        (trainer, "to_device", "collate_copy"),
        (torch.nn.utils, "clip_grad_norm_", "optimiser"),
        (torch.optim.Optimizer, "zero_grad", "optimiser"),
        (torch.optim.Adam, "step", "optimiser"),
    ]


@contextlib.contextmanager
def timed_phases(timer: PhaseTimer) -> Iterator[None]:
    """Run the block with the learner's own calls wrapped in ``timer``'s phases (and unwrapped
    after, even on an error). The wrapped calls do the same work and return the same values."""
    patched: list[tuple[Any, str, Any]] = []
    try:
        for owner, attribute, phase in _targets():
            original = getattr(owner, attribute)
            patched.append((owner, attribute, original))
            setattr(owner, attribute, timer.wrap(phase, original))
        yield
    finally:
        for owner, attribute, original in reversed(patched):
            setattr(owner, attribute, original)


def profile_step(
    train: Callable[[TeacherSet | TimedTeacher], TrainReport],
    teacher: TeacherSet,
    device: torch.device,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """One ``train`` call under the phase timers: the total and the seconds of every phase.

    ``other`` is the total minus the named phases. Every figure is of this one synchronised run.
    """
    timer = PhaseTimer(device, clock)
    timed_teacher = TimedTeacher(teacher, timer)
    with timed_phases(timer):
        base._synchronise(device)
        started = clock()
        train(timed_teacher)
        base._synchronise(device)
        total = clock() - started
    phases = {name: timer.totals.get(name, 0.0) for name in PHASES}
    phases["other"] = total - sum(phases.values())
    return {
        "total_seconds": total,
        "phase_seconds": phases,
        "phase_share": {k: v / total if total > 0 else 0.0 for k, v in phases.items()},
        "teacher_fetch_detail": timed_teacher.detail,
    }


def median_split(profiles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The per-phase median of several profiled runs (and of their totals)."""
    names = [*PHASES, "other"]
    seconds = {n: statistics.median(p["phase_seconds"][n] for p in profiles) for n in names}
    total = statistics.median(p["total_seconds"] for p in profiles)
    return {
        "profile_runs": len(profiles),
        "profile_total_seconds": total,
        "phase_seconds": seconds,
        "phase_share": {n: (s / total if total > 0 else 0.0) for n, s in seconds.items()},
        # the last profiled run's (each run fetches once)
        "teacher_fetch_detail": profiles[-1].get("teacher_fetch_detail"),
    }


# ---------------------------------------------------------------- measuring


def measure(  # noqa: PLR0913
    *,
    inputs: Inputs,
    model: str,
    minibatch: int,
    epochs: int,
    placement_name: str,
    load_processes: int,
    micro_batch: int | None,
    resident_mb: int,
    device_name: str,
    iterations: int,
    warmup: int,
    profile_runs: int,
    clock: Callable[[], float] = time.perf_counter,
    score_batch: int | None = None,
    precision: str = "fp32",
    teacher_cache: bool = True,
    prefetch: bool = False,
    fused_adam: bool = False,
    cuda_graphs: bool = False,
    graph_scoring: bool = True,
    recipe: str = "lineage",
) -> dict[str, Any]:
    """One configuration on a fresh seeded learner: timed, then profiled; an out-of-memory
    on the device is a result, and so is a precision the device cannot run. With
    ``cuda_graphs`` the entry carries what the graphs did (captures, replays, eager steps, the
    same for the scoring passes, and the type of a failed capture); ``graph_scoring`` off
    captures the micro-batch steps alone."""
    if precision not in PRECISIONS:
        raise BenchmarkError(f"the precision is one of {PRECISIONS}, not {precision!r}")
    if placement_name not in PLACEMENTS:
        raise BenchmarkError(f"the placement is one of {PLACEMENTS}, not {placement_name!r}")
    if load_processes < 1:
        raise BenchmarkError("load_processes must be at least 1")
    config = production_config(
        model, minibatch, epochs, device_name, inputs.teacher_hash, recipe=recipe
    )
    device = configure_learner(config)
    entry: dict[str, Any] = {
        "recipe": recipe,
        "model": model,
        "minibatch_size": minibatch,
        "micro_batch": micro_batch,
        "score_batch": score_batch,
        "prefetch": prefetch,
        "fused_adam": fused_adam,
        "cuda_graphs": cuda_graphs,
        "graph_scoring": graph_scoring,
        "graph_stats": None,
        "epochs": epochs,
        "placement": placement_name,
        "load_processes": load_processes,
        "precision": precision,
        "teacher_cache": teacher_cache,
        "resident_budget_bytes": resident_mb << 20 if placement_name == "resident" else None,
        "run_config_hash": config.hash,
    }
    if not precision_supported(precision, device):
        entry["status"] = "unsupported"
        return entry
    learner: Learner | None = None
    teacher_set = inputs.teacher if teacher_cache else uncached_teacher(inputs.teacher)
    try:
        learner = build_learner(
            config,
            inputs.game,
            device,
            micro_batch,
            resident_mb << 20 if placement_name == "resident" else None,
            score_batch,
            prefetch,
            fused_adam,
            cuda_graphs,
            graph_scoring,
        )
        teacher_set.processes = load_processes

        def train_step(teacher: Any = teacher_set) -> TrainReport:
            assert learner is not None
            with precision_context(precision, device):
                drawn = teacher if config.ppo.imitation is not None else None
                return learner.train(inputs.steps, None, drawn)

        entry |= base.time_iterations(
            train_step,
            device,
            iterations,
            warmup,
            clock=clock,
            meter=base.cuda_meter(device),
        )
        entry["teacher_cache_active"] = teacher_set._cache is not None
        entry["resident_bytes_used"] = learner._resident_used if learner.resident_bytes else None
        entry["status"] = (
            "resident_over_budget"
            if placement_name == "resident" and not entry["resident_bytes_used"]
            else "ok"
        )
        profiles = [
            profile_step(train_step, teacher_set, device, clock=clock) for _ in range(profile_runs)
        ]
        if profiles:
            entry |= median_split(profiles)
        stats = learner.graph_stats
        entry["graph_stats"] = None if stats is None else stats.as_dict()
    except torch.cuda.OutOfMemoryError:
        entry["status"] = "out_of_memory"
    finally:
        learner = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return entry


def environment(device: torch.device, commit: str) -> dict[str, Any]:
    """The machine's facts; the CPU count matters here because the teacher fetch is CPU work."""
    facts = base.environment(device, commit)
    facts["cpu_count"] = os.cpu_count()
    facts["cpu_affinity_count"] = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    facts["torch_threads"] = torch.get_num_threads()
    return facts


# ---------------------------------------------------------------- the equivalence mode


@dataclasses.dataclass(frozen=True)
class Variant:
    """One configuration of the learner step to compare: micro-batch and scoring batch."""

    micro_batch: int | None
    score_batch: int | None
    precision: str = "fp32"
    #: ``+prefetch``: copy the next chunk on a side stream (bit-identical, CUDA only).
    prefetch: bool = False
    #: ``+fused``: the fused Adam kernel (rounds differently from the default).
    fused_adam: bool = False
    #: ``+graphs``: the CUDA graph replay of the micro-batch steps and the scoring passes
    #: (bit-identical, CUDA only); ``+stepgraphs``: of the micro-batch steps alone.
    cuda_graphs: bool = False
    graph_scoring: bool = True


def parse_variant(text: str) -> Variant:
    """``64``, ``64:1024`` (micro-batch, then scoring batch) or ``none`` for the unset value, each
    optionally followed by ``@fp32``, ``@tf32`` or ``@bf16`` (default ``fp32``), then by
    ``+prefetch``, ``+fused`` and/or one of ``+graphs`` and ``+stepgraphs``
    (``64@bf16+prefetch+fused``)."""
    head, *flags = text.split("+")
    if not set(flags) <= {"prefetch", "fused", "graphs", "stepgraphs"}:
        raise BenchmarkError(
            f"a variant's options are +prefetch, +fused and +graphs or +stepgraphs, not {flags}"
        )
    if {"graphs", "stepgraphs"} <= set(flags):
        raise BenchmarkError("a variant takes one of +graphs and +stepgraphs")
    body, *tail = head.split("@")
    if len(tail) > 1 or (tail and tail[0] not in PRECISIONS):
        raise BenchmarkError(f"a variant ends in @{'|@'.join(PRECISIONS)} or nothing, not {text!r}")
    parts = body.split(":")
    if not 1 <= len(parts) <= 2:  # noqa: PLR2004
        raise BenchmarkError(f"a variant is MICRO or MICRO:SCORE, not {text!r}")
    try:
        values = [None if p.lower() == "none" else int(p) for p in parts]
    except ValueError as error:
        raise BenchmarkError(f"a variant is made of integers or none, not {text!r}") from error
    second = values[1] if len(values) > 1 else None
    return Variant(
        values[0],
        second,
        tail[0] if tail else "fp32",
        "prefetch" in flags,
        "fused" in flags,
        "graphs" in flags or "stepgraphs" in flags,
        "stepgraphs" not in flags,
    )


def probe_steps(inputs: Inputs, config: RunConfig, size: int) -> tuple[Step, ...]:
    """Held-out decisions: teacher examples the update's draw does not take (all of them if the
    draw takes every one), at most ``size``. A config with no teacher draws none of them."""
    settings = config.ppo.imitation
    if settings is None:
        return inputs.teacher.fetch(range(min(size, len(inputs.teacher))))
    battle = sum(len(t.steps) for t in inputs.steps if t.role == "battle")
    available = len(inputs.teacher)
    taken = set(
        DrawStream(config.learner_seed, PRODUCTION_GENERATION).draw(
            available, settings.steps(battle, available)
        )
    )
    rest = [i for i in range(available) if i not in taken] or list(range(available))
    return inputs.teacher.fetch(rest[:size])


def probe_outputs(
    learner: Learner, steps: Sequence[Step]
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """The Battle network's tempered log-probabilities over each probe decision's real candidates
    (one float64 vector per decision) and its value of each, no gradient."""
    network = learner.networks["battle"]
    tau = learner.config.generation.temperature_ppm
    rows: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    network.eval()
    with torch.no_grad():
        for start in range(0, len(steps), 256):
            batch = to_device(
                collate([s.query for s in steps[start : start + 256]]), learner.device
            )
            out = network(batch)
            floor = torch.finfo(torch.float32).min
            logp = torch.log_softmax(
                temper(out.logits, tau).masked_fill(~batch.cand_mask, floor), dim=-1
            ).double()
            for row, mask in zip(logp.cpu(), batch.cand_mask.cpu(), strict=True):
                rows.append(row[mask])
            values.append(out.value.double().cpu())
    return rows, torch.cat(values)


def policy_distance(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> dict[str, float]:
    """KL(a || b) per decision (mean and max) and the share of decisions with the same top-1."""
    kl = torch.stack([(x.exp() * (x - y)).sum() for x, y in zip(a, b, strict=True)]).clamp_min(0.0)
    same = sum(int(x.argmax() == y.argmax()) for x, y in zip(a, b, strict=True))
    return {
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "top1_agreement": same / len(a),
    }


def parameter_distance(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], start: dict[str, torch.Tensor]
) -> dict[str, float]:
    """Relative differences of two updated parameter sets: per tensor ``|a-b| / |a|`` (and
    ``|a-b| / |a-start|``, the difference against how far the update moved), max and mean over the
    tensors, and the largest absolute element difference."""
    rel: list[float] = []
    against_move: list[float] = []
    largest = 0.0
    for name, tensor in a.items():
        x, y, z = tensor.double(), b[name].double(), start[name].double()
        diff = float((x - y).norm())
        rel.append(diff / max(float(x.norm()), 1e-30))
        moved = float((x - z).norm())
        if moved > 0:
            against_move.append(diff / moved)
        if x.numel():
            largest = max(largest, float((x - y).abs().max()))
    return {
        "relative_max": max(rel),
        "relative_mean": statistics.fmean(rel),
        "relative_to_update_max": max(against_move, default=0.0),
        "relative_to_update_mean": statistics.fmean(against_move) if against_move else 0.0,
        "max_abs_element": largest,
    }


def _floats(learner: Learner) -> dict[str, torch.Tensor]:
    return {
        f"{role}.{name}": tensor.detach().clone().cpu()
        for role in ROLES
        for name, tensor in learner.networks[role].state_dict().items()
        if tensor.is_floating_point()
    }


def equivalence(  # noqa: PLR0913
    *,
    inputs: Inputs,
    model: str,
    minibatch: int,
    epochs: int,
    device_name: str,
    first: Variant,
    second: Variant,
    load_processes: int = 1,
    probe: int = 512,
    recipe: str = "lineage",
) -> dict[str, Any]:
    """One ``Learner.train`` under each variant from the same initial weights, data and seeds, and
    how far apart the two updated networks are, set against how far one update moves the policy."""
    config = production_config(
        model, minibatch, epochs, device_name, inputs.teacher_hash, recipe=recipe
    )
    device = configure_learner(config)
    inputs.teacher.processes = load_processes
    held_out = probe_steps(inputs, config, probe)
    runs = []
    for variant in (first, second):
        learner = build_learner(
            config,
            inputs.game,
            device,
            variant.micro_batch,
            None,
            variant.score_batch,
            variant.prefetch,
            variant.fused_adam,
            variant.cuda_graphs,
            variant.graph_scoring,
        )
        start_params = _floats(learner)
        start_rows, start_values = probe_outputs(learner, held_out)
        with precision_context(variant.precision, device):
            learner.train(
                inputs.steps, None, inputs.teacher if config.ppo.imitation is not None else None
            )
        rows, values = probe_outputs(learner, held_out)
        runs.append((start_params, start_rows, start_values, _floats(learner), rows, values))
    (p0, r0, v0, pa, ra, va), (p1, _r1, _v1, pb, rb, vb) = runs
    if p0.keys() != p1.keys() or any(not torch.equal(p0[k], p1[k]) for k in p0):
        raise BenchmarkError("the two variants did not start from the same weights")
    return {
        "result_format": RESULT_FORMAT,
        "variants": [dataclasses.asdict(first), dataclasses.asdict(second)],
        "probe_decisions": len(held_out),
        "bit_identical": pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa),
        "parameters": parameter_distance(pa, pb, p0),
        "policy_between_variants": policy_distance(ra, rb),
        "value_mse_between_variants": float(((va - vb) ** 2).mean()),
        "policy_start_to_end": {
            "first": policy_distance(r0, ra),
            "second": policy_distance(r0, rb),
        },
        "value_mse_start_to_end": {
            "first": float(((v0 - va) ** 2).mean()),
            "second": float(((v0 - vb) ** 2).mean()),
        },
        "environment": environment(device, base.head_commit()),
    }


def run_sweep(  # noqa: PLR0913
    *,
    commit: str,
    device_name: str = "cuda",
    model: str = "public",
    placements: Sequence[str] = PLACEMENTS,
    load_processes: Sequence[int] = (1, 4),
    minibatch: int = PRODUCTION_PPO["minibatch_size"],
    epochs: int = PRODUCTION_PPO["epochs"],
    micro_batch: int | None = MICRO_BATCH,
    resident_mb: int = 8192,
    decisions: int = 9654,
    teacher_examples: int | None = None,
    iterations: int = 3,
    warmup: int = 1,
    profile_runs: int = 1,
    budget_seconds: float | None = None,
    work_dir: Path | None = None,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[dict[str, Any]], None] = lambda _entry: None,
    score_batch: int | None = None,
    prefetch: bool = False,
    fused_adam: bool = False,
) -> dict[str, Any]:
    """The sweep over data placement and fetch workers; the results record, ready to write.

    Configurations still waiting when ``budget_seconds`` has passed are recorded as skipped.
    """
    if work_dir is not None:
        refuse_private_path(work_dir)
    device = configure_learner(production_config(model, minibatch, epochs, device_name, "0" * 64))
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="learner-production-") as directory:
        inputs = build_inputs(model, decisions, Path(directory), teacher_examples)
        started = clock()
        results: list[dict[str, Any]] = []
        for name in placements:
            for workers in load_processes:
                if budget_seconds is not None and clock() - started > budget_seconds:
                    entry: dict[str, Any] = {
                        "model": model,
                        "placement": name,
                        "load_processes": workers,
                        "status": "skipped_time_budget",
                    }
                else:
                    entry = measure(
                        inputs=inputs,
                        model=model,
                        minibatch=minibatch,
                        epochs=epochs,
                        placement_name=name,
                        load_processes=workers,
                        micro_batch=micro_batch,
                        resident_mb=resident_mb,
                        device_name=device_name,
                        iterations=iterations,
                        warmup=warmup,
                        profile_runs=profile_runs,
                        clock=clock,
                        score_batch=score_batch,
                        prefetch=prefetch,
                        fused_adam=fused_adam,
                    )
                results.append(entry)
                progress(entry)
        per_role, teacher_size = inputs.per_role, inputs.teacher_examples
    return {
        "result_format": RESULT_FORMAT,
        "data": (
            "synthetic: the committed random-play corpus of the active format, repeated, for the "
            "generation's decisions and for the teacher stream"
        ),
        "environment": environment(device, commit),
        "synthetic_decisions_per_role": per_role,
        "teacher_battle_examples": teacher_size,
        "settings": {
            "ppo": PRODUCTION_PPO,
            "micro_batch": micro_batch,
            "score_batch": score_batch,
            "prefetch": prefetch,
            "fused_adam": fused_adam,
            "learner_generation": PRODUCTION_GENERATION,
            "shared_trunk": True,
        },
        "iterations": iterations,
        "warmup": warmup,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "results": results,
    }


def stamped_facts(facts: Mapping[str, Any], checkout: str | None) -> dict[str, Any] | None:
    """What a result was measured on, or None when it must not stand for another run's: the
    checkout is not exactly its commit, or a fact is unknown (two unknown values are not equal).
    Without a GPU its name and driver are known to be none."""
    known = {key: facts[key] for key in STAMPED_FACTS}
    if known["device"] != "cuda":
        known |= {key: "no GPU" for key in ("gpu_name", "driver_version", "cuda")}
    return None if checkout != "clean" or None in known.values() else known


def run_matrix(  # noqa: PLR0913
    *,
    commit: str,
    cases: Sequence[matrix.Case],
    equivalences: Sequence[tuple[str, str]],
    device_name: str = "cuda",
    model: str = "public",
    placement: str = "resident",
    minibatch: int | None = None,
    epochs: int | None = None,
    resident_mb: int = 8192,
    decisions: int = 9654,
    teacher_examples: int | None = None,
    iterations: int = 3,
    warmup: int = 1,
    profile_runs: int = 1,
    probe: int = 512,
    equivalence_load_processes: int = 1,
    profile: str | None = None,
    budget_seconds: float | None = None,
    work_dir: Path | None = None,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[dict[str, Any]], None] = lambda _entry: None,
    pair_model: str | None = None,
    done: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Every case of the matrix, then every equivalence pair, on one set of synthetic inputs.

    ``progress`` gets each case and each pair as it finishes. One that was really measured
    (``MEASURED``) is stamped with what it was measured under (``measured_under``: the commit, GPU,
    driver, torch, recipe and settings), unless the checkout has changes or a fact is unknown.
    ``done`` holds results of an earlier run, by case name or pair. One is taken as it is only when
    it was measured and its stamp is this run's; any other is measured again.

    The teacher cache is built once and timed before the first case, so a cache-on case measures
    the steady state. Cases still waiting when ``budget_seconds`` has passed are recorded as
    skipped; a pair that needs a precision the device lacks, or that does not fit its memory, is
    recorded with that status. ``minibatch`` and ``epochs`` default to the profile's recipe. The
    result is the raw record ``matrix.summarise`` reads; ``settings.ppo`` holds the values used (a
    case with its own minibatch says so in its row).
    """
    recipe = matrix.profile_recipe(profile)
    ppo = recipe_ppo(recipe)
    epochs = ppo["epochs"] if epochs is None else epochs
    minibatch = ppo["minibatch_size"] if minibatch is None else minibatch
    ppo |= {"minibatch_size": minibatch, "epochs": epochs}
    if work_dir is not None:
        refuse_private_path(work_dir)
    device = configure_learner(
        production_config(model, minibatch, epochs, device_name, "0" * 64, recipe=recipe)
    )
    torch.manual_seed(0)
    pair_model = pair_model or matrix.profile_model(profile) or model
    facts = environment(device, commit)
    measured_on = stamped_facts(facts, base.checkout_state())
    stamp = (
        None
        if measured_on is None
        else {
            **measured_on,
            "recipe": recipe,
            "model": model,
            "ppo_sha256": sha256_hex(jcs(ppo)),
            "placement": placement,
            "resident_mb": resident_mb,
            "decisions": decisions,
            "teacher_examples": teacher_examples,
            "iterations": iterations,
            "warmup": warmup,
            "profile_runs": profile_runs,
            "probe": probe,
            "pair_model": pair_model,
            "pair_load_processes": equivalence_load_processes,
        }
    )
    done = {
        name: entry
        for name, entry in (done or {}).items()
        if stamp is not None
        and entry.get("status") in MEASURED
        and entry.get("measured_under") == stamp
    }

    def stamped(entry: dict[str, Any]) -> dict[str, Any]:
        measured = stamp is not None and entry["status"] in MEASURED
        return {**entry, "measured_under": stamp} if measured else entry

    models = list(dict.fromkeys([*(case.model or model for case in cases), pair_model]))
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="learner-production-") as directory:
        # One set of inputs per model measured (a sheet model reads blocks the others refuse);
        # each teacher cache is built once and timed before the first case.
        by_model: dict[str, Inputs] = {}
        build_seconds = 0.0
        for name in models if cases or equivalences else []:
            (Path(directory) / name).mkdir()
            by_model[name] = build_inputs(
                name, decisions, Path(directory) / name, teacher_examples, recipe
            )
            built = clock()
            by_model[name].teacher.fetch([0])  # the one-time encode of the stream into its cache
            build_seconds += clock() - built
        started = clock()
        results: list[dict[str, Any]] = []
        for case in cases:
            if case.name in done:
                results.append(done[case.name])
                continue
            if budget_seconds is not None and clock() - started > budget_seconds:
                entry: dict[str, Any] = {
                    "model": case.model or model,
                    "micro_batch": case.micro_batch,
                    "load_processes": case.load_processes,
                    "teacher_cache": case.teacher_cache,
                    "precision": case.precision,
                    "cuda_graphs": case.cuda_graphs,
                    "graph_scoring": case.graph_scoring,
                    "minibatch_size": case.minibatch or minibatch,
                    "status": "skipped_time_budget",
                }
            else:
                entry = _guarded(
                    measure,
                    inputs=by_model[case.model or model],
                    model=case.model or model,
                    minibatch=case.minibatch or minibatch,
                    epochs=epochs,
                    placement_name=placement,
                    load_processes=case.load_processes,
                    micro_batch=case.micro_batch,
                    resident_mb=resident_mb,
                    device_name=device_name,
                    iterations=iterations,
                    warmup=warmup,
                    profile_runs=profile_runs,
                    clock=clock,
                    precision=case.precision,
                    teacher_cache=case.teacher_cache,
                    cuda_graphs=case.cuda_graphs,
                    graph_scoring=case.graph_scoring,
                    recipe=recipe,
                )
            entry = stamped({**entry, "case": case.name})
            results.append(entry)
            progress(entry)
        compared: list[dict[str, Any]] = []
        for pair in equivalences:
            name = ",".join(pair)
            if name in done:
                compared.append(done[name])
                continue
            found = stamped(
                _pair_record(
                    pair,
                    device,
                    lambda first, second: equivalence(
                        inputs=by_model[pair_model],
                        model=pair_model,
                        minibatch=minibatch,
                        epochs=epochs,
                        device_name=device_name,
                        first=first,
                        second=second,
                        load_processes=equivalence_load_processes,
                        probe=probe,
                        recipe=recipe,
                    ),
                )
            )
            compared.append(found)
            progress(found)
        first_inputs = next(iter(by_model.values()), None)
        per_role = first_inputs.per_role if first_inputs else {}
        teacher_size = first_inputs.teacher_examples if first_inputs else 0
    return {
        "result_format": RESULT_FORMAT,
        "data": (
            "synthetic: the committed random-play corpus of the active format, repeated, for the "
            "generation's decisions and for the teacher stream; freshly initialised seeded networks"
        ),
        "profile": profile,
        "environment": facts,
        "synthetic_decisions_per_role": per_role,
        "teacher_battle_examples": teacher_size,
        "teacher_cache_build_seconds": build_seconds,
        "placement": placement,
        "recipe": recipe,
        "settings": {"ppo": ppo, "learner_generation": PRODUCTION_GENERATION},
        "iterations": iterations,
        "warmup": warmup,
        "results": results,
        "equivalence": compared,
    }


def _guarded(function: Callable[..., dict[str, Any]], **arguments: Any) -> dict[str, Any]:
    """``function(**arguments)``, or, if it raises, a result with status ``error`` and the
    exception's type (never its message), so one bad case never takes down the whole run."""
    try:
        return function(**arguments)
    except Exception as error:
        return {
            "model": arguments.get("model"),
            "micro_batch": arguments.get("micro_batch"),
            "load_processes": arguments.get("load_processes"),
            "teacher_cache": arguments.get("teacher_cache"),
            "precision": arguments.get("precision"),
            "cuda_graphs": arguments.get("cuda_graphs", False),
            "graph_scoring": arguments.get("graph_scoring", True),
            "minibatch_size": arguments.get("minibatch"),
            "status": "error",
            "error_type": type(error).__name__,
        }


def _pair_record(
    pair: tuple[str, str],
    device: torch.device,
    compare: Callable[[Variant, Variant], dict[str, Any]],
) -> dict[str, Any]:
    """One equivalence pair as a record: the comparison, or why there is none."""
    name = ",".join(pair)
    first, second = (parse_variant(p) for p in pair)
    if not all(precision_supported(v.precision, device) for v in (first, second)):
        return {"pair": name, "status": "unsupported"}
    try:
        record = {"status": "ok"} | compare(first, second)
    except torch.cuda.OutOfMemoryError:
        record = {"status": "out_of_memory"}
    except Exception as error:
        record = {"status": "error", "error_type": type(error).__name__}
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"pair": name, **record}


def _matrix_main(args: argparse.Namespace) -> int:
    record = run_matrix(
        commit=base.head_commit(),
        cases=matrix.build_cases(args.matrix, args.matrix_loaders),
        equivalences=matrix.equivalence_pairs(args.matrix),
        device_name=args.device,
        model=args.model,
        placement=args.matrix_placement,
        minibatch=args.minibatch,
        epochs=args.epochs,
        resident_mb=args.resident_mb,
        decisions=args.decisions,
        teacher_examples=args.teacher_examples,
        iterations=args.iterations,
        warmup=args.warmup,
        profile_runs=args.profile_runs,
        probe=args.probe,
        equivalence_load_processes=args.load_processes[0],
        profile=args.matrix,
        budget_seconds=args.budget_seconds,
        progress=lambda e: print(
            json.dumps({k: v for k, v in e.items() if k != "utilisation_readings"})
        ),
    )
    args.out.write_text(json.dumps(matrix.summarise(record), indent=1, sort_keys=True) + "\n")
    return 0


def _equivalence_main(args: argparse.Namespace) -> int:
    parts = args.equivalence.split(",")
    if len(parts) != 2:  # noqa: PLR2004
        raise BenchmarkError("--equivalence takes two variants: A,B")
    first, second = (parse_variant(p) for p in parts)
    configure_learner(
        production_config(args.model, args.minibatch, args.epochs, args.device, "0" * 64)
    )
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(prefix="learner-production-") as directory:
        inputs = build_inputs(args.model, args.decisions, Path(directory), args.teacher_examples)
        record = equivalence(
            inputs=inputs,
            model=args.model,
            minibatch=args.minibatch,
            epochs=args.epochs,
            device_name=args.device,
            first=first,
            second=second,
            load_processes=args.load_processes[0],
            probe=args.probe,
        )
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=Path("learner-production-benchmark.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="public", choices=sorted(base.MODELS))
    parser.add_argument("--placements", nargs="+", default=list(PLACEMENTS), choices=PLACEMENTS)
    parser.add_argument("--load-processes", type=int, nargs="+", default=[1, 4])
    parser.add_argument(
        "--minibatch",
        type=int,
        default=None,
        help="decisions a minibatch (default: the recipe's)",
    )
    parser.add_argument("--micro-batch", type=int, default=MICRO_BATCH)
    parser.add_argument(
        "--score-batch",
        type=int,
        default=None,
        help="decisions per no-gradient scoring forward pass (default: the micro-batch)",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="copy the next chunk's batch on a side CUDA stream while the current one computes "
        "(copies only: bit-identical to the default; no effect with a resident store)",
    )
    parser.add_argument(
        "--fused-adam",
        action="store_true",
        help="the fused Adam kernel (faster, rounds differently from the default Adam)",
    )
    parser.add_argument("--resident-mb", type=int, default=8192)
    parser.add_argument("--decisions", type=int, default=9654)
    parser.add_argument("--teacher-examples", type=int, default=None)
    parser.add_argument(
        "--epochs", type=int, default=None, help="passes over the data (default: the recipe's)"
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile-runs", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=None)
    parser.add_argument(
        "--equivalence",
        default=None,
        metavar="A,B",
        help="instead of the sweep: one update under variant A and under B from the same weights "
        "and data, and how far apart they end (a variant is MICRO or MICRO:SCORE, e.g. 64,256)",
    )
    parser.add_argument("--probe", type=int, default=512, help="held-out decisions to compare on")
    parser.add_argument(
        "--matrix",
        default=None,
        choices=matrix.PROFILES,
        help="instead of the sweep: the run matrix of that profile (micro-batch, workers, teacher "
        "cache, precision) and its equivalence pairs, as one summary JSON",
    )
    parser.add_argument("--matrix-loaders", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--matrix-placement", default="resident", choices=PLACEMENTS)
    args = parser.parse_args(argv)
    if args.matrix is not None:
        return _matrix_main(args)
    if args.epochs is None:
        args.epochs = PRODUCTION_PPO["epochs"]
    if args.minibatch is None:
        args.minibatch = PRODUCTION_PPO["minibatch_size"]
    if args.equivalence is not None:
        return _equivalence_main(args)
    record = run_sweep(
        commit=base.head_commit(),
        device_name=args.device,
        model=args.model,
        placements=args.placements,
        load_processes=args.load_processes,
        minibatch=args.minibatch,
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        score_batch=args.score_batch,
        prefetch=args.prefetch,
        fused_adam=args.fused_adam,
        resident_mb=args.resident_mb,
        decisions=args.decisions,
        teacher_examples=args.teacher_examples,
        iterations=args.iterations,
        warmup=args.warmup,
        profile_runs=args.profile_runs,
        budget_seconds=args.budget_seconds,
        progress=lambda e: print(
            json.dumps({k: v for k, v in e.items() if k != "utilisation_readings"})
        ),
    )
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
