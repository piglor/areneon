"""Learner throughput on a cloud GPU, on synthetic data only (the Colab benchmark, #1539).

The timed code is the repo's own ``Learner.train``: the same PPO loss, optimiser and
collate path a training run uses. Nothing of it is re-implemented here. The data are the
committed random-play corpus of the active format (synthetic, CC0; ``fixtures/showdown``),
read through the repo's encoder with the production model sizes of ``config/training``,
then repeated to the asked number of decisions. No team of a real player is read, nothing
is downloaded and no weight or checkpoint is written: the learner here has no store.

Two data placements are measured. ``host`` is what the learner does today: every minibatch
is padded and stacked on the CPU and copied to the device. ``resident`` is a what-if that
keeps the real learner and replaces only its ``collate`` step with a gather from tensors
that were copied to the device once (padding is to the widest query of the whole set, which
the masks make equal in value, so the loss is the same but the work per row can be larger).

Two precisions are measured. ``fp32`` is what the learner does today. ``bf16`` is a what-if that
wraps the timed ``Learner.train`` call in ``torch.autocast(bfloat16)``: the learner has no mixed
precision option and its code is not changed. Each bf16 run reports the losses of its first
iteration next to the fp32 run of the same configuration, as the numeric cost of the speed.

The Colab notebook (``notebooks/learner-benchmark.ipynb``) pins the commit it runs in its first
cell.

``python -m scripts.learner_benchmark --help``, from the repo root, runs the same sweep.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import itertools
import json
import math
import random
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from areneon_ml.learner import trainer
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import Trajectory, trajectories
from areneon_ml.learner.trainer import Learner, TrainReport, configure_learner
from areneon_ml.model.batch import Batch, collate
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, init_network
from areneon_ml.model.options import sheet_set
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_benchmark_requirements as requirements
from tests.ml.learner.support import POLICY, episode_lines, make_stream, stream_of
from tests.ml.model.support import RANDOM, SAMPLES

ROOT = Path(__file__).resolve().parents[1]
PLACEMENTS = ("host", "resident")
PRECISIONS = ("fp32", "bf16")
RESULT_FORMAT = 1
#: At most this many utilisation readings are kept in the results file per configuration.
MAX_UTILISATION_READINGS = 200


#: The one run config that says what M-D training is: its sizes, its settings and what the network
#: reads (``model.encoder.options``). The speed test trains with the same file, so a changed input
#: is changed there and nowhere else. Its sheet option names a placeholder feature set; the
#: benchmark feeds synthetic sheet blocks (``with_sheets``) and reads no file by that hash.
#: ``candidate_target`` is left out on purpose: in a trained comparison its gain did not repeat
#: (63.0% on the first pair of runs; 53.0%, 95% interval 47.5 to 58.5, on the second), the runs
#: with it switched far less than the control, and the best earlier lineage trained without it.
MD_CONFIG = "config/training/colab-speed-test-inputs.json"
#: The model a benchmark run measures, by name: (sizes, whether it reads the inputs of
#: ``MD_CONFIG``). ``public`` is the committed training sizes as they are; ``production-md`` is the
#: network the M-D plan trains; ``tiny`` and ``tiny-sheet`` are the tiny sample without and with
#: the same inputs, for a quick check.
MODELS: dict[str, tuple[str, bool]] = {
    "public": ("public", False),
    "production-md": ("public", True),
    "tiny": ("tiny", False),
    "tiny-sheet": ("tiny", True),
}


class BenchmarkError(ValueError):
    """The benchmark cannot run as asked."""


#: The committed run config the ``public`` sizes and learner block come from, unless a caller names
#: another one.
PUBLIC_CONFIG = "config/training/public-gpu16.json"


def training_inputs(root: Path = ROOT) -> dict[str, Any]:
    """The encoder options M-D training runs with (``MD_CONFIG``)."""
    config = json.loads((root / MD_CONFIG).read_text(encoding="utf-8"))
    options = config["model"]["encoder"].get("options")
    if not options:
        raise BenchmarkError("the training config names no encoder options")
    return dict(options)


def model_block(
    model: str, tiny: dict[str, Any], root: Path = ROOT, source: str = PUBLIC_CONFIG
) -> dict[str, Any]:
    """The ``model`` record of a run config for ``model`` (see ``MODELS``); ``tiny`` is the tiny
    sample config's record, ``source`` the committed config the ``public`` sizes come from."""
    if model not in MODELS:
        raise BenchmarkError(f"the model is one of {sorted(MODELS)}, not {model!r}")
    sizes, reads_inputs = MODELS[model]
    if sizes == "public":
        block = json.loads((root / source).read_text(encoding="utf-8"))["model"]
    else:
        block = copy.deepcopy(tiny)
    encoder = {key: value for key, value in block["encoder"].items() if key != "options"}
    if reads_inputs:
        encoder["options"] = training_inputs(root)
    return {**block, "encoder": encoder}


def _predicted_slot(game: GameData, species: str, key: str) -> dict[str, Any]:
    """A predicted sheet slot of ``species`` whose ids and parts per million follow ``key``."""
    h = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")

    def pick(ids: Any, count: int, shift: int) -> list[str]:
        names = sorted(ids)
        return list(dict.fromkeys(names[(h >> (shift + 7 * j)) % len(names)] for j in range(count)))

    item = pick(game.items.ids, 2, 0)
    moves = sorted(pick(game.moves.ids, 1 + h % 4, 16))
    return {
        "species": species,
        "brought_ppm": (h >> 40) % 1_000_001,
        "brought_source": "predicted",
        "item": {
            "source": "predicted",
            "entries": [{"id": item[0], "ppm": 600_000}, {"id": None, "ppm": 300_000}],
            "other_ppm": 100_000,
        },
        "ability": {
            "source": "predicted",
            "entries": [{"id": pick(game.abilities.ids, 1, 8)[0], "ppm": 1_000_000}],
            "other_ppm": 0,
        },
        "nature": {
            "source": "predicted",
            "entries": [{"id": "adamant", "ppm": 250_000}, {"id": "jolly", "ppm": 250_000}],
            "other_ppm": 500_000,
        },
        "moves": {
            "source": "predicted",
            "entries": [{"id": move, "inclusion_ppm": 700_000} for move in moves],
            "slots_known": 0,
        },
    }


def with_sheets(game: GameData, examples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The examples, each with a synthetic ``opponent_sheet`` block of its own channel.

    The opponents are those the native encoder gate's synthesizer finds in the example's channel
    (``scripts.native_encoder_sheet.synthesize``, one slot per previewed opponent); each slot is a
    predicted sheet under a belief source (as the tests' blocks are) with ids of the engine data
    and parts per million derived from the Episode, the request and the slot. Blocks the gate
    gives a refusal code keep it. No real team or sheet is read."""
    from scripts.native_encoder_sheet import synthesize  # noqa: PLC0415 (sheet models only)

    # the feature set the training config names: the encoder takes no other
    feature_set = training_inputs()["opponent_sheet"]["feature_set_hash"]
    out = []
    for example in examples:
        key = (example["episode_hash"], example["observation"]["identity"]["request_seq"])
        block = synthesize(game, example, key)
        if block is None:
            out.append(example)
            continue
        # The closed regime's source (a belief's marginals): the open one needs every field at
        # source sheet, which a predicted slot is not; the tensor shapes are the same either way.
        block["source"] |= {"kind": "belief", "hash": feature_set}
        if "refusal" not in block["source"]:
            block["slots"] = [
                _predicted_slot(game, slot["species"], f"{key}:{i}")
                for i, slot in enumerate(block["slots"])
            ]
        out.append({**example, "opponent_sheet": block})
    return out


def head_commit(root: Path = ROOT) -> str:
    """The commit of the checkout under test (the notebook pins it in its first cell)."""
    out = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def runtime_requirements(root: Path = ROOT) -> list[str]:
    """The pinned third-party requirements of the learner (stdlib-only reader, see its module)."""
    return requirements.runtime_requirements(root)


# ---------------------------------------------------------------- synthetic data


def synthetic_set(
    config: RunConfig, game: GameData, target_decisions: int
) -> tuple[list[Trajectory], dict[str, int]]:
    """Encoded trajectories of the random-play corpus, repeated to at least ``target_decisions``.

    The corpus is the synthetic random games of the active format in ``fixtures/showdown``; each
    Episode is taken from both seats. Repeats share the encoded steps, so the repeated rows are
    equal in value; they cost the learner exactly what distinct rows of the same shape would.
    """
    episodes = [(index, player) for index in range(len(RANDOM)) for player in ("p1", "p2")]
    if sheet_set(config.model.encoder.options) is None:
        text, manifest = make_stream(episodes)
    else:
        picker = random.Random(0)  # make_stream's draw, so the choices are the same
        examples = [e for index, player in episodes for e in episode_lines(index, player, picker)]
        text, manifest = stream_of(with_sheets(game, examples))
    encoders = {role: Encoder(game, config.model.encoder) for role in ROLES}
    base = trajectories(text, manifest, encoders, POLICY)
    per_pass = sum(len(t.steps) for t in base)
    if per_pass == 0:
        raise BenchmarkError("the synthetic corpus gave no decisions")
    repeats = math.ceil(target_decisions / per_pass)
    out = [dataclasses.replace(t, episode=f"{t.episode}#{k}") for k in range(repeats) for t in base]
    decisions = {role: sum(len(t.steps) for t in out if t.role == role) for role in ROLES}
    return out, decisions


def benchmark_config(  # noqa: PLR0913, PLR0917
    model: str,
    minibatch: int,
    epochs: int,
    device: str,
    root: Path = ROOT,
    source: str = PUBLIC_CONFIG,
) -> RunConfig:
    """A run config of the repo's training sizes (``model="public"``) or its tiny sample.

    The model, PPO and generation settings come from the committed records, with only the
    minibatch size, the epoch count and the device set for the measurement.
    """
    raw = json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
    raw["model"] = model_block(model, raw["model"], root, source)
    if MODELS[model][0] == "public":
        public = json.loads((root / source).read_text(encoding="utf-8"))
        raw["ppo"] = public["ppo"]
        raw["learner"] = public["learner"]
    raw["ppo"]["minibatch_size"] = minibatch
    raw["ppo"]["epochs"] = epochs
    raw["learner"] = {**raw["learner"], "device": device}
    return read_run_config(raw)


# ---------------------------------------------------------------- device-resident data


class ResidentCollate:
    """A drop-in for ``collate`` that gathers minibatches from tensors already on the device.

    Every distinct query of the set is padded and stacked once and copied to the device; a call
    then selects the rows of the queries it is given (looked up by identity).
    """

    def __init__(self, steps: Sequence[Trajectory], device: torch.device) -> None:
        by_kind: dict[str, dict[int, EncodedQuery]] = {}
        for trajectory in steps:
            for step in trajectory.steps:
                by_kind.setdefault(step.query.kind, {})[id(step.query)] = step.query
        self.rows: dict[int, tuple[str, int]] = {}
        self.batches: dict[str, Batch] = {}
        self.device = device
        for kind, queries in by_kind.items():
            ordered = list(queries.values())
            for position, query in enumerate(ordered):
                self.rows[id(query)] = (kind, position)
            self.batches[kind] = trainer.to_device(collate(ordered), device)
        self.bytes = sum(
            t.numel() * t.element_size()
            for batch in self.batches.values()
            for t in vars(batch).values()
            if isinstance(t, torch.Tensor)
        )

    def __call__(self, queries: Sequence[EncodedQuery], *_ignored: object) -> Batch:
        try:
            found = [self.rows[id(q)] for q in queries]
        except KeyError as error:
            raise BenchmarkError("a query that is not in the resident set") from error
        kinds = {kind for kind, _ in found}
        if len(kinds) != 1:
            raise BenchmarkError(f"a batch holds one kind of query, not {sorted(kinds)}")
        (kind,) = kinds
        index = torch.tensor([position for _, position in found], device=self.device)
        whole = self.batches[kind]
        fields: dict[str, Any] = {
            f.name: (
                value.index_select(0, index)
                if isinstance(value := getattr(whole, f.name), torch.Tensor)
                else value
            )
            for f in dataclasses.fields(Batch)
        }
        return Batch(**fields)


@contextlib.contextmanager
def placement(name: str, steps: Sequence[Trajectory], device: torch.device) -> Iterator[int | None]:
    """Run the block with the learner's data placement ``host`` or ``resident``.

    Yields the bytes kept resident on the device (``None`` for ``host``).
    """
    if name not in PLACEMENTS:
        raise BenchmarkError(f"the placement is one of {PLACEMENTS}, not {name!r}")
    if name == "host":
        yield None
        return
    resident = ResidentCollate(steps, device)
    original = getattr(trainer, "collate")  # noqa: B009  # the name the learner calls
    setattr(trainer, "collate", resident)  # noqa: B010
    try:
        yield resident.bytes
    finally:
        setattr(trainer, "collate", original)  # noqa: B010


# ---------------------------------------------------------------- measuring


class UtilisationSampler:
    """Reads the GPU utilisation (percent) every ``interval`` seconds on a background thread."""

    def __init__(self, read: Callable[[], int], interval: float = 0.25) -> None:
        self.read = read
        self.interval = interval
        self.readings: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.readings.append(int(self.read()))
            except Exception:  # an unreadable meter ends the sampling, not the run
                return
            self._stop.wait(self.interval)

    def __enter__(self) -> UtilisationSampler:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()


def thin(readings: Sequence[int], keep: int = MAX_UTILISATION_READINGS) -> list[int]:
    """At most ``keep`` readings, evenly spread, order kept."""
    if len(readings) <= keep:
        return list(readings)
    return [readings[i * len(readings) // keep] for i in range(keep)]


def cuda_meter(device: torch.device) -> Callable[[], int] | None:
    """The utilisation reader of a CUDA device, or ``None`` when NVML is not usable."""
    if device.type != "cuda":
        return None
    try:
        torch.cuda.utilization(device)
    except Exception:  # pynvml missing or the driver refuses
        return None
    return lambda: torch.cuda.utilization(device)


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_for(precision: str, device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """The context a timed step runs in: bfloat16 autocast for ``bf16``, nothing for ``fp32``."""
    if precision not in PRECISIONS:
        raise BenchmarkError(f"the precision is one of {PRECISIONS}, not {precision!r}")
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def precision_supported(precision: str, device: torch.device) -> bool:
    """Whether ``device`` can run ``precision``: bf16 needs native bf16 on a CUDA device."""
    if precision == "bf16" and device.type == "cuda":
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    return True


def first_losses(report: TrainReport) -> dict[str, dict[str, float]]:
    """The loss terms of a report per role."""
    return {
        role: {
            "policy_loss": r.policy_loss,
            "value_loss": r.value_loss,
            "entropy": r.entropy,
            "approx_kl": r.approx_kl,
        }
        for role, r in sorted(report.roles.items())
    }


def loss_differences(
    reference: dict[str, dict[str, float]], other: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """``other`` minus ``reference`` for every loss term the two share, per role."""
    return {
        role: {k: other[role][k] - v for k, v in terms.items()}
        for role, terms in reference.items()
        if role in other
    }


def time_iterations(  # noqa: PLR0913
    train: Callable[[], TrainReport],
    device: torch.device,
    iterations: int,
    warmup: int,
    *,
    clock: Callable[[], float] = time.perf_counter,
    meter: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """``warmup`` untimed runs of ``train``, then ``iterations`` runs each timed on its own.

    The device is synchronised before and after every timed run. The figures are those of the
    median run; peak memory is the largest of the timed runs.
    """
    if iterations < 1 or warmup < 0:
        raise BenchmarkError("iterations must be at least 1 and warmup not negative")
    first: TrainReport | None = None
    for _ in range(warmup):
        warm = train()
        first = first or warm
    _synchronise(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seconds: list[float] = []
    report: TrainReport | None = None
    sampler = UtilisationSampler(meter) if meter is not None else None
    with sampler if sampler is not None else contextlib.nullcontext():
        for _ in range(iterations):
            _synchronise(device)
            started = clock()
            report = train()
            first = first or report
            _synchronise(device)
            seconds.append(clock() - started)
    assert report is not None
    assert first is not None
    median = statistics.median(seconds)
    decisions = sum(r.steps for r in report.roles.values())
    steps = sum(r.optimiser_steps for r in report.roles.values())
    readings = sampler.readings if sampler is not None else []
    return {
        "iteration_seconds": seconds,
        "median_seconds": median,
        "decisions_per_iteration": decisions,
        "optimiser_steps_per_iteration": steps,
        "samples_per_second": decisions / median,
        "steps_per_second": steps / median,
        "first_iteration_losses": first_losses(first),
        "peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "utilisation_mean_percent": statistics.fmean(readings) if readings else None,
        "utilisation_max_percent": max(readings) if readings else None,
        "utilisation_readings": thin(readings),
    }


def measure(  # noqa: PLR0913
    *,
    model: str,
    minibatch: int,
    placement_name: str,
    epochs: int,
    device_name: str,
    precision: str = "fp32",
    steps: Sequence[Trajectory],
    game: GameData,
    iterations: int,
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """One configuration on a fresh seeded learner, timed; a device out-of-memory is a result."""
    config = benchmark_config(model, minibatch, epochs, device_name)
    device = configure_learner(config)
    entry: dict[str, Any] = {
        "model": model,
        "minibatch_size": minibatch,
        "placement": placement_name,
        "precision": precision,
        "epochs": epochs,
        "run_config_hash": config.hash,
    }
    seeds = {"preview": config.init_preview, "battle": config.init_battle}
    if not precision_supported(precision, device):
        entry["status"] = "unsupported"
        return entry
    try:
        with placement(placement_name, steps, device) as resident_bytes:
            entry["resident_bytes"] = resident_bytes
            networks = {r: init_network(r, game, config.model, seeds[r]) for r in ROLES}
            learner = Learner(config, networks, device)
            context = autocast_for(precision, device)

            def train_step() -> TrainReport:
                with context:
                    return learner.train(steps)

            entry |= time_iterations(
                train_step,
                device,
                iterations,
                warmup,
                clock=clock,
                meter=cuda_meter(device),
            )
        entry["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        entry["status"] = "out_of_memory"
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return entry


def checkout_state() -> str | None:
    """``clean``, or ``dirty`` when the checkout differs from its commit (changed, staged or
    untracked files), so that the commit's name does not say what ran; None when git cannot say."""
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return "dirty" if done.stdout.strip() else "clean"


def driver_version() -> str | None:
    """The NVIDIA driver's version, or None where ``nvidia-smi`` is missing or fails."""
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    try:
        done = subprocess.run(query, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip().splitlines()[0].strip() if done.stdout.strip() else None


def environment(device: torch.device, commit: str) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "commit": commit,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device.type,
        "gpu_name": None,
        "gpu_memory_bytes": None,
        "driver_version": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        facts["gpu_name"] = properties.name
        facts["gpu_memory_bytes"] = properties.total_memory
        facts["driver_version"] = driver_version()
    return facts


def add_loss_differences(results: list[dict[str, Any]]) -> None:
    """Give every finished bf16 run its first-iteration loss minus the fp32 run's, same config."""
    done = {
        (r["minibatch_size"], r["placement"], r["precision"]): r
        for r in results
        if r["status"] == "ok"
    }
    for (minibatch, name, precision), entry in done.items():
        reference = done.get((minibatch, name, "fp32"))
        if precision == "bf16" and reference is not None:
            entry["first_iteration_loss_minus_fp32"] = loss_differences(
                reference["first_iteration_losses"], entry["first_iteration_losses"]
            )


def run_sweep(  # noqa: PLR0913
    *,
    commit: str,
    device_name: str = "cuda",
    model: str = "public",
    minibatches: Sequence[int] = (256, 1024, 4096),
    placements: Sequence[str] = PLACEMENTS,
    precisions: Sequence[str] = ("fp32",),
    decisions: int = 9474,
    epochs: int = 2,
    iterations: int = 3,
    warmup: int = 1,
    budget_seconds: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[dict[str, Any]], None] = lambda _entry: None,
) -> dict[str, Any]:
    """The sweep over minibatch size and data placement; the results record, ready to write.

    Configurations still waiting when ``budget_seconds`` has passed are recorded as skipped.
    """
    base = benchmark_config(model, minibatches[0], epochs, device_name)
    device = configure_learner(base)
    game = GameData.from_table(json.loads(engine_data_path(ACTIVE_FORMAT).read_text()))
    steps, per_role = synthetic_set(base, game, decisions)
    torch.manual_seed(0)
    started = clock()
    results: list[dict[str, Any]] = []
    for minibatch in minibatches:
        for name, precision in itertools.product(placements, precisions):
            if budget_seconds is not None and clock() - started > budget_seconds:
                entry: dict[str, Any] = {
                    "model": model,
                    "minibatch_size": minibatch,
                    "placement": name,
                    "precision": precision,
                    "status": "skipped_time_budget",
                }
            else:
                entry = measure(
                    model=model,
                    minibatch=minibatch,
                    placement_name=name,
                    precision=precision,
                    epochs=epochs,
                    device_name=device_name,
                    steps=steps,
                    game=game,
                    iterations=iterations,
                    warmup=warmup,
                    clock=clock,
                )
            results.append(entry)
            progress(entry)
    add_loss_differences(results)
    return {
        "result_format": RESULT_FORMAT,
        "data": "synthetic: the committed random-play corpus of the active format, repeated",
        "environment": environment(device, commit),
        "synthetic_decisions_per_role": per_role,
        "iterations": iterations,
        "warmup": warmup,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "amp": (
            "what-if, benchmark side only: the learner has no mixed precision option; bf16 wraps "
            "Learner.train in torch.autocast(bfloat16), fp32 is the learner as it is. "
            f"Measured: {', '.join(precisions)}"
        ),
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=Path("learner-benchmark.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="public", choices=sorted(MODELS))
    parser.add_argument("--minibatches", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--precisions", nargs="+", default=["fp32"], choices=PRECISIONS)
    parser.add_argument("--decisions", type=int, default=9474)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=None)
    args = parser.parse_args(argv)
    record = run_sweep(
        commit=head_commit(),
        device_name=args.device,
        model=args.model,
        minibatches=args.minibatches,
        precisions=args.precisions,
        decisions=args.decisions,
        epochs=args.epochs,
        iterations=args.iterations,
        warmup=args.warmup,
        budget_seconds=args.budget_seconds,
        progress=lambda e: print(
            json.dumps({k: v for k, v in e.items() if k != "utilisation_readings"})
        ),
    )
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
