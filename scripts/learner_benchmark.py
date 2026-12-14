"""Learner throughput on a cloud GPU, on synthetic data only (the Colab benchmark, #1539).

The timed code is the repo's own ``Learner.train``: the same PPO loss, optimiser and
collate path a training run uses. Nothing of it is re-implemented here. The data are the
committed random-play corpus of the Reg M-C format (synthetic, CC0; ``fixtures/showdown``),
read through the repo's encoder with the production model sizes of ``config/training``,
then repeated to the asked number of decisions. No team of a real player is read, nothing
is downloaded and no weight or checkpoint is written: the learner here has no store.

Two data placements are measured. ``host`` is what the learner does today: every minibatch
is padded and stacked on the CPU and copied to the device. ``resident`` is a what-if that
keeps the real learner and replaces only its ``collate`` step with a gather from tensors
that were copied to the device once (padding is to the widest query of the whole set, which
the masks make equal in value, so the loss is the same but the work per row can be larger).
AMP is not an option of the learner, so it is reported as unsupported and not measured.

``python -m scripts.learner_benchmark --help``, from the repo root, runs the same sweep.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import statistics
import subprocess
import sys
import threading
import time
import tomllib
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

from tests.ml.learner.support import POLICY, make_stream
from tests.ml.model.support import FORMAT_DIR, RANDOM, SAMPLES

ROOT = Path(__file__).resolve().parents[1]
PLACEMENTS = ("host", "resident")
RESULT_FORMAT = 1
#: At most this many utilisation readings are kept in the results file per configuration.
MAX_UTILISATION_READINGS = 200


class BenchmarkError(ValueError):
    """The benchmark cannot run as asked."""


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
    """The pinned third-party requirements of the learner, read from the repo's own manifests.

    torch is left out on purpose: Colab brings the CUDA build that matches its driver.
    """
    found: list[str] = []
    for manifest in ("ml/pyproject.toml", "packages/schema/python/pyproject.toml"):
        project = tomllib.loads((root / manifest).read_text())["project"]
        found += [d for d in project["dependencies"] if not d.startswith(("torch", "areneon-"))]
    return sorted(found)


# ---------------------------------------------------------------- synthetic data


def synthetic_set(
    config: RunConfig, game: GameData, target_decisions: int
) -> tuple[list[Trajectory], dict[str, int]]:
    """Encoded trajectories of the random-play corpus, repeated to at least ``target_decisions``.

    The corpus is the synthetic Reg M-C random games of ``fixtures/showdown``; each Episode is
    taken from both seats. Repeats share the encoded steps, so the repeated rows are equal in
    value; they cost the learner exactly what distinct rows of the same shape would.
    """
    text, manifest = make_stream(
        [(index, player) for index in range(len(RANDOM)) for player in ("p1", "p2")]
    )
    encoders = {role: Encoder(game, config.model.encoder) for role in ROLES}
    base = trajectories(text, manifest, encoders, POLICY)
    per_pass = sum(len(t.steps) for t in base)
    if per_pass == 0:
        raise BenchmarkError("the synthetic corpus gave no decisions")
    repeats = math.ceil(target_decisions / per_pass)
    out = [dataclasses.replace(t, episode=f"{t.episode}#{k}") for k in range(repeats) for t in base]
    decisions = {role: sum(len(t.steps) for t in out if t.role == role) for role in ROLES}
    return out, decisions


def benchmark_config(
    model: str, minibatch: int, epochs: int, device: str, root: Path = ROOT
) -> RunConfig:
    """A run config of the repo's training sizes (``model="public"``) or its tiny sample.

    The model, PPO and generation settings come from the committed records, with only the
    minibatch size, the epoch count and the device set for the measurement.
    """
    raw = json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
    if model == "public":
        public = json.loads((root / "config/training/public-gpu16.json").read_text())
        raw["model"] = public["model"]
        raw["ppo"] = public["ppo"]
        raw["learner"] = public["learner"]
    elif model != "tiny":
        raise BenchmarkError(f"the model is public or tiny, not {model!r}")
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
    for _ in range(warmup):
        train()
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
            _synchronise(device)
            seconds.append(clock() - started)
    assert report is not None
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
        "epochs": epochs,
        "run_config_hash": config.hash,
    }
    seeds = {"preview": config.init_preview, "battle": config.init_battle}
    try:
        with placement(placement_name, steps, device) as resident_bytes:
            entry["resident_bytes"] = resident_bytes
            networks = {r: init_network(r, game, config.model, seeds[r]) for r in ROLES}
            learner = Learner(config, networks, device)
            entry |= time_iterations(
                lambda: learner.train(steps),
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


def environment(device: torch.device, commit: str) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "commit": commit,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device.type,
        "gpu_name": None,
        "gpu_memory_bytes": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        facts["gpu_name"] = properties.name
        facts["gpu_memory_bytes"] = properties.total_memory
    return facts


def run_sweep(  # noqa: PLR0913
    *,
    commit: str,
    device_name: str = "cuda",
    model: str = "public",
    minibatches: Sequence[int] = (256, 1024, 4096),
    placements: Sequence[str] = PLACEMENTS,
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
    game = GameData.from_table(json.loads((FORMAT_DIR / "engine-data.json").read_text()))
    steps, per_role = synthetic_set(base, game, decisions)
    torch.manual_seed(0)
    started = clock()
    results: list[dict[str, Any]] = []
    for minibatch in minibatches:
        for name in placements:
            if budget_seconds is not None and clock() - started > budget_seconds:
                entry: dict[str, Any] = {
                    "model": model,
                    "minibatch_size": minibatch,
                    "placement": name,
                    "status": "skipped_time_budget",
                }
            else:
                entry = measure(
                    model=model,
                    minibatch=minibatch,
                    placement_name=name,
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
    return {
        "result_format": RESULT_FORMAT,
        "data": "synthetic: the committed random-play corpus of the Reg M-C format, repeated",
        "environment": environment(device, commit),
        "synthetic_decisions_per_role": per_role,
        "iterations": iterations,
        "warmup": warmup,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "amp": "not an option of the learner (no autocast in the PPO step): not measured",
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=Path("learner-benchmark.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="public", choices=("public", "tiny"))
    parser.add_argument("--minibatches", type=int, nargs="+", default=[256, 1024, 4096])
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
