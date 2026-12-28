"""The run-metrics record of one generation (ADR-010 erratum A1, item 3).

Wall-clock time, throughput and peak accelerator memory differ on every run, so they cannot live in
a file the generation manifest hashes: a CPU rerun must stay byte-identical. They go to
``<run-dir>/metrics/g<NNNNNN>.json``, written by the driver after the generation commits, outside
every manifest and hash. Nothing in the loop, the loader or the learner reads the file; only the
run dashboard does, and it lists the file's SHA-256 among its inputs. A crash between the commit and
the write loses that generation's timings and no resume writes them again (the dashboard says
``not recorded``); the file has no tamper evidence of its own.

The record is the ``RunMetrics`` contract (integers only). A rate is the count times 3,600,000
divided by the phase's milliseconds, truncated, and 0 when the phase took no time. A CUDA
learner's generation that trains nothing (generation 0) records a peak of 0. The optional
``peak_accelerator_reserved_bytes`` and ``peak_rss_bytes`` (#1069) are diagnostics, written only
when measured. The optional ``profile`` (ADR-028 section 1, #1191) is written only by a run
started with ``--profile``: where a generation's time goes, by phase and process, for the
loop-share measurement (``loop/share.py``). It is outside every hash like the rest of the
record. The optional
``inference_divergence`` (ADR-028 section 2 F2, #1195) is written only by a run whose config
says ``generation.inference``: the share of a deterministic sample of the generation's
decisions whose choice differs when scored again at batch 1, and the largest prior difference
(with ``device`` for a GPU-inference run, ADR-030 step 4). The optional ``inference_device``
(#1458) is written only by a run whose config says ``generation.inference.device``: where its
policy workers' batched passes ran (on the device, or on a worker's CPU path after an allocation
failure or under the rollback flag).
A failed write
raises out of ``Loop.run`` after the commit: the generation is whole and a resume continues.
"""

from __future__ import annotations

import resource
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import ContractError, jcs, validate

from areneon_ml import stopwatch
from areneon_ml.learner.config import RunConfig
from areneon_ml.loop import layout

METRICS_DIR = "metrics"
PHASES = ("play", "write", "load", "train", "seal")
_MS_PER_HOUR = 3_600_000


class MetricsError(ValueError):
    """A RunMetrics record breaks the contract or a reader rule."""


def metrics_path(run_dir: Path, generation: int) -> Path:
    return run_dir / METRICS_DIR / f"{layout.generation_name(generation)}.json"


def driver_peak_rss_bytes() -> int:
    """This process's peak resident set so far, in bytes (``ru_maxrss`` is in kB on Linux)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def per_hour(count: int, ms: int) -> int:
    """``count`` events in ``ms`` milliseconds as whole events per hour (0 if no time passed)."""
    return count * _MS_PER_HOUR // ms if ms > 0 else 0


@dataclass(frozen=True)
class Counts:
    """What a generation processed: games, decisions trained on, optimiser steps taken."""

    games: int = 0
    decisions: int = 0
    optimiser_steps: int = 0


@dataclass(frozen=True)
class Peaks:
    """The peak memory figures of a generation; only ``accelerator`` is a required key.

    ``reserved`` and ``rss`` are the optional keys of #1069 and ``profile`` the optional one of
    #1191, written only when given, so a record without them keeps its bytes.
    """

    accelerator: int | None = None
    reserved: int | None = None
    rss: dict[str, int] | None = None
    #: The ``profile`` value (``profile_record``) of a run started with ``--profile`` (#1191).
    profile: dict[str, Any] | None = None
    #: The ``inference_divergence`` value of a run whose config says ``generation.inference``
    #: (ADR-028 section 2 F2, #1195): how far batched self-play strayed from batch 1.
    inference: dict[str, Any] | None = None
    #: ``--learner-micro-batch`` of the run (operational): recorded so a run says how it was
    #: trained; written only when set, so every other record keeps its bytes.
    learner_micro_batch: int | None = None
    #: The ``inference_device`` value of a run whose config says ``generation.inference.device``
    #: (ADR-030 step 4, #1458): where its policy workers' batched passes ran.
    inference_device: dict[str, Any] | None = None
    #: The ``tensor_audit`` value of a native run's generation (ADR-032 section 5.4): ``checked`` is
    #: 0 when every game went to Showdown.
    tensor_audit: dict[str, Any] | None = None
    #: The ``sheet_blocks`` value of its committed attempt when the encoder reads opponent sheets.
    sheet_blocks: dict[str, Any] | None = None
    #: The ``device_memory_at_end`` value of a CUDA learner: what every process on its device held
    #: at the end of the training phase, and what the device has.
    device: dict[str, int] | None = None
    #: The ``learner_passes`` value: what the learner's minibatches held (``Learner.last_passes``).
    passes: dict[str, Any] | None = None
    #: The ``early_load`` value of a run with ``--early-load-workers`` (``EarlyReport.record``).
    early_load: dict[str, Any] | None = None
    #: The learner ran with ``--learner-shared-parts``.
    shared_parts: bool = False
    #: The ``sheet_cost`` value of a pair that reads the opponent sheet (``sheet_cost.py``).
    sheet_cost: dict[str, int] | None = None


def build_metrics(
    config: RunConfig,
    generation: int,
    phase_ms: dict[str, int],
    counts: Counts,
    peaks: Peaks,
) -> dict[str, Any]:
    """The RunMetrics value for one committed generation."""
    record: dict[str, Any] = {
        "schema_version": 1,
        "run_config_hash": config.hash,
        "generation": generation,
        "phase_ms": {name: phase_ms.get(name, 0) for name in PHASES},
        "counts": {
            "games": counts.games,
            "decisions": counts.decisions,
            "optimiser_steps": counts.optimiser_steps,
        },
        "per_hour": {
            "games": per_hour(counts.games, phase_ms.get("play", 0)),
            "decisions": per_hour(counts.decisions, phase_ms.get("train", 0)),
            "optimiser_steps": per_hour(counts.optimiser_steps, phase_ms.get("train", 0)),
        },
        "peak_accelerator_memory_bytes": (peaks.accelerator or 0)
        if config.device == "cuda"
        else None,
        "device": config.device,
        "threads": config.threads,
    }
    if peaks.reserved is not None and config.device == "cuda":
        record["peak_accelerator_reserved_bytes"] = peaks.reserved
    if peaks.rss:
        record["peak_rss_bytes"] = dict(sorted(peaks.rss.items()))
    if peaks.profile is not None:
        record["profile"] = peaks.profile
    if peaks.inference is not None:
        record["inference_divergence"] = peaks.inference
    if peaks.learner_micro_batch is not None:
        record["learner_micro_batch"] = peaks.learner_micro_batch
    if peaks.inference_device is not None:
        record["inference_device"] = peaks.inference_device
    apart = {
        "tensor_audit": peaks.tensor_audit,
        "sheet_blocks": peaks.sheet_blocks,
        "sheet_cost": peaks.sheet_cost,
    }
    record |= {name: value for name, value in apart.items() if value is not None}
    if peaks.device is not None and config.device == "cuda":
        record["device_memory_at_end"] = peaks.device
    if peaks.passes:
        record["learner_passes"] = peaks.passes
    if peaks.shared_parts:
        record["learner_shared_parts"] = True
    if peaks.early_load is not None:
        record["early_load"] = peaks.early_load
    validate("run-metrics", record)
    return record


def profile_record(play: dict[str, Any], load: dict[str, dict[str, int]]) -> dict[str, Any] | None:
    """The ``profile`` value: the play script's figures and the load phase's split.

    ``play`` is the script's ``profile`` line (None when it reported none: a run whose play
    side is a stand-in has no profile) and ``load`` the stop-watch totals of the load phase
    (``validate``, ``reduce`` and ``encode``; a name never timed counts as 0).
    """
    if not play:
        return None

    def at(name: str, key: str) -> int:
        return stopwatch.ms(load.get(name, {}).get(key, 0))

    return {
        **play,
        "load": {
            "validate_ms": at("validate", "wall_ns"),
            "reduce_ms": at("reduce", "wall_ns"),
            "encode_ms": at("encode", "wall_ns"),
            "validate_cpu_ms": at("validate", "cpu_ns"),
            "reduce_cpu_ms": at("reduce", "cpu_ns"),
            "encode_cpu_ms": at("encode", "cpu_ns"),
        },
    }


def write_metrics(run_dir: Path, record: dict[str, Any]) -> Path:
    """Write ``metrics/g<NNNNNN>.json`` (canonical JSON) so it holds all of the record or none."""
    path = metrics_path(run_dir, record["generation"])
    fresh = not path.parent.is_dir()
    path.parent.mkdir(exist_ok=True)
    if fresh:
        layout.sync_dir(run_dir)
    layout.write_atomic(path, jcs(record) + b"\n")
    return path


def read_run_metrics(raw: object, config: RunConfig, generation: int) -> dict[str, Any]:
    """Validate ``raw`` against the contract, then tie it to the run, generation and its rates."""
    try:
        validate("run-metrics", raw)
    except ContractError as exc:
        raise MetricsError(str(exc)) from exc
    assert isinstance(raw, dict)  # validate() accepted an object
    if raw["run_config_hash"] != config.hash:
        raise MetricsError("run_config_hash is not the config's hash")
    if raw["generation"] != generation:
        raise MetricsError("the record is another generation's")
    phases, counts, rates = raw["phase_ms"], raw["counts"], raw["per_hour"]
    expected = {
        "games": per_hour(counts["games"], phases["play"]),
        "decisions": per_hour(counts["decisions"], phases["train"]),
        "optimiser_steps": per_hour(counts["optimiser_steps"], phases["train"]),
    }
    if rates != expected:
        raise MetricsError("per_hour is not the count over the phase's time")
    if raw["device"] != config.device or raw["threads"] != config.threads:
        raise MetricsError("device and threads are not the config's")
    if (raw["device"] == "cpu") != (raw["peak_accelerator_memory_bytes"] is None):
        raise MetricsError("peak accelerator memory is null exactly on a CPU learner")
    if "peak_accelerator_reserved_bytes" in raw:
        if raw["device"] == "cpu":
            raise MetricsError(
                "peak reserved accelerator memory is recorded for a CUDA learner only"
            )
        if raw["peak_accelerator_reserved_bytes"] < raw["peak_accelerator_memory_bytes"]:
            raise MetricsError("the allocator cannot have reserved less than the tensors used")
    if "device_memory_at_end" in raw:
        check_device_memory(raw)
    _check_diagnostics(raw, config)
    return raw


def _check_diagnostics(raw: dict[str, Any], config: RunConfig) -> None:
    """The optional diagnostic blocks, each checked by its own rule."""
    if "profile" in raw:
        check_profile(raw["profile"])
    if "inference_divergence" in raw:
        check_divergence(raw["inference_divergence"], config)
    if "inference_device" in raw:
        check_inference_device(raw["inference_device"], config)
    if "tensor_audit" in raw:
        check_tensor_audit(raw["tensor_audit"])
    if "sheet_blocks" in raw:
        check_sheet_blocks(raw["sheet_blocks"])
    if "sheet_cost" in raw:
        check_sheet_cost(raw["sheet_cost"])
    for found in raw.get("learner_passes", {}).values():
        if found["padded_candidates"] < found["candidates"]:
            raise MetricsError("padding cannot make a pass smaller")
    if "early_load" in raw:
        early = raw["early_load"]
        if early["used"] + sum(early["loaded"].values()) != early["episodes"]:
            raise MetricsError("every Episode is used early or loaded for one reason")


def check_sheet_blocks(found: dict[str, Any]) -> None:
    """No more blocks are built again than decisions were played with one."""
    if found["recomputed"] > found["decisions"]:
        raise MetricsError("no more sheet blocks can be recomputed than decisions had one")


def check_sheet_cost(found: dict[str, Any]) -> None:
    """The total is the sum of its parts, and no more Episodes are rebuilt than are loaded."""
    if found["total_ms"] != found["play_ms"] + found["writer_ms"] + found["load_ms"]:
        raise MetricsError("the total sheet cost is the sum of play, writer and load")
    if found["rebuilt_episodes"] > found["episodes"]:
        raise MetricsError("no more Episodes can have rebuilt sheet blocks than were loaded")


def check_device_memory(raw: dict[str, Any]) -> None:
    """The device's figures belong to a CUDA learner. ``in_use`` may be below the learner's peak:
    the allocator can give memory back during the phase."""
    found = raw["device_memory_at_end"]
    if raw["device"] == "cpu":
        raise MetricsError("device memory is recorded for a CUDA learner only")
    if found["in_use"] > found["total"]:
        raise MetricsError("the device cannot hold more than it has")


def check_tensor_audit(found: dict[str, Any]) -> None:
    """The audit cannot find more mismatches than the decisions it compared."""
    if found["mismatched"] > found["checked"]:
        raise MetricsError("the tensor audit cannot find more mismatches than it checked")


def check_divergence(found: dict[str, Any], config: RunConfig) -> None:
    """The divergence record is of the config's batching and its counts nest (nothing else)."""
    if found["max_batch"] != config.generation.inference_max_batch:
        raise MetricsError("the divergence record is not of the config's batching")
    if found.get("device") != config.generation.inference_device:
        raise MetricsError("the divergence record is not of the config's inference device")
    if not found["differing"] <= found["sampled"] <= found["decisions"]:
        raise MetricsError("the divergence counts must satisfy differing <= sampled <= decisions")


def check_inference_device(found: dict[str, Any], config: RunConfig) -> None:
    """The device counts belong to a GPU-inference run and agree with themselves (ADR-030 step 4).

    Each worker falls back to its CPU path at most once; a rolled-back (``forced``) generation
    ran no batch on the device, so no worker of it had an allocation to fail; and a generation
    whose workers left no counts (``workers`` 0) has none to report.
    """
    if config.generation.inference_device is None or found["device"] != (
        config.generation.inference_device
    ):
        raise MetricsError("inference device counts are recorded for the config's device only")
    if found["allocation_fallbacks"] > found["workers"]:
        raise MetricsError("a worker makes at most one allocation fallback to its CPU path")
    if found["forced"] and (found["device_batches"] != 0 or found["allocation_fallbacks"] != 0):
        raise MetricsError(
            "a forced (rolled back) generation runs no batch on the device and has no "
            "allocation fallback"
        )
    if found["workers"] == 0 and (
        found["device_batches"] or found["cpu_batches"] or found["allocation_fallbacks"]
    ):
        raise MetricsError("no worker reported counts, so there are none to record")


def answered_on(found: dict[str, Any]) -> str:
    """Where a GPU-inference generation's passes ran, from its ``inference_device`` counts.

    The policy id and the divergence record of such a generation say ``device: cuda`` however it
    ran (the setting is the run's identity); this is what the dashboard shows beside them, so a
    rolled-back or fallen-back generation is not read as the GPU worker's.
    """
    workers, fallbacks = found["workers"], found["allocation_fallbacks"]
    if workers == 0:
        return "no worker reported"
    if found["forced"]:
        return "CPU path (rolled back)"
    if found["device_batches"] == 0:
        if found["cpu_batches"] == 0:
            return "no batched pass"
        return "CPU path (every worker fell back)"
    if fallbacks:
        return f"GPU ({fallbacks} of {workers} workers fell back to the CPU path)"
    return "GPU"


def check_profile(profile: dict[str, Any]) -> None:
    """The profile's lists agree with its totals (the profile is a diagnostic: nothing else)."""
    games, workers = profile["game_processes"], profile["policy_workers"]
    if games["processes"] != len(games["per_process"]):
        raise MetricsError("the profile's game process count is not its list's length")
    if workers["workers"] != len(workers["per_process"]):
        raise MetricsError("the profile's policy worker count is not its list's length")
    if profile["decisions"] != sum(p["decisions"] for p in games["per_process"]):
        raise MetricsError("the profile's decisions are not the game processes' sum")
    if games["cpu_ms"] != sum(p["cpu_ms"] for p in games["per_process"]):
        raise MetricsError("the profile's game process CPU is not the processes' sum")
    if workers["cpu_ms"] != sum(p["cpu_ms"] for p in workers["per_process"]):
        raise MetricsError("the profile's policy worker CPU is not the workers' sum")
