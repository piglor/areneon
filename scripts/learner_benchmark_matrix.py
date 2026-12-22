"""The run matrix and the one-JSON summary of the Colab learner benchmark.

Pure data and standard library only, so the notebook can import it before anything is installed.
``build_cases`` lists the configurations of the production learner step to time (micro-batch,
teacher-fetch workers, teacher cache on or off, precision), most informative first so a time budget
cuts the tail; ``equivalence_pairs`` lists the pairs whose updated networks are compared;
``summarise`` turns the raw record of ``scripts.learner_production_benchmark.run_matrix`` into the
one document the owner pastes back: decisions per second, seconds, peak memory, the step breakdown,
the speed-up over the baseline and the equivalence metrics, with the environment.

Precision is measured only: nothing here changes what the learner runs by default.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_FORMAT = 1
MICRO_BATCHES = (64, 128, 256, 512)
PRECISIONS = ("fp32", "tf32", "bf16")
#: The sweeps of every setting, each a superset of the one before.
SWEEP_PROFILES = ("quick", "standard", "full")
#: ``graphs``: CUDA graphs off and on at the production setting, and the larger minibatches.
#: ``production``: the M-D run as it trains, the micro-batches with CUDA graphs on.
PROFILES = (*SWEEP_PROFILES, "graphs", "production")
#: The production micro-batch (the whole minibatch of 256 in one chunk), the ``graphs`` baseline.
PRODUCTION_MICRO_BATCH = 256
#: Speed-only minibatch overrides of the ``graphs`` profile, each run as one micro-batch. A
#: minibatch changes the learning dynamics (fewer optimiser steps per update), so these rows
#: measure speed, never quality, and have no equivalence pair.
GRAPH_MINIBATCHES = (512, 1024)
#: The network the production M-D plan trains (``scripts.learner_benchmark.MODELS``): the training
#: sizes with the lineage encoder options and the opponent sheet, fed synthetic sheet blocks. The
#: ``graphs`` profile measures it, cases and equivalence pairs alike, whatever the run's model.
PRODUCTION_MODEL = "production-md"
#: The learner as a lineage run takes it today, so every speed-up is read against it.
BASELINE_MICRO_BATCH = 64
GIB = 1 << 30


@dataclasses.dataclass(frozen=True)
class Case:
    """One timed configuration."""

    micro_batch: int
    load_processes: int
    teacher_cache: bool
    precision: str
    #: The learner's CUDA graph replay of the micro-batch step (``cuda_graphs``).
    cuda_graphs: bool = False
    #: A benchmark-only ``ppo.minibatch_size``; ``None`` keeps the production one.
    minibatch: int | None = None
    #: The model measured (``scripts.learner_benchmark.MODELS``); ``None`` is the run's model.
    model: str | None = None
    #: With ``cuda_graphs``: capture the scoring passes too; off replays the steps alone.
    graph_scoring: bool = True

    @property
    def name(self) -> str:
        cache = "cache" if self.teacher_cache else "nocache"
        name = f"mb{self.micro_batch}-lp{self.load_processes}-{cache}-{self.precision}"
        if self.minibatch is not None:
            name += f"-minibatch{self.minibatch}"
        if self.model is not None:
            name += f"-{self.model}"
        if not self.cuda_graphs:
            return name
        return name + ("-graphs" if self.graph_scoring else "-stepgraphs")


def _checked_loaders(loaders: Sequence[int]) -> tuple[int, ...]:
    if not loaders or any(n < 1 for n in loaders):
        raise ValueError("loaders is a non-empty list of worker counts of at least 1")
    return tuple(loaders)


def build_cases(profile: str, loaders: Sequence[int]) -> list[Case]:
    """The configurations of ``profile``, baseline first, without repeats.

    ``quick``: the baseline, the cache at three micro-batches and the two precisions at one.
    ``standard``: the micro-batch by cache sweep at the most workers, the precisions at three
    micro-batches and the other worker counts at the baseline micro-batch.
    ``full``: every micro-batch by workers by cache in fp32, and both precisions at every
    micro-batch.
    ``graphs``: the production M-D network (``PRODUCTION_MODEL``) at the production setting
    (micro-batch 256, cache, fp32) with CUDA graphs off (the baseline), on for the micro-batch
    steps alone and on for the steps and the scoring passes, then each of ``GRAPH_MINIBATCHES``
    as one micro-batch, graphs off and on.
    ``production``: the same network under the M-D training settings (``profile_recipe``), which
    draw no teacher examples: micro-batch 256 with CUDA graphs off (the baseline) and on, then 128
    and 64 with graphs on, for cards with less memory.
    """
    if profile not in PROFILES:
        raise ValueError(f"the profile is one of {PROFILES}, not {profile!r}")
    workers = _checked_loaders(loaders)
    top = max(workers)
    if profile == "production":
        whole, *smaller = sorted(MICRO_BATCHES[:3], reverse=True)
        return [
            Case(size, 1, False, "fp32", graphed, None, PRODUCTION_MODEL)
            for size, graphed in ((whole, False), (whole, True), *((s, True) for s in smaller))
        ]
    if profile == "graphs":
        production = PRODUCTION_MICRO_BATCH
        return [
            Case(production, top, True, "fp32", False, None, PRODUCTION_MODEL),
            Case(production, top, True, "fp32", True, None, PRODUCTION_MODEL, graph_scoring=False),
            Case(production, top, True, "fp32", True, None, PRODUCTION_MODEL),
            *(
                Case(size, top, True, "fp32", graphed, size, PRODUCTION_MODEL)
                for size in GRAPH_MINIBATCHES
                for graphed in (False, True)
            ),
        ]
    low = BASELINE_MICRO_BATCH
    cases = [Case(low, top, False, "fp32")]
    if profile == "quick":
        cases += [Case(mb, top, True, "fp32") for mb in (low, 256, 512)]
        cases += [Case(256, top, True, p) for p in ("bf16", "tf32")]
    else:
        cases += [Case(mb, top, True, "fp32") for mb in MICRO_BATCHES]
        cases += [Case(mb, top, False, "fp32") for mb in MICRO_BATCHES]
        precision_sizes = MICRO_BATCHES if profile == "full" else (low, 256, 512)
        cases += [Case(mb, top, True, p) for p in ("bf16", "tf32") for mb in precision_sizes]
        sizes = MICRO_BATCHES if profile == "full" else (low,)
        cases += [
            Case(mb, n, cache, "fp32")
            for n in sorted(set(workers), reverse=True)
            for mb in sizes
            for cache in (False, True)
        ]
    return list(dict.fromkeys(cases))


def equivalence_pairs(profile: str) -> list[tuple[str, str]]:
    """Variant pairs (``MICRO`` or ``MICRO@PRECISION``) whose one update is compared: the batch
    sizes against the baseline and each precision against fp32. ``graphs``: the eager production
    update against itself (whether the device repeats an update to the bit at all), then against
    the CUDA graph replay (``+graphs``); ``production`` adds the smallest micro-batch."""
    if profile not in PROFILES:
        raise ValueError(f"the profile is one of {PROFILES}, not {profile!r}")
    if profile in ("graphs", "production"):
        size = str(PRODUCTION_MICRO_BATCH)
        pairs = [(size, size), (size, f"{size}+graphs")]
        return pairs if profile == "graphs" else [*pairs, (size, "64")]
    if profile == "quick":
        return [("64", "256"), ("64", "64@bf16")]
    return [("64", "256"), ("64", "512"), ("64", "64@bf16"), ("64", "64@tf32")]


def profile_model(profile: str | None) -> str | None:
    """The model a profile measures whatever the run's model (``None``: the run's own)."""
    return PRODUCTION_MODEL if profile in ("graphs", "production") else None


def profile_recipe(profile: str | None) -> str:
    """The training settings a profile measures: ``md`` (the M-D run's: a fresh network, no anchor
    and no teacher) or ``lineage`` (the M-C lineage's: shared trunk, anchor, teacher)."""
    return "md" if profile == "production" else "lineage"


def _row(entry: dict[str, Any]) -> dict[str, Any]:
    peak = entry.get("peak_memory_bytes")
    return {
        "case": entry["case"],
        "status": entry["status"],
        "recipe": entry.get("recipe"),
        "model": entry.get("model"),
        "micro_batch": entry.get("micro_batch"),
        "load_processes": entry.get("load_processes"),
        "teacher_cache": entry.get("teacher_cache"),
        "precision": entry.get("precision"),
        "cuda_graphs": entry.get("cuda_graphs"),
        "graph_scoring": entry.get("graph_scoring"),
        "graph_stats": entry.get("graph_stats"),
        "minibatch_size": entry.get("minibatch_size"),
        "optimiser_steps_per_iteration": entry.get("optimiser_steps_per_iteration"),
        "median_seconds": entry.get("median_seconds"),
        "decisions_per_second": entry.get("samples_per_second"),
        "peak_memory_gib": None if peak is None else peak / GIB,
        "phase_share": entry.get("phase_share"),
        "phase_seconds": entry.get("phase_seconds"),
        "teacher_fetch_detail": entry.get("teacher_fetch_detail"),
    }


def _equivalence_row(entry: dict[str, Any]) -> dict[str, Any]:
    if "parameters" not in entry:
        return dict(entry)
    return {
        "pair": entry["pair"],
        "status": "ok",
        "probe_decisions": entry["probe_decisions"],
        "bit_identical": entry.get("bit_identical"),
        "parameter_max_abs_element": entry["parameters"].get("max_abs_element"),
        "parameter_relative_max": entry["parameters"]["relative_max"],
        "policy_kl_mean": entry["policy_between_variants"]["kl_mean"],
        "policy_kl_max": entry["policy_between_variants"]["kl_max"],
        "top1_agreement": entry["policy_between_variants"]["top1_agreement"],
        "value_mse": entry["value_mse_between_variants"],
        "update_moved_policy_kl_mean": entry["policy_start_to_end"]["first"]["kl_mean"],
    }


def summarise(record: dict[str, Any]) -> dict[str, Any]:
    """The one JSON: ranked cases, the best one, the equivalence metrics and the environment.

    ``record`` is what ``run_matrix`` returns; it is kept, without the utilisation readings, under
    ``raw`` so nothing measured is lost.
    """
    results = record["results"]
    measured = [r for r in results if r["status"] == "ok"]
    baseline = next((r for r in measured if r.get("case") == _baseline_name(results)), None)
    base_speed = baseline["samples_per_second"] if baseline else None
    rows = []
    for entry in results:
        row = _row(entry)
        speed = row["decisions_per_second"]
        usable = entry["status"] == "ok" and speed
        row["speedup_vs_baseline"] = speed / base_speed if usable and base_speed else None
        rows.append(row)
    ranked = [r for r in rows if r["status"] == "ok" and r["decisions_per_second"]]
    best = max(ranked, key=lambda r: r["decisions_per_second"], default=None)
    raw = {
        **record,
        "results": [{k: v for k, v in e.items() if k != "utilisation_readings"} for e in results],
    }
    return {
        "summary_format": SUMMARY_FORMAT,
        "environment": record["environment"],
        "profile": record.get("profile"),
        "baseline": baseline["case"] if baseline else None,
        "best": best,
        "cases": rows,
        "not_run": [r["case"] for r in results if r["status"] == "skipped_time_budget"],
        "teacher_cache_build_seconds": record.get("teacher_cache_build_seconds"),
        "equivalence": [_equivalence_row(e) for e in record["equivalence"]],
        "raw": raw,
    }


def _baseline_name(results: Sequence[dict[str, Any]]) -> str | None:
    """The first case of the run is the baseline (``build_cases`` puts it first)."""
    return results[0].get("case") if results else None


def parse_nvidia_smi(text: str) -> dict[str, Any]:
    """The first GPU of ``nvidia-smi --query-gpu=name,memory.total,driver_version
    --format=csv,noheader``: name, memory in MiB and driver version."""
    lines = text.strip().splitlines()
    fields = [f.strip() for f in lines[0].split(",")] if lines else []
    if len(fields) != 3 or not fields[1].endswith(" MiB") or not fields[1][:-4].isdigit():  # noqa: PLR2004
        raise ValueError("the nvidia-smi output is not 'name, N MiB, driver'")
    return {
        "gpu_name": fields[0],
        "gpu_memory_mib": int(fields[1][:-4]),
        "driver_version": fields[2],
    }
