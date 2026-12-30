"""Inference throughput of one GPU on synthetic queries (the Colab inference benchmark).

The timed code is the repo's own ``BucketedInference``: the fixed-shape forward passes, the
CUDA graphs and the pinned-host hand-over that the per-GPU inference service uses. The networks
have the production model sizes of ``config/training`` with seeded random weights; the queries
are the encoded decisions of the committed random-play corpus (synthetic, CC0), exactly as the
learner benchmark gets its data. No team of a real player is read, nothing is downloaded and no
weight or checkpoint is written.

For each role (preview, battle) and each bucket size (rows per replay) the record has:

* ``graph``: the GPU time of one replay of the captured graph, inputs resident (CUDA events);
  the replay runs on the filler rows the graph was captured with, which costs the same as real
  rows because the shapes are fixed;
* ``eager``: the same forward run eagerly on a device-resident batch (it leaves out the
  device-to-host copy of the outputs that ``pipeline`` includes);
* ``pipeline``: a replay as the service does it, from a pinned host batch: copy in, graph,
  copy out, wait;
* ``python_collate``: the same with the batch padded and stacked in Python for every replay;
* ``host_to_device``: the copy of one pinned batch to the device, with its size in bytes;
* peak device memory of the configuration (the graphs of both roles and the runs).

Every time also comes as decisions per second (rows of a replay over its time). The widths of
the buckets are the ones the role's queries mostly use: one candidate width per role.

``bf16`` is a what-if that the service does not use (it needs a GPU with native bf16: L4, A100
or H100, not a T4; elsewhere its entries read ``unsupported``): the same forward under
``torch.autocast(bfloat16)``, captured as a graph in that mode. Its outputs are compared with
the fp32 outputs on the same queries (largest absolute difference of the logits of the real
candidates, of the values and of the probabilities, and how often the best candidate agrees).

``--compare-rows`` asks another question: what does a replay cost with fewer rows, and does a
decision get the same bits? For each role and each candidate width of the service (``--widths``)
the largest of ``--rows`` is measured twice and every other one once, in fp32. Each entry has the
GPU time of the graph (``graph_ms``), the time of a replay that carries ``--served`` decisions
(``served_ms``), and how far the same decisions' outputs are from those of the largest row count:
``bit_equal``, the largest differences, and ``max_action_change`` and ``mean_action_change``:
half the summed difference of a decision's probabilities, a bound on how often another action
is drawn. ``best_changed`` counts the decisions with another best candidate whose two best were
more than 10 ppm apart, ``best_changed_close`` the others.

With ``--run-dir`` and ``--generation`` the decisions are those of that played generation, all of
them (``--most`` does not apply), and the networks are the ones that played it. One decision in a
hundred is then also scored alone on the CPU, as a generation's re-score does: ``cpu_max_ppm`` is
the largest difference of a probability and ``cpu_differing`` counts the draws that end in another
action. ``whole`` in the record adds the widths up for each row count, for both roles.

A decision with more Pokémon rows than the fixed shape holds (an Illusion) is left out, because
the service refuses it as well; the record counts them.

``python -m scripts.inference_benchmark --help``, from the repo root, runs the same sweep.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import torch
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import trajectories
from areneon_ml.learner.trainer import configure_learner, to_device
from areneon_ml.loop import layout
from areneon_ml.model.batch import Batch, collate
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, PolicyNetwork, init_network
from areneon_ml.native_play import setup
from areneon_ml.native_play.buckets import (
    DEFAULT_CANDIDATE_BUCKETS,
    WIDE_FROM,
    WIDE_ROWS,
    bucket_index,
    make_buckets,
)
from areneon_ml.native_play.inference import BucketedInference, token_rows_of
from areneon_ml.native_play.softmax import FULL_TEMPERATURE_PPM, tempered_masked_softmax
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_benchmark as lb

PRECISIONS = ("fp32", "bf16")
DEFAULT_ROWS = (1, 8, 32, 128, 512, 2048)
RESULT_FORMAT = 1
CLOSE = 10e-6  # two best candidates that are nearer than this may change places by rounding
RESCORED_EVERY = 100  # the re-score of a generation takes one decision in a hundred as well
BenchmarkError = lb.BenchmarkError


def scored_forward(
    network: PolicyNetwork,
    batch: Batch,
    precision: str,
    temperature_ppm: int = FULL_TEMPERATURE_PPM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits, values and tempered probabilities of one forward, in fp32 or under bf16 autocast.

    The outputs are float32 in both precisions. The autocast cache is off because a graph
    capture cannot hold it.
    """
    if precision not in PRECISIONS:
        raise BenchmarkError(f"the precision is one of {PRECISIONS}, not {precision!r}")
    device_type = batch.cand_mask.device.type
    with torch.inference_mode():
        context: contextlib.AbstractContextManager[Any] = (
            torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False)
            if precision == "bf16"
            else contextlib.nullcontext()
        )
        with context:
            output = network(batch)
        logits, value = output.logits.float(), output.value.float()
        return logits, value, tempered_masked_softmax(logits, batch.cand_mask, temperature_ppm)


class AutocastInference(BucketedInference):
    """The service's inference with the forward under bf16 autocast (a what-if, not served)."""

    def _forward(self, role: str, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return scored_forward(self._networks[role], batch, "bf16", self.temperature_ppm)


# ---------------------------------------------------------------- synthetic queries


def role_queries(
    decisions: int, model: str, device_name: str
) -> tuple[RunConfig, GameData, dict[str, list[EncodedQuery]]]:
    """The run config, the game data and the encoded queries per role of the random-play corpus."""
    config = lb.benchmark_config(model, 256, 1, device_name)
    game = GameData.from_table(json.loads(engine_data_path(ACTIVE_FORMAT).read_text()))
    steps, _ = lb.synthetic_set(config, game, decisions)
    pool: dict[str, list[EncodedQuery]] = {role: [] for role in ROLES}
    for trajectory in steps:
        pool[trajectory.role] += [step.query for step in trajectory.steps]
    return config, game, pool


def servable(
    pool: Mapping[str, Sequence[EncodedQuery]], token_rows: int
) -> tuple[dict[str, list[EncodedQuery]], dict[str, int]]:
    """The queries that fit the fixed Pokémon rows of a replay, and how many of each role do not."""
    kept = {r: [q for q in qs if q.mon_cat.shape[0] <= token_rows] for r, qs in pool.items()}
    return kept, {role: len(pool[role]) - len(kept[role]) for role in pool}


def round_queries(
    run_dir: Path, generation: int, device_name: str, processes: int = 1
) -> tuple[RunConfig, GameData, dict[str, list[EncodedQuery]], dict[str, PolicyNetwork]]:
    """A played generation's decisions and the networks that played them. Only reads the run."""
    config = read_run_config(layout.read_json(run_dir / "run-config.json"))
    config = dataclasses.replace(config, device=device_name)
    game = GameData.from_table(json.loads(engine_data_path(ACTIVE_FORMAT).read_text()))
    played = layout.generation_dir(run_dir, generation)
    training_set = layout.read_json(played / "training-set.json")
    found = trajectories(
        played / "stream.jsonl",
        training_set,
        {role: Encoder(game, config.model.encoder) for role in ROLES},
        training_set["behaviour_policy_id"],
        processes,
        routed_behaviour_policy_id=training_set.get("routed_behaviour_policy_id"),
    )
    pool: dict[str, list[EncodedQuery]] = {role: [] for role in ROLES}
    for trajectory in found:
        pool[trajectory.role] += [step.query for step in trajectory.steps]
    before = layout.read_json(layout.generation_dir(run_dir, generation - 1) / "manifest.json")
    ids = before["checkpoints"]
    return config, game, pool, setup.load_pair(run_dir, ids["preview"], ids["battle"], game)


def role_width(queries: Sequence[EncodedQuery], widths: Sequence[int]) -> int:
    """The candidate width the most queries of a role fall into."""
    buckets = make_buckets(widths)
    counts = Counter(bucket_index(q.pending.shape[0], buckets) for q in queries)
    return buckets[counts.most_common(1)[0][0]].max_candidates


def fit_rows(queries: Sequence[EncodedQuery], width: int, rows: int) -> list[EncodedQuery]:
    """``rows`` queries of at most ``width`` candidates, cycling through the role's queries."""
    fitting = [q for q in queries if q.pending.shape[0] <= width]
    if not fitting:
        raise BenchmarkError(f"no query has at most {width} candidates")
    return [fitting[i % len(fitting)] for i in range(rows)]


# ---------------------------------------------------------------- measuring


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":  # pragma: no cover (needs a CUDA device)
        torch.cuda.synchronize(device)


def median_seconds(
    run: Callable[[], object],
    device: torch.device,
    repeats: int,
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """The median of ``repeats`` timed calls of ``run``, the device synchronised around each."""
    if repeats < 1 or warmup < 0:
        raise BenchmarkError("repeats must be at least 1 and warmup not negative")
    for _ in range(warmup):
        run()
    seconds: list[float] = []
    for _ in range(repeats):
        _synchronise(device)
        started = clock()
        run()
        _synchronise(device)
        seconds.append(clock() - started)
    return statistics.median(seconds)


def graph_milliseconds(
    inference: BucketedInference, role: str, index: int, repeats: int
) -> float | None:
    """Mean GPU time of one replay of the bucket's graph; ``None`` without a graph."""
    if not inference.use_graphs:
        return None
    return inference.graph_milliseconds(role, index, repeats)  # pragma: no cover


def batch_bytes(batch: Batch) -> int:
    """The bytes of the tensors of a batch."""
    return sum(
        t.numel() * t.element_size() for t in vars(batch).values() if isinstance(t, torch.Tensor)
    )


def rate(rows: int, seconds: float | None) -> float | None:
    """Decisions per second of a replay of ``rows`` rows that took ``seconds``."""
    return None if not seconds else rows / seconds


def measure_role(  # noqa: PLR0913, PLR0917
    inference: BucketedInference,
    network: PolicyNetwork,
    role: str,
    index: int,
    queries: Sequence[EncodedQuery],
    precision: str,
    repeats: int,
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Every time of one (role, bucket) of one precision; see the module docstring."""
    device = inference.device
    rows = inference.buckets[index].rows
    pinned = inference.prepare(role, index, queries, pin=True)
    resident = to_device(inference.prepare(role, index, queries), device)
    # replays the graph on the filler rows it was captured with: shapes, not values, set the cost
    graph_ms = graph_milliseconds(inference, role, index, 50)
    timings = {
        "eager": median_seconds(
            lambda: scored_forward(network, resident, precision, inference.temperature_ppm),
            device,
            repeats,
            warmup,
            clock,
        ),
        "pipeline": median_seconds(
            lambda: inference.replay(role, index, pinned), device, repeats, warmup, clock
        ),
        "python_collate": median_seconds(
            lambda: inference.forward_rows(role, index, queries), device, repeats, warmup, clock
        ),
        "host_to_device": median_seconds(
            lambda: to_device(pinned, device), device, repeats, warmup, clock
        ),
    }
    out: dict[str, Any] = {
        "role": role,
        "precision": precision,
        "rows": rows,
        "candidate_width": inference.buckets[index].max_candidates,
        "graph_ms": graph_ms,
        "graph_decisions_per_second": rate(rows, None if graph_ms is None else graph_ms / 1000),
        "batch_bytes": batch_bytes(pinned),
    }
    for name, seconds in timings.items():
        out[f"{name}_ms"] = seconds * 1000
        out[f"{name}_decisions_per_second"] = rate(rows, seconds)
    return out


Outputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def accuracy(reference: Outputs, other: Outputs, queries: Sequence[EncodedQuery]) -> dict[str, Any]:
    """How far ``other``'s (logits, values, probabilities) are from ``reference``'s."""
    ref_logits, ref_value, ref_probs = reference
    logits, value, probs = other
    counts = torch.tensor([q.pending.shape[0] for q in queries])
    real = torch.arange(ref_logits.shape[1])[None, :] < counts[:, None]
    ref_best = ref_logits.masked_fill(~real, float("-inf")).argmax(dim=1)
    best = logits.masked_fill(~real, float("-inf")).argmax(dim=1)
    return {
        "max_abs_logit_difference": float((logits - ref_logits).abs()[real].max()),
        "max_abs_value_difference": float((value - ref_value).abs().max()),
        "max_abs_probability_difference": float((probs - ref_probs).abs().max()),
        "best_candidate_agreement": float((ref_best == best).float().mean()),
    }


def peak_memory(device: torch.device) -> int | None:
    """The largest device memory allocated since the last reset, ``None`` off CUDA."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device)  # pragma: no cover


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":  # pragma: no cover (needs a CUDA device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_precision(  # noqa: PLR0913
    *,
    precision: str,
    rows: int,
    networks: Mapping[str, PolicyNetwork],
    fillers: Mapping[str, EncodedQuery],
    device: torch.device,
    pool: Mapping[str, Sequence[EncodedQuery]],
    widths: Mapping[str, int],
    repeats: int,
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[dict[str, Any]], dict[str, Outputs]]:
    """One precision at one bucket size: its entries and its outputs per role (CPU tensors).

    The inference lives only inside this call, so its graphs and buffers are freed before the
    next precision is built and the peak memory is its own.
    """
    candidate_widths = sorted(set(widths.values()))
    gc.collect()  # a reference cycle must not keep the previous instance's buffers alive
    reset_peak(device)
    kind = BucketedInference if precision == "fp32" else AutocastInference
    inference = kind(networks, fillers, device, candidate_widths=candidate_widths, rows=rows)
    entries: list[dict[str, Any]] = []
    outputs: dict[str, Outputs] = {}
    for role in ROLES:
        index = candidate_widths.index(widths[role])
        queries = fit_rows(pool[role], widths[role], rows)
        entries.append(
            measure_role(
                inference, networks[role], role, index, queries, precision, repeats, warmup, clock
            )
        )
        outputs[role] = inference.forward_rows(role, index, queries)
    peak = peak_memory(device)
    for entry in entries:
        entry["peak_memory_bytes"] = peak
        entry["status"] = "ok"
    return entries, outputs


def run_rows(  # noqa: PLR0913
    *,
    rows: int,
    networks: Mapping[str, PolicyNetwork],
    fillers: Mapping[str, EncodedQuery],
    device: torch.device,
    pool: Mapping[str, Sequence[EncodedQuery]],
    widths: Mapping[str, int],
    repeats: int,
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> list[dict[str, Any]]:
    """The entries of one bucket size: fp32, then bf16 with its accuracy against the fp32 outputs.

    One precision is built, measured and freed at a time. A device without bf16 gets
    ``unsupported`` entries for bf16.
    """
    entries: list[dict[str, Any]] = []
    reference: dict[str, Outputs] = {}
    try:
        for precision in PRECISIONS:
            if not lb.precision_supported(precision, device):
                entries += [
                    {"rows": rows, "role": role, "precision": precision, "status": "unsupported"}
                    for role in ROLES
                ]
                continue
            found, outputs = run_precision(
                precision=precision, rows=rows, networks=networks, fillers=fillers,
                device=device, pool=pool, widths=widths, repeats=repeats, warmup=warmup,
                clock=clock,
            )  # fmt: skip
            if precision == "fp32":
                reference = outputs
            else:
                for entry in found:
                    role = entry["role"]
                    entry["accuracy_vs_fp32"] = accuracy(
                        reference[role], outputs[role], fit_rows(pool[role], widths[role], rows)
                    )
            entries += found
            reset_peak(device)
    except torch.cuda.OutOfMemoryError:  # pragma: no cover (needs a CUDA device)
        entries = [{"rows": rows, "status": "out_of_memory"}]
    finally:
        reset_peak(device)
    return entries


def shape_rows(rows: Sequence[int], width: int) -> tuple[int, ...]:
    """The row counts to compare at ``width``: never more than the service gives that width."""
    most = WIDE_ROWS if width >= WIDE_FROM else max(rows)
    return tuple(dict.fromkeys(min(count, most) for count in rows))


def difference(
    reference: Outputs, other: Outputs, queries: Sequence[EncodedQuery]
) -> dict[str, Any]:
    """Whether the outputs of the same queries are the same bits, and how far apart they are."""
    change = (other[2].double() - reference[2].double()).abs().sum(dim=1) / 2
    best, second = reference[2].topk(2, dim=1).values.T
    # argmax over the probabilities: padding has exactly 0, so it is never the best
    moved = reference[2].argmax(dim=1) != other[2].argmax(dim=1)
    clear = best - second > CLOSE
    return {
        "bit_equal": all(torch.equal(a, b) for a, b in zip(reference, other, strict=True)),
        "queries_with_a_difference": int((other[2] != reference[2]).any(dim=1).sum()),
        "max_action_change": float(change.max()),
        "mean_action_change": float(change.mean()),
        "best_changed": int((moved & clear).sum()),
        "best_changed_close": int((moved & ~clear).sum()),
        **accuracy(reference, other, queries),
    }


def alone_on_the_cpu(network: PolicyNetwork, queries: Sequence[EncodedQuery]) -> list[torch.Tensor]:
    """The probabilities of every ``RESCORED_EVERY``th decision, each in a forward of its own."""
    return [scored_forward(network, collate([q]), "fp32")[2][0] for q in queries[::RESCORED_EVERY]]


def against_the_cpu(alone: Sequence[torch.Tensor], other: Outputs) -> dict[str, Any]:
    """How far the same decisions are from the CPU's, in ppm, and how many draws differ."""
    draws = torch.rand(len(alone), generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    largest = differing = 0
    for turn, (mine, draw) in enumerate(zip(alone, draws, strict=True)):
        theirs = other[2][turn * RESCORED_EVERY][: len(mine)]
        ppm = [(p.double() * 1_000_000).round() for p in (mine, theirs)]
        largest = max(largest, int((ppm[0] - ppm[1]).abs().max()))
        first, second = (int((p.cumsum(0) <= draw * p.sum()).sum()) for p in ppm)
        differing += first != second
    return {"cpu_compared": len(alone), "cpu_max_ppm": largest, "cpu_differing": differing}


def worst(values: Sequence[float]) -> float:
    """The largest, or NaN when one of them is: ``max`` alone may drop it."""
    return next((v for v in values if math.isnan(v)), max(values))


def whole(entries: Sequence[Mapping[str, Any]], rows: Sequence[int]) -> list[dict[str, Any]]:
    """Each row count over all widths and both roles. The first one is its own repeat; a width that
    never gets that many rows counts with the most it gets."""
    out = []
    for count in rows:
        of = [
            e
            for e in entries
            if e["compared"]
            and e["against_rows"] is not None
            and e["rows"] == min(count, e["against_rows"])
        ]
        total: dict[str, Any] = {"rows": count, "compared": sum(e["compared"] for e in of)}
        if of:
            changed = sum(e["mean_action_change"] * e["compared"] for e in of)
            total |= {
                "bit_equal": all(e["bit_equal"] for e in of),
                "mean_action_change": changed / total["compared"],
                "expected_changed_actions": changed,
            }
            for name in ("best_changed", "best_changed_close", "cpu_compared", "cpu_differing"):
                total[name] = sum(e.get(name, 0) for e in of)
            for name in (
                "max_abs_probability_difference",
                "max_abs_value_difference",
                "cpu_max_ppm",
            ):
                total[name] = worst([e.get(name, 0) for e in of])
        out.append(total)
    return out


def all_outputs(
    inference: BucketedInference, role: str, queries: Sequence[EncodedQuery]
) -> Outputs:
    """The outputs of ``queries`` from the only bucket of ``inference``, in full replays."""
    rows = inference.buckets[0].rows
    parts = [
        inference.forward_rows(role, 0, queries[at : at + rows])
        for at in range(0, len(queries), rows)
    ]
    logits, values, probabilities = zip(*parts, strict=True)
    return torch.cat(logits), torch.cat(values), torch.cat(probabilities)


def compare_rows(  # noqa: PLR0913
    *,
    rows: Sequence[int],
    networks: Mapping[str, PolicyNetwork],
    fillers: Mapping[str, EncodedQuery],
    device: torch.device,
    pool: Mapping[str, Sequence[EncodedQuery]],
    widths: Sequence[int],
    most: int | None,
    served: int,
    repeats: int,
    warmup: int,
    rescore: bool = False,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[dict[str, Any]], None] = lambda _entry: None,
) -> list[dict[str, Any]]:
    """Every row count at every width against the first one; see the module docstring.

    At most ``most`` different decisions are compared (None: all), the ones the service gives that
    width, and with ``rescore`` some of them with the CPU. A replay is timed with ``served`` of
    them, or with the filler query where no decision has it.
    """
    make_buckets(widths)  # refuses widths that are no bucket set
    if rows[0] != max(
        rows
    ):  # ``whole`` tells a repeat of the first from a count of its own by this
        raise BenchmarkError("the largest row count comes first: the others are held to it")
    entries: list[dict[str, Any]] = []
    on_cpu = {role: deepcopy(networks[role]).cpu().eval() for role in ROLES} if rescore else {}
    for index, width in enumerate(widths):
        counts = shape_rows(rows, width)
        low = widths[index - 1] if index else 0
        own = {
            role: [q for q in pool[role] if low < q.pending.shape[0] <= width][:most]
            for role in ROLES
        }
        alone = {role: alone_on_the_cpu(on_cpu[role], own[role]) for role in on_cpu}
        reference: dict[str, Outputs] = {}
        for turn, count in enumerate((counts[0], *counts)):
            gc.collect()
            reset_peak(device)
            inference = BucketedInference(
                networks, fillers, device, candidate_widths=(width,), rows=count
            )
            for role in ROLES:
                timed = (own[role] or [fillers[role]])[: min(served, count)]
                seconds = median_seconds(
                    partial(inference.forward_rows, role, 0, timed),
                    device,
                    repeats,
                    warmup,
                    clock,
                )
                entry: dict[str, Any] = {
                    "role": role,
                    "candidate_width": width,
                    "rows": count,
                    "against_rows": counts[0] if turn else None,
                    "graph_ms": graph_milliseconds(inference, role, 0, 50),
                    "served": len(timed),
                    "served_ms": seconds * 1000,
                    "compared": len(own[role]),
                    "status": "ok",
                }
                if own[role]:
                    outputs = all_outputs(inference, role, own[role])
                    if turn:
                        entry |= difference(reference[role], outputs, own[role])
                        if rescore:
                            entry |= against_the_cpu(alone[role], outputs)
                    else:
                        reference[role] = outputs
                entries.append(entry)
                progress(entry)
            del inference
    return entries


def run_sweep(  # noqa: PLR0913
    *,
    commit: str,
    device_name: str = "cuda",
    model: str = "public",
    rows: Sequence[int] = DEFAULT_ROWS,
    decisions: int = 2000,
    repeats: int = 20,
    warmup: int = 3,
    budget_seconds: float | None = None,
    compare: Sequence[int] | None = None,
    most: int = 512,
    served: int = 36,
    played: tuple[Path, int] | None = None,
    processes: int = 1,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[dict[str, Any]], None] = lambda _entry: None,
) -> dict[str, Any]:
    """The sweep over bucket sizes; the results record, ready to write.

    Bucket sizes still waiting when ``budget_seconds`` has passed are recorded as skipped. With
    ``compare`` (candidate widths) the record holds ``compare_rows`` instead.
    """
    if played is not None:
        config, game, pool, networks = round_queries(*played, device_name, processes)
        device = configure_learner(config)
    else:
        config, game, pool = role_queries(decisions, model, device_name)
        device = configure_learner(config)
        networks = {
            role: init_network(role, game, config.model, seed)
            for role, seed in (("preview", config.init_preview), ("battle", config.init_battle))
        }
    fillers = setup.fillers(networks, game)
    pool, left_out = servable(pool, token_rows_of(networks))
    widths = {role: role_width(pool[role], DEFAULT_CANDIDATE_BUCKETS) for role in ROLES}
    torch.manual_seed(0)
    started = clock()
    results: list[dict[str, Any]] = []
    if compare is not None:
        rows = sorted(rows, reverse=True)
        results = compare_rows(
            rows=rows, networks=networks, fillers=fillers, device=device, pool=pool,
            widths=compare, most=most if played is None else None, served=served,
            repeats=repeats, warmup=warmup, rescore=played is not None, clock=clock,
            progress=progress,
        )  # fmt: skip
        reached = sum(e["compared"] for e in results if e["against_rows"] is None)
        if played is not None and reached != sum(len(pool[role]) for role in ROLES):
            raise BenchmarkError("the widths do not hold every decision of the generation")
    for size in rows if compare is None else ():
        if budget_seconds is not None and clock() - started > budget_seconds:
            found: list[dict[str, Any]] = [{"rows": size, "status": "skipped_time_budget"}]
        else:
            found = run_rows(
                rows=size,
                networks=networks,
                fillers=fillers,
                device=device,
                pool=pool,
                widths=widths,
                repeats=repeats,
                warmup=warmup,
                clock=clock,
            )
        for entry in found:
            results.append(entry)
            progress(entry)
    return {
        "result_format": RESULT_FORMAT,
        "data": "synthetic: the committed random-play corpus of the Reg M-C format, encoded",
        "model": model,
        "environment": lb.environment(device, commit),
        "synthetic_queries_per_role": {role: len(pool[role]) for role in ROLES},
        "queries_left_out_per_role": left_out,
        **({} if compare is None else {"whole": whole(results, rows)}),
        "candidate_width_per_role": widths,
        "repeats": repeats,
        "warmup": warmup,
        "precision_note": (
            "fp32 is what the inference service runs. bf16 is a what-if the service does not use: "
            "the same forward under torch.autocast(bfloat16), captured as a graph in that mode; "
            "accuracy_vs_fp32 is its cost on the same queries."
        ),
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=Path("inference-benchmark.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="public", choices=("public", "tiny"))
    parser.add_argument("--rows", type=int, nargs="+", default=list(DEFAULT_ROWS))
    parser.add_argument("--decisions", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--budget-seconds", type=float, default=None)
    parser.add_argument("--compare-rows", action="store_true")
    parser.add_argument("--widths", type=int, nargs="+", default=list(DEFAULT_CANDIDATE_BUCKETS))
    parser.add_argument("--most", type=int, default=512, help="decisions compared at each width")
    parser.add_argument("--served", type=int, default=36, help="decisions in a timed replay")
    parser.add_argument("--run-dir", type=Path, help="take a played generation's decisions")
    parser.add_argument("--generation", type=int, default=1)
    parser.add_argument("--load-processes", type=int, default=1)
    args = parser.parse_args(argv)
    if args.run_dir is not None and not args.compare_rows:
        parser.error("--run-dir is only for --compare-rows")
    record = run_sweep(
        commit=lb.head_commit(),
        device_name=args.device,
        model=args.model,
        rows=args.rows,
        decisions=args.decisions,
        repeats=args.repeats,
        warmup=args.warmup,
        budget_seconds=args.budget_seconds,
        compare=args.widths if args.compare_rows else None,
        most=args.most,
        served=args.served,
        played=None if args.run_dir is None else (args.run_dir, args.generation),
        processes=args.load_processes,
        progress=lambda e: print(json.dumps(e)),
    )
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
