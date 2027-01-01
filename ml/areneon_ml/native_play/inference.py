"""Bucketed forward passes on static buffers, replayed as CUDA graphs (ADR-032 §2, §3, §4).

One ``BucketedInference`` serves the Battle and Preview networks. For each (role, bucket) it owns a
static input batch of fixed shape (``rows`` queries, ``token_rows`` Pokémon rows, ``max_candidates``
candidates), a forward pass over it and the tempered masked softmax. On CUDA the pass is captured
once as a graph and replayed; the CPU twin runs the same code eagerly on the same static buffers,
so CI exercises everything but the capture itself.

Everything runs fp32 with TF32 off, on ONE dedicated stream issued from ONE thread (cuBLAS's
single-stream reproducibility condition). Whether a query's logits depend on its row, its
neighbours or the padding is measured by ``rinv``; it is never assumed.
"""

from __future__ import annotations

import dataclasses
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from areneon_ml.model.batch import Batch, collate
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import ROLES, PolicyNetwork
from areneon_ml.native_play.buckets import (
    DEFAULT_CANDIDATE_BUCKETS,
    Bucket,
    Replay,
    graph_config,
    graph_config_hash,
    make_buckets,
    plan_replays,
)
from areneon_ml.native_play.softmax import FULL_TEMPERATURE_PPM, tempered_masked_softmax

CUBLAS_WORKSPACE = ":4096:8"
POLL_SECONDS = 0.0002  # the wait on a replay's done event sleeps between polls instead of spinning


class InferenceError(RuntimeError):
    """The inference cannot serve the request (an unsupported layout, a missing role)."""


def configure_native_inference(device: torch.device) -> None:
    """Process-wide setup, once, before the first CUDA call (the learner's rules, TF32 off)."""
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise InferenceError("cuda was asked for, but this torch has no usable CUDA device")
        # cuBLAS is deterministic only with a fixed workspace; set before the first CUDA call.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    torch.use_deterministic_algorithms(True, warn_only=device.type == "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)


@dataclass(frozen=True)
class Scored:
    """One query's answer: probabilities over its own candidates (float32) and the value."""

    probabilities: torch.Tensor  # float32 [n_candidates], on the CPU
    value: float


@dataclass
class _Slot:
    """The static buffers and forward of one (role, bucket)."""

    static: Batch
    logits: torch.Tensor
    value: torch.Tensor
    probabilities: torch.Tensor
    filler_row: dict[str, torch.Tensor]
    """One row of filler per static field, on the device: what a stale row is reset to."""
    graph: Any = None  # torch.cuda.CUDAGraph on CUDA, None for the CPU twin
    live: int = 0
    """The leading rows of ``static`` that may hold something other than filler."""


@dataclass
class _Lane:
    """The host buffers of one call on its way: one (role, bucket)'s whole fixed shape, in pinned
    memory on CUDA. The card reads and writes them while the thread does other work, so a lane
    belongs to one call from its issue to its end."""

    fields: dict[str, torch.Tensor]
    probabilities: torch.Tensor


@dataclass
class Issued:
    """A forward given to the device whose answers have not been taken yet."""

    role: str
    index: int
    count: int
    lane: _Lane
    done: Any = None  # the event behind its last copy on CUDA, None for the CPU twin


def token_rows_of(networks: Mapping[str, PolicyNetwork]) -> int:
    """The fixed token rows of the captured graphs: both sides' ``max_team`` Pokémon.

    A query with more rows (an Illusion phantom entry, which ``max_team`` does not count) does
    not fit the fixed shape and is refused when it is served.
    """
    return 2 * max(n.config.encoder.max_team for n in networks.values())


def _new_stream(device: torch.device) -> torch.cuda.Stream | None:
    """The one dedicated stream of a CUDA device, none for the CPU twin."""
    if device.type != "cuda":
        return None
    return torch.cuda.Stream(device)  # type: ignore[no-untyped-call]  # pragma: no cover


def _fields(batch: Batch) -> list[str]:
    return [
        f.name
        for f in dataclasses.fields(batch)
        if isinstance(getattr(batch, f.name), torch.Tensor)
    ]


def _check_layout(query: EncodedQuery) -> None:
    if query.thr_idx is not None:
        raise InferenceError("probe-damage/2 row layouts are not served by the bucketed forward")


def _wait(done: Any) -> None:  # pragma: no cover (needs a CUDA device)
    """Block until a recorded event completes, sleeping between polls.

    ``Event.synchronize`` showed as ``sched_yield`` for the whole replay in the M-C dry run's
    profile (a third of the host's samples; the event is already ``blocking=True``, so the
    attribution is to be confirmed). A completed event returns at once, otherwise the poll sleeps
    ``POLL_SECONDS`` between checks; the latency and CPU of this wait are measured after the
    M-C window.
    """
    if done.query():
        return
    while True:
        time.sleep(POLL_SECONDS)
        if done.query():
            return


def capture_order(
    roles: Iterable[str], buckets: Sequence[Bucket], largest_first: bool
) -> list[tuple[str, int]]:
    """The order in which the forward of every (role, bucket) is captured.

    All graphs share one memory pool, and a later capture reuses what an earlier one gave back, but
    only in blocks that are large enough. ``largest_first`` begins with the most candidates in all
    rows together, so that the smaller captures can live in the blocks of the larger ones.
    """
    keys = [(role, index) for role in sorted(roles) for index in range(len(buckets))]
    if not largest_first:
        return keys
    return sorted(keys, key=lambda key: -buckets[key[1]].rows * buckets[key[1]].max_candidates)


class BucketedInference:
    """Fixed-shape forward passes of both networks, with the softmax and the static buffers."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        networks: Mapping[str, PolicyNetwork],
        fillers: Mapping[str, EncodedQuery],
        device: torch.device,
        candidate_widths: Sequence[int] = DEFAULT_CANDIDATE_BUCKETS,
        rows: int | None = None,
        temperature_ppm: int = FULL_TEMPERATURE_PPM,
        graphs: bool | None = None,
        largest_first: bool = False,
    ) -> None:
        if set(networks) != set(ROLES) or set(fillers) != set(ROLES):
            raise InferenceError(f"one network and one filler query per role: {sorted(ROLES)}")
        for query in fillers.values():
            _check_layout(query)
            if query.pending.shape[0] > candidate_widths[0]:
                raise InferenceError("a filler query must fit the smallest bucket")
        self.device = device
        self.buckets: tuple[Bucket, ...] = make_buckets(candidate_widths, rows)
        self.temperature_ppm = temperature_ppm
        self.use_graphs = device.type == "cuda" if graphs is None else graphs
        if self.use_graphs and device.type != "cuda":
            raise InferenceError("CUDA graphs need a CUDA device")
        configure_native_inference(device)
        self.token_rows = token_rows_of(networks)
        self._fillers = dict(fillers)
        self._networks = {role: net.to(device).eval() for role, net in networks.items()}
        self.stream: torch.cuda.Stream | None = _new_stream(device)
        self.config = graph_config(
            self.buckets,
            self.token_rows,
            {role: net.config.as_dict() for role, net in self._networks.items()},
            temperature_ppm,
        )
        self.config_hash = graph_config_hash(self.config)
        self._slots: dict[tuple[str, int], _Slot] = {}
        self._lanes: dict[tuple[str, int], list[_Lane]] = {}  # the lanes no call holds
        self.replays = 0
        pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        for role, index in capture_order(self._networks, self.buckets, largest_first):
            self._slots[(role, index)] = self._build(role, index, pool)

    # -- building --------------------------------------------------------------------------

    def _host_batch(self, role: str, index: int, queries: Sequence[EncodedQuery]) -> Batch:
        """``queries`` padded with the role's filler to the bucket's fixed shape, on the CPU."""
        bucket = self._checked(role, index, queries)
        padded = [*queries, *([self._fillers[role]] * (bucket.rows - len(queries)))]
        return collate(padded, self.token_rows, bucket.max_candidates)

    def _checked(self, role: str, index: int, queries: Sequence[EncodedQuery]) -> Bucket:
        """The bucket, once ``queries`` are known to fit its fixed shape and the role's network."""
        bucket = self.buckets[index]
        if len(queries) > bucket.rows:
            raise InferenceError(f"{len(queries)} queries for a bucket of {bucket.rows} rows")
        for query in queries:
            _check_layout(query)
            if query.kind != role:
                raise InferenceError(f"a {query.kind} query for the {role} network")
            if query.pending.shape[0] > bucket.max_candidates:
                raise InferenceError("a query has more candidates than its bucket holds")
            if query.mon_cat.shape[0] > self.token_rows:
                raise InferenceError("a query has more Pokémon rows than the fixed shape")
        return bucket

    def _forward(self, role: str, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            output = self._networks[role](batch)
            probabilities = tempered_masked_softmax(
                output.logits, batch.cand_mask, self.temperature_ppm
            )
        return output.logits, output.value, probabilities

    def _build(self, role: str, index: int, pool: Any) -> _Slot:
        host = self._host_batch(role, index, [])
        static = dataclasses.replace(
            host, **{name: getattr(host, name).to(self.device) for name in _fields(host)}
        )
        # every static row is filler now: row 0 is the template a stale row is reset to
        filler_row = {name: getattr(static, name)[:1].clone() for name in _fields(static)}
        if not self.use_graphs:  # the CPU twin: the same forward, eagerly, on the same buffers
            logits, value, probabilities = self._forward(role, static)
            return _Slot(
                static=static,
                logits=logits,
                value=value,
                probabilities=probabilities,
                filler_row=filler_row,
            )
        return self._capture(role, static, filler_row, pool)  # pragma: no cover (needs CUDA)

    def _capture(  # pragma: no cover
        self, role: str, static: Batch, filler_row: dict[str, torch.Tensor], pool: Any
    ) -> _Slot:
        stream = self.stream
        assert stream is not None
        with torch.cuda.stream(stream):
            for _ in range(3):  # warm-up: cuBLAS handle, workspace and kernel selection
                self._forward(role, static)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            logits, value, probabilities = self._forward(role, static)
        stream.synchronize()
        return _Slot(
            static=static,
            logits=logits,
            value=value,
            probabilities=probabilities,
            graph=graph,
            filler_row=filler_row,
        )

    def filler(self, role: str) -> EncodedQuery:
        """The query that pads the unused rows of ``role``'s replays."""
        return self._fillers[role]

    # -- running ---------------------------------------------------------------------------

    def prepare(
        self, role: str, index: int, queries: Sequence[EncodedQuery], pin: bool = False
    ) -> Batch:
        """``queries`` padded to the bucket's fixed shape; ``pin`` puts the fields in pinned memory
        (CUDA only: what the native host hands over ready-made, so its cost is not the GPU's)."""
        host = self._host_batch(role, index, queries)
        if not pin or self.stream is None:
            return host
        names = _fields(host)  # pragma: no cover (needs a CUDA device)
        return dataclasses.replace(  # pragma: no cover
            host, **{name: getattr(host, name).pin_memory() for name in names}
        )

    def forward_rows(
        self, role: str, index: int, queries: Sequence[EncodedQuery]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One replay: the logits [n, N], values [n] and probabilities [n, N] (CPU copies).

        Row ``i`` holds ``queries[i]``, ``n = len(queries)``. The rows past ``n`` of the bucket's
        fixed shape are filler padding, exactly as in ``prepare`` and ``replay`` of the whole
        padded batch, whose first ``n`` rows these are bit for bit; only the queries' own rows are
        collated, copied in and read back. The static rows an earlier, longer forward left are
        reset to the filler first.
        """
        slot, host = self._collated(role, index, queries)
        stale, count = slot.live, len(queries)
        slot.live = max(stale, count)  # a failure below leaves the stale rows to reset next time
        stream = self.stream
        if stream is None:
            self._load(slot, host, count, stale)
            logits, value, probabilities = self._forward(role, slot.static)
            slot.live = count
            self.replays += 1
            return logits[:count].clone(), value[:count].clone(), probabilities[:count].clone()
        return self._forward_cuda(slot, host, count, stale, stream)  # pragma: no cover

    def _collated(
        self, role: str, index: int, queries: Sequence[EncodedQuery]
    ) -> tuple[_Slot, Batch]:
        """The bucket's slot and the queries' own rows in its fixed shape, on the host."""
        if not queries:
            raise InferenceError("a forward needs at least one query")
        bucket = self._checked(role, index, queries)
        host = collate(list(queries), self.token_rows, bucket.max_candidates)
        slot = self._slots[(role, index)]
        if set(_fields(host)) != set(_fields(slot.static)):
            raise InferenceError("the queries' tensor layout is not the static buffers' layout")
        return slot, host

    def issue_rows(self, role: str, index: int, queries: Sequence[EncodedQuery]) -> Issued:
        """``forward_rows`` without the wait: the same rows through the same static buffers and the
        same graph, on the same stream, so a later call starts on the device after this one and
        reads nothing of it. The queries' memory is no longer read once this returns.
        """
        slot, host = self._collated(role, index, queries)
        spare = self._lanes.setdefault((role, index), [])
        lane = spare.pop() if spare else self._new_lane(slot)
        stale, count = slot.live, len(queries)
        for name, buffer in lane.fields.items():
            buffer[:count].copy_(getattr(host, name))
        rows: dict[str, Any] = {name: b[:count] for name, b in lane.fields.items()}
        staged = dataclasses.replace(host, **rows)
        issued = Issued(role, index, count, lane)
        slot.live = max(stale, count)  # as in ``forward_rows``
        if self.stream is None:
            self._load(slot, staged, count, stale)
            lane.probabilities[:count].copy_(self._forward(role, slot.static)[2][:count])
        else:  # pragma: no cover (needs a CUDA device)
            with torch.cuda.stream(self.stream):
                self._load(slot, staged, count, stale)
                slot.graph.replay()
                lane.probabilities[:count].copy_(slot.probabilities[:count], non_blocking=True)
                issued.done = torch.cuda.Event(blocking=True)  # type: ignore[no-untyped-call]
                issued.done.record(self.stream)
        slot.live = count
        return issued

    def _new_lane(self, slot: _Slot) -> _Lane:
        pin = self.stream is not None

        def like(tensor: torch.Tensor) -> torch.Tensor:
            return torch.zeros(tensor.shape, dtype=tensor.dtype, pin_memory=pin)

        return _Lane(
            {name: like(getattr(slot.static, name)) for name in _fields(slot.static)},
            like(slot.probabilities),
        )

    @staticmethod
    def finished(issued: Issued) -> bool:
        """Whether the answers of a call are there, so that ``finish_rows`` does not wait."""
        return issued.done is None or bool(issued.done.query())

    def finish_rows(self, issued: Issued) -> torch.Tensor:
        """Wait for a call; its probabilities [n, N], as ``forward_rows`` gives them. A call that is
        never finished keeps its lane: no later call writes where the device may still read."""
        if issued.done is not None:  # pragma: no cover (needs a CUDA device)
            _wait(issued.done)
        probabilities = issued.lane.probabilities[: issued.count].clone()
        self._lanes[(issued.role, issued.index)].append(issued.lane)
        self.replays += 1
        return probabilities

    @staticmethod
    def _load(slot: _Slot, host: Batch, count: int, stale: int) -> None:
        """Copy ``host``'s ``count`` rows in; reset the rows ``count`` to ``stale`` to filler."""
        for name in _fields(host):
            target = getattr(slot.static, name)
            target[:count].copy_(getattr(host, name), non_blocking=True)
            if stale > count:
                target[count:stale].copy_(slot.filler_row[name].expand_as(target[count:stale]))

    def replay(
        self, role: str, index: int, host: Batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Copy a prepared batch into the static buffers and run the bucket's forward."""
        slot = self._slots[(role, index)]
        stream = self.stream
        slot.live = self.buckets[index].rows  # every row is the batch's now
        if stream is None:
            for name in _fields(host):
                getattr(slot.static, name).copy_(getattr(host, name))
            logits, value, probabilities = self._forward(role, slot.static)
            self.replays += 1
            return logits.clone(), value.clone(), probabilities.clone()
        return self._replay_cuda(slot, host, stream)  # pragma: no cover

    def graph_milliseconds(self, role: str, index: int, repeats: int) -> float:  # pragma: no cover
        """Mean GPU time of one replay of the bucket's graph, inputs resident (CUDA events)."""
        slot = self._slots[(role, index)]
        stream = self.stream
        assert stream is not None
        start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        with torch.cuda.stream(stream):
            slot.graph.replay()
            start.record(stream)
            for _ in range(repeats):
                slot.graph.replay()
            end.record(stream)
        end.synchronize()
        return float(start.elapsed_time(end)) / repeats

    def _replay_cuda(  # pragma: no cover (needs a CUDA device)
        self, slot: _Slot, host: Batch, stream: torch.cuda.Stream
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.cuda.stream(stream):
            for name in _fields(host):
                getattr(slot.static, name).copy_(getattr(host, name), non_blocking=True)
            slot.graph.replay()
            out = tuple(
                t.to("cpu", non_blocking=True)
                for t in (slot.logits, slot.value, slot.probabilities)
            )
            done = torch.cuda.Event(blocking=True)  # type: ignore[no-untyped-call]
            done.record(stream)
        _wait(done)
        self.replays += 1
        return out  # type: ignore[return-value]

    def _forward_cuda(  # pragma: no cover (needs a CUDA device)
        self, slot: _Slot, host: Batch, count: int, stale: int, stream: torch.cuda.Stream
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.cuda.stream(stream):
            self._load(slot, host, count, stale)
            slot.graph.replay()
            out = tuple(
                t[:count].to("cpu", non_blocking=True)
                for t in (slot.logits, slot.value, slot.probabilities)
            )
            done = torch.cuda.Event(blocking=True)  # type: ignore[no-untyped-call]
            done.record(stream)
        _wait(done)
        slot.live = count
        self.replays += 1
        return out  # type: ignore[return-value]

    def score(self, items: Sequence[tuple[str, EncodedQuery]]) -> list[Scored]:
        """Score queries in replays of their buckets; the answers come back in the items' order."""
        plan: list[Replay] = plan_replays(
            [(role, query.pending.shape[0]) for role, query in items], self.buckets
        )
        answers: list[Scored | None] = [None] * len(items)
        for replay in plan:
            members = [items[i][1] for i in replay.members]
            _, value, probabilities = self.forward_rows(replay.role, replay.bucket, members)
            for row, position in enumerate(replay.members):
                n = items[position][1].pending.shape[0]
                answers[position] = Scored(probabilities[row, :n].clone(), float(value[row].item()))
        return [a for a in answers if a is not None]
