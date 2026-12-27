"""R-inv: the row-invariance check of the bucketed forward (ADR-032 §4). Measured, never proved.

A query's logits (all candidate columns, padding included) and value must be bit-identical in
any row of its bucket, beside any neighbours, beside padding rows, in partly filled replays and
across two process runs. ``run_rinv`` places each checked query in a reference replay (alone in
row 0 of its bucket, every other row filler padding) and again in replays of four kinds:

* ``full``    every row holds a (seeded, random) real query, the checked ones at random rows;
* ``alone``   one checked query at a random row, every other row padding;
* ``partial`` a random number of real rows, the rest padding;
* ``rows``    the same query repeated in every row.

``report_digest`` makes the result comparable across processes: the report holds one SHA-256
per distinct query (of its reference logits and value) and ``compare_reports`` requires two
runs' digests to be equal.
"""

from __future__ import annotations

import ctypes
import hashlib
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.native_play.buckets import bucket_index
from areneon_ml.native_play.inference import BucketedInference

MODES = ("full", "alone", "partial", "rows")
MAX_MISMATCHES_KEPT = 20
GRAPH_CHECKS = 225  # checks of each graph the pool does not reach, about what a pool graph gets
MIN_MIXED_ROWS = 2  # a graph of one row has nothing to mix


@dataclass
class RinvReport:
    queries: int = 0  # checks: one per (query, placement)
    distinct: int = 0
    replays: int = 0
    modes: dict[str, int] = field(default_factory=dict)
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    mismatch_count: int = 0
    digests: dict[str, str] = field(default_factory=dict)
    graphs: dict[str, dict[str, int]] = field(default_factory=dict)
    """Per graph (``role:candidates``): its checks and how many of them differed."""
    seed: int = 0

    def count(self, graph: str, mode: str) -> None:
        self.queries += 1
        self.modes[mode] = self.modes.get(mode, 0) + 1
        self.graphs.setdefault(graph, {"checks": 0, "mismatches": 0})["checks"] += 1

    def differ(self, graph: str, mismatch: dict[str, Any]) -> None:
        self.mismatch_count += 1
        self.graphs[graph]["mismatches"] += 1
        if len(self.mismatches) < MAX_MISMATCHES_KEPT:
            self.mismatches.append({"graph": graph, **mismatch})

    @property
    def passed(self) -> bool:
        return self.mismatch_count == 0 and self.queries > 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "queries": self.queries,
            "distinct_queries": self.distinct,
            "replays": self.replays,
            "modes": dict(sorted(self.modes.items())),
            "mismatch_count": self.mismatch_count,
            "mismatches": self.mismatches,
            "graphs": dict(sorted(self.graphs.items())),
            "seed": self.seed,
            "digests": dict(sorted(self.digests.items())),
        }

    def sha256(self) -> str:
        return sha256_hex(jcs(self.as_dict()))


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    """The raw bytes of a CPU tensor (numpy is not in the shipped closure)."""
    flat = tensor.detach().cpu().contiguous()
    return ctypes.string_at(flat.data_ptr(), flat.numel() * flat.element_size())


def query_key(query: EncodedQuery) -> str:
    """A content hash of an encoded query: its identity across processes."""
    digest = hashlib.sha256(query.kind.encode())
    for name, tensor in sorted(query.tensors().items()):
        digest.update(name.encode())
        digest.update(repr(tuple(tensor.shape)).encode())
        digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def _row_answer(
    logits: torch.Tensor, value: torch.Tensor, row: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return logits[row], value[row]


def _digest(logits: torch.Tensor, value: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(tensor_bytes(logits))
    h.update(tensor_bytes(value))
    return h.hexdigest()


def graph_name(inference: BucketedInference, role: str, index: int) -> str:
    return f"{role}:{inference.buckets[index].max_candidates}"


def graph_names(inference: BucketedInference, roles: Iterable[str]) -> list[str]:
    """Every graph the inference has for ``roles``."""
    return [
        graph_name(inference, role, index)
        for role in sorted(roles)
        for index in range(len(inference.buckets))
    ]


def by_graph(
    inference: BucketedInference, queries: Sequence[EncodedQuery]
) -> dict[tuple[str, int], list[EncodedQuery]]:
    """The queries by the (role, bucket) graph that serves them."""
    found: dict[tuple[str, int], list[EncodedQuery]] = {}
    for query in queries:
        found.setdefault(_graph_of(inference, query), []).append(query)
    return found


def mixed_placement(
    inference: BucketedInference,
    role: str,
    index: int,
    pool: Sequence[EncodedQuery],
    rng: random.Random,
) -> bool:
    """One placement of the check across workers (ADR-034 §3): the sections of two simulated
    workers, drawn from ``pool``, share a replay in either order, and every row's logits and value
    must equal the bits its section gets when it is served alone."""
    rows = inference.buckets[index].rows
    n1 = rng.randrange(1, rows)
    n2 = rng.randrange(1, rows - n1 + 1)
    a = [pool[rng.randrange(len(pool))] for _ in range(n1)]
    b = [pool[rng.randrange(len(pool))] for _ in range(n2)]
    alone = [inference.forward_rows(role, index, part) for part in (a, b)]
    for first, second, order in ((a, b, (0, 1)), (b, a, (1, 0))):
        together = inference.forward_rows(role, index, first + second)
        at = 0
        for which in order:
            n = len(alone[which][0])
            for k in (0, 1):  # logits and value
                if not torch.equal(together[k][at : at + n], alone[which][k]):
                    return False
            at += n
    return True


def _graph_of(inference: BucketedInference, query: EncodedQuery) -> tuple[str, int]:
    return query.kind, bucket_index(int(query.pending.shape[0]), inference.buckets)


def _positions(
    inference: BucketedInference, queries: Sequence[EncodedQuery]
) -> dict[tuple[str, int], list[int]]:
    """The positions of the queries by the graph that serves them."""
    found: dict[tuple[str, int], list[int]] = {}
    for position, query in enumerate(queries):
        found.setdefault(_graph_of(inference, query), []).append(position)
    return found


def run_rinv(
    inference: BucketedInference,
    pool: Sequence[EncodedQuery],
    checks: int,
    seed: int,
    graph_queries: Sequence[EncodedQuery] = (),
) -> RinvReport:
    """Check ``checks`` (query, placement) pairs drawn from ``pool`` with a seeded generator, then
    ``GRAPH_CHECKS`` (at most ``checks``) in each graph that only ``graph_queries`` reach. What is
    drawn from the pool does not depend on ``graph_queries``."""
    if not pool:
        raise ValueError("R-inv needs queries")
    rng = random.Random(seed)
    start = inference.replays
    report = RinvReport(seed=seed)
    keys = sorted(_positions(inference, pool))
    pool = [*pool, *(q for q in graph_queries if _graph_of(inference, q) not in keys)]
    by_bucket = _positions(inference, pool)
    reference: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def reference_of(position: int) -> tuple[torch.Tensor, torch.Tensor]:
        if position not in reference:
            query = pool[position]
            logits, value, _ = inference.forward_rows(*_graph_of(inference, query), [query])
            reference[position] = (logits[0].clone(), value[0].clone())
            report.digests[query_key(query)] = _digest(*reference[position])
        return reference[position]

    def compare(
        position: int, row: int, logits: torch.Tensor, value: torch.Tensor, mode: str
    ) -> None:
        query = pool[position]
        graph = graph_name(inference, *_graph_of(inference, query))
        want_logits, want_value = reference_of(position)
        report.count(graph, mode)
        got_logits, got_value = _row_answer(logits, value, row)
        if not (torch.equal(got_logits, want_logits) and torch.equal(got_value, want_value)):
            report.differ(graph, {"query": query_key(query), "row": row, "mode": mode})

    def check(role: str, index: int) -> None:
        members = by_bucket[(role, index)]
        rows = inference.buckets[index].rows
        mode = MODES[rng.randrange(len(MODES))]
        if mode == "alone":
            position = members[rng.randrange(len(members))]
            row = rng.randrange(rows)
            logits, value, _ = _replay_at(inference, role, index, pool[position], row)
            compare(position, row, logits, value, mode)
            return
        if mode == "rows":
            position = members[rng.randrange(len(members))]
            logits, value, _ = inference.forward_rows(role, index, [pool[position]] * rows)
            for row in rng.sample(range(rows), min(rows, 4)):
                compare(position, row, logits, value, mode)
            return
        count = rows if mode == "full" else rng.randint(1, rows)
        chosen = [members[rng.randrange(len(members))] for _ in range(count)]
        logits, value, _ = inference.forward_rows(role, index, [pool[p] for p in chosen])
        for row in rng.sample(range(count), min(count, 8)):
            compare(chosen[row], row, logits, value, mode)

    while report.queries < checks:
        check(*keys[rng.randrange(len(keys))])
    for graph in sorted(by_bucket.keys() - set(keys)):
        enough = report.queries + min(GRAPH_CHECKS, checks)
        while report.queries < enough:
            check(*graph)
    report.distinct = len(reference)
    report.replays = inference.replays - start
    return report


def _replay_at(
    inference: BucketedInference, role: str, index: int, query: EncodedQuery, row: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``query`` at ``row`` of its bucket with every other row filler padding."""
    filler = inference.filler(role)
    queries = [filler] * row + [query]
    return inference.forward_rows(role, index, queries)


def compare_reports(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Differences between two runs' reports that must be none for 'across two process runs'."""
    problems = []
    for name in (a, b):
        if not name.get("passed"):
            problems.append("a run did not pass")
    left, right = a.get("digests", {}), b.get("digests", {})
    for key in sorted(set(left) & set(right)):
        if left[key] != right[key]:
            problems.append(f"query {key[:12]} differs across the two runs")
    if not set(left) & set(right):
        problems.append("the two runs share no query")
    return problems
