"""The R-inv result cache of the wave host (ADR-032 section 4; K1 round 2, #1539).

A wave host process runs R-inv (about 46 s of host CPU) before it plays, and a generation starts
many host processes on one machine with one pair of networks. R-inv is a measurement of this
machine's inference (device, drivers, torch), these weights, these bucket shapes and this pool of
queries: when every one of those is the same, so is the result it would write into
``inference-env.json``. The cache stores a *passed* result under a key over every input the
result depends on, and a process that finds its exact key adopts the entry instead of measuring
again. It never skips the check for an input it has not seen: any change of an input is another
key, and a missing, unreadable, malformed or failed entry is a miss (R-inv then runs).

What the key covers: the cache format and the source and data files of the whole ``areneon_ml`` and
``areneon_contracts`` package trees (``code_digest``: a change anywhere is another key, no hand-
kept list to go stale); the engine data's hash and attribute digest; the environment fingerprint
without its R-inv entry (GPU, drivers, processor, torch, TF32 and workspace settings, and the graph
configuration hash: buckets, row counts, token rows, model configs, temperature); the fillers;
the pool's identity (the views, the seed and each role's encoder version); the number of checks
and the seed; and the runtime (``runtime_inputs``): the device actually used with its index and
GPU identity, the determinism and cuDNN flags, the thread counts and CUDA_VISIBLE_DEVICES, the
Python, numpy and torch builds.

The weights are not part of the key: row invariance does not depend on their values, and a
weight reload leaves the fingerprint as it was (the service checks each reload with its reload
gate instead).

A hit is never taken on the key alone. Every process that finds its key runs the self-referential
probe on its own device (``gate_probe`` on the probe queries: each query's answer alone in row 0
equals its answer at random rows in the four modes of R-inv and in every row of its ``rows``
replay, and is finite) and adopts the entry only when it passes, whatever weights it serves; a
failing probe is a miss and the full R-inv runs, so a nondeterministic or faulty device is caught
in every process. The entry stores the whole R-inv
report, whose hash must equal the ``report_sha256`` it carries (the stored probe digests come
from the very process that measured that passing R-inv, after it), and the cache directory must be
owned by the current user and writable by nobody else, or it is not used.
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import os
import random
import re
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from areneon_contracts.contracts import jcs, sha256_hex
from safetensors import deserialize

from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv
from areneon_ml.native_play.buckets import Bucket, bucket_index

CACHE_FORMAT = "rinv-cache/3"
CROSS_FORMAT = "cross-cache/3"
CACHE_ENV = "ARENEON_RINV_CACHE"
KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
#: Probe queries per role on a hit: four, at even steps of the candidate counts, so the probe
#: reaches narrow to wide buckets. Each costs a reference forward and four replays (``rows``,
#: ``alone``, ``partial``, ``full``), about forty replays for both roles against the several
#: hundred the full check makes: a fraction of its 46 s, while every mode of R-inv and every row
#: of the ``rows`` replay is checked on this process's own device.
PROBE_PER_ROLE = 4
MIN_PARTIAL = 2  # a partial replay has at least two rows (when the bucket has more than two)
PROBE_MODES = ("rows", "alone", "partial", "full")
#: Placements of the cross-worker check a hit re-runs on its own device: the first of the seeded
#: sequence the full check makes, so a hit is held to the same bits as the check it skips.
CROSS_PROBE_CHECKS = 12
EVIDENCE_FILE = "rinv-cache-events.jsonl"
CROSS_PREFIX = "cross-"
POOL_FORMAT = "rinv-pool/2"
POOL_PREFIX = "pool-"
POOL_SUFFIX = ".safetensors"
POOL_METADATA = "pool"
POOL_TENSOR = re.compile(r"q(?P<index>[0-9]{6})\.(?P<field>[a-z_]+)")
POOL_REQUIRED = frozenset(
    ("mon_cat", "mon_num", "field_cat", "field_num", "cand_cat", "cand_tok", "team_tok", "pending")
)
POOL_OPTIONAL = frozenset(
    ("cand_num", "thr_idx", "thr_cat", "thr_num", "foe_idx", "foe_cat", "foe_num")
)

PACKAGE_ROOTS = (
    Path(__file__).resolve().parents[1],  # areneon_ml
    Path(inspect.getfile(jcs)).resolve().parent,  # areneon_contracts (the report's hash)
)


def tree_digest(roots: Sequence[Path]) -> str:
    """One hash over every regular file under ``roots`` (``__pycache__`` and ``*.pyc`` aside):
    path relative to its root, then content, in sorted path order, so any added, removed, renamed
    or edited file changes it. Data files count: the reducer's JSON tables feed the encoder."""
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if "__pycache__" in relative.parts or path.suffix == ".pyc" or not path.is_file():
                continue
            digest.update(relative.as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        digest.update(b"|")
    return digest.hexdigest()


def code_digest() -> str:
    """The source of the ``areneon_ml`` and ``areneon_contracts`` packages, hashed."""
    return tree_digest(PACKAGE_ROOTS)


def pool_key(pool_identity: str) -> str:
    """The key of an encoded R-inv pool: its identity (the views, seed and encoders), the code
    that encodes it and the torch that stores it. Equal keys mean equal pools, tensor for tensor."""
    return sha256_hex(
        jcs(
            {
                "format": POOL_FORMAT,
                "pool_identity": pool_identity,
                "code": code_digest(),
                "torch": torch.__version__,
            }
        )
    )


_POOL_DTYPES = {torch.int64: "I64", torch.float32: "F32"}
_POOL_DTYPE_OF = {name: dtype for dtype, name in _POOL_DTYPES.items()}


def _pack_tensors(tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, str]) -> bytes:
    """A safetensors file of int64 and float32 host tensors, in the documented layout: the
    8-byte little-endian header length, the JSON header (padded to 8), the bytes in name order."""
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    chunks = []
    offset = 0
    for name, tensor in sorted(tensors.items()):
        size = tensor.numel() * tensor.element_size()
        header[name] = {
            "dtype": _POOL_DTYPES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + size],
        }
        chunks.append(ctypes.string_at(tensor.data_ptr(), size) if size else b"")
        offset += size
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + b"".join(chunks)


def _unpack_tensors(data: bytes) -> dict[str, torch.Tensor] | None:
    """The tensors of a safetensors file (the library's bounds-checked reader), or None when one
    is not int64 or float32."""
    out: dict[str, torch.Tensor] = {}
    for name, view in deserialize(data):  # type: ignore[no-untyped-call]
        dtype = _POOL_DTYPE_OF.get(view["dtype"])
        if dtype is None:
            return None
        shape = list(view["shape"])
        raw = bytearray(view["data"])
        out[name] = (
            torch.frombuffer(raw, dtype=dtype).reshape(shape).clone()
            if raw
            else torch.empty(shape, dtype=dtype)
        )
    return out


def _safetensors_metadata(data: bytes) -> dict[str, Any]:
    """The ``__metadata__`` of a safetensors file's JSON header (empty when it has none)."""
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + size])
    meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
    return meta if isinstance(meta, dict) else {}


def _pool_of(
    document: Any, tensors: Mapping[str, torch.Tensor], key: str
) -> list[EncodedQuery] | None:
    """The queries of a stored pool, or None unless the file is exactly one stored under ``key``:
    the format and key, each query a kind and an own count, its tensors indexed 0..n-1 with no
    gap, every required field and no field outside the allowed ones."""
    if (
        not isinstance(document, dict)
        or set(document) != {"format", "key", "queries"}
        or document["format"] != POOL_FORMAT
        or document["key"] != key
        or not isinstance(document["queries"], list)
    ):
        return None
    entries = document["queries"]
    fields: list[dict[str, torch.Tensor]] = [{} for _ in entries]
    for name, tensor in tensors.items():
        match = POOL_TENSOR.fullmatch(name)
        if match is None or int(match["index"]) >= len(entries):
            return None
        fields[int(match["index"])][match["field"]] = tensor
    found: list[EncodedQuery] = []
    for entry, own in zip(entries, fields, strict=True):
        if not isinstance(entry, dict) or set(entry) != {"kind", "n_own"}:
            return None
        kind, n_own = entry["kind"], entry["n_own"]
        if not isinstance(kind, str) or not isinstance(n_own, int) or isinstance(n_own, bool):
            return None
        names = set(own)
        if not names >= POOL_REQUIRED or not names <= POOL_REQUIRED | POOL_OPTIONAL:
            return None
        found.append(EncodedQuery(kind=kind, n_own=n_own, **own))
    return found


def weights_digest(network: PolicyNetwork) -> str:
    """A hash of a network's parameters and buffers: names, dtypes, shapes and bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        digest.update(name.encode())
        digest.update(repr((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(rinv.tensor_bytes(tensor))
    return digest.hexdigest()


def _gpu_identity(device: torch.device) -> dict[str, Any] | None:  # pragma: no cover (CUDA)
    """The physical GPU behind a CUDA device: its UUID and PCI bus (None on the CPU twin)."""
    if device.type != "cuda":
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return {
        "index": index,
        "uuid": str(getattr(props, "uuid", None)),
        "pci_bus_id": getattr(props, "pci_bus_id", None),
        "pci_device_id": getattr(props, "pci_device_id", None),
        "pci_domain_id": getattr(props, "pci_domain_id", None),
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime_inputs(
    device: torch.device, environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The process settings an R-inv result depends on besides the fingerprint.

    The device actually used (type and index) and, on CUDA, the GPU's UUID and PCI bus; the
    determinism flags; the thread counts and the variables that fix them or the visible devices;
    the Python, numpy and torch builds (torch's CUDA, git version and build configuration).
    """
    env = os.environ if environ is None else environ
    return {
        "device": {"type": device.type, "index": device.index},
        "gpu": _gpu_identity(device),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "env": {
            name: env.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")
        },
        "python": sys.version,
        "numpy": _package_version("numpy"),
        "torch": {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "git_version": torch.version.git_version,
            "config": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        },
    }


def _key_document(  # noqa: PLR0913
    *,
    base: Mapping[str, Any],
    runtime: Mapping[str, Any],
    game: GameData,
    fillers: Mapping[str, EncodedQuery],
    pool_identity: str,
    checks: int,
    seed: int,
) -> dict[str, Any]:
    environment = {k: v for k, v in base.items() if k != "r_inv"}
    return {
        "format": CACHE_FORMAT,
        "code": code_digest(),
        "environment": environment,
        "runtime": dict(runtime),
        "game": {
            "engine_data_hash": game.engine_data_hash,
            "attribute_digest": game.attribute_digest,
        },
        "fillers": {role: rinv.query_key(fillers[role]) for role in sorted(fillers)},
        "pool": pool_identity,
        "checks": checks,
        "seed": seed,
    }


def rinv_key(  # noqa: PLR0913
    *,
    base: Mapping[str, Any],
    runtime: Mapping[str, Any],
    game: GameData,
    fillers: Mapping[str, EncodedQuery],
    pool_identity: str,
    checks: int,
    seed: int,
) -> str:
    """The key of an R-inv result: every input it depends on, hashed together.

    ``base`` is the environment fingerprint with a placeholder R-inv entry (its other fields are
    the key's environment part); ``runtime`` is ``runtime_inputs``. The weights are not an input:
    row invariance belongs to the device, drivers, shapes
    and kernel configuration, so a new checkpoint is the same key.
    """
    return sha256_hex(
        jcs(
            _key_document(
                base=base,
                runtime=runtime,
                game=game,
                fillers=fillers,
                pool_identity=pool_identity,
                checks=checks,
                seed=seed,
            )
        )
    )


def cross_key(  # noqa: PLR0913
    *,
    base: Mapping[str, Any],
    runtime: Mapping[str, Any],
    game: GameData,
    fillers: Mapping[str, EncodedQuery],
    pool_identity: str,
    buckets: Sequence[Bucket],
    checks: int,
    graph_checks: Mapping[str, int],
    seed: int,
) -> str:
    """The key of a cross-worker check result.

    The check replays seeded placements of queries drawn from the pool's probe through the
    service's own graphs, so it depends on what an R-inv result does (code, environment, runtime,
    engine data, fillers, pool identity, seed) plus the bucket shapes it places rows in
    and the numbers of placements. It runs no worker, so a worker binary or a ring layout is not
    an input, and neither are the weights. The key never
    equals an R-inv key: the format and the kind differ.
    """
    document = _key_document(
        base=base,
        runtime=runtime,
        game=game,
        fillers=fillers,
        pool_identity=pool_identity,
        checks=checks,
        seed=seed,
    )
    document["format"] = CROSS_FORMAT
    document["kind"] = "cross-worker"
    document["graph_checks"] = dict(graph_checks)
    document["buckets"] = [[b.max_candidates, b.rows] for b in buckets]
    return sha256_hex(jcs(document))


class RowForward(Protocol):
    """What the probe needs of the inference: its buckets, the filler and ``forward_rows``."""

    @property
    def buckets(self) -> Sequence[Bucket]: ...

    def filler(self, role: str) -> EncodedQuery: ...

    def forward_rows(
        self, role: str, index: int, queries: Sequence[EncodedQuery]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def _placements(
    inference: RowForward,
    query: EncodedQuery,
    neighbours: Sequence[EncodedQuery],
    rows: int,
    rng: random.Random,
) -> list[tuple[list[EncodedQuery], list[int]]]:
    """The replays of one probe query: ``(queries, rows to check)`` per mode of ``PROBE_MODES``."""
    role = query.kind
    filler = inference.filler(role)
    later = rng.randrange(1, rows) if rows > 1 else 0
    low = MIN_PARTIAL if rows > MIN_PARTIAL else 1
    partial = rng.randint(low, max(low, rows - 1))
    spot = rng.randrange(partial)
    inside = [rng.choice(neighbours) for _ in range(partial)]
    inside[spot] = query
    full = [rng.choice(neighbours) for _ in range(rows)]
    place = rng.randrange(rows)
    full[place] = query
    return [
        ([query] * rows, list(range(rows))),  # rows: every row of the replay
        ([*([filler] * later), query], [later]),  # alone: filler padding, a random row
        (inside, [spot]),  # partial: random neighbours, a random count
        (full, [place]),  # full: every row real, random neighbours
    ]


def probe_answer(  # noqa: PLR0913, PLR0917
    inference: RowForward,
    role: str,
    index: int,
    query: EncodedQuery,
    neighbours: Sequence[EncodedQuery],
    rng: random.Random,
) -> str | None:
    """The core of the probe, for one query in bucket ``index`` of ``role``: its answer alone in
    row 0 (the reference) must be finite and equal, bit for bit, to its answer in the four modes
    of R-inv at rows drawn from ``rng`` and in every row of the replay that repeats it. Returns
    the reference's digest, or None when an answer is not finite or any placement differs."""
    bucket = inference.buckets[index]
    logits, value, _ = inference.forward_rows(role, index, [query])
    want = (logits[0].clone(), value[0].clone())
    if not (bool(torch.isfinite(want[0]).all()) and bool(torch.isfinite(want[1]).all())):
        return None
    for batch, checked in _placements(inference, query, neighbours, bucket.rows, rng):
        got_logits, got_value, _ = inference.forward_rows(role, index, batch)
        if not all(
            torch.equal(got_logits[row], want[0]) and torch.equal(got_value[row], want[1])
            for row in checked
        ):
            return None
    return rinv._digest(*want)


def probe_digests(
    inference: RowForward, queries: Sequence[EncodedQuery], seed: int = 0
) -> dict[str, str] | None:
    """The probe: each query's digest alone in row 0 of its bucket (its reference), held to the
    same answer in the four modes of R-inv at rows drawn from a PRNG seeded with ``seed``, and in
    every row of the replay that repeats it. None when any answer differs from the reference or
    is not finite: the device is not row-invariant now."""
    rng = random.Random(seed)
    found: dict[str, str] = {}
    for query in queries:
        role = query.kind
        index = bucket_index(query.pending.shape[0], inference.buckets)
        bucket = inference.buckets[index]
        neighbours = [
            q for q in queries if q.kind == role and q.pending.shape[0] <= bucket.max_candidates
        ]
        digest = probe_answer(inference, role, index, query, neighbours, rng)
        if digest is None:
            return None
        found[rinv.query_key(query)] = digest
    return found


#: Rows a reservoir keeps per (role, bucket): the rows served in a generation that the next
#: reload gate may use as queries.
RESERVOIR_ROWS = 8
#: Queries the reload gate probes in each (role, bucket) graph (the filler is always one more).
GATE_PER_BUCKET = 2
#: Queries per role the reload gate probes at least, across candidate counts.
GATE_MIN_PER_ROLE = 4


def cheap_rank(query: EncodedQuery, seed: int = 0) -> int:
    """A row's cheap rank: one seeded hash over the bytes of its Pokémon table (``mon_cat``,
    read in place when it is contiguous on the CPU), so the rows a reservoir keeps depend on what
    was served and never on the order it arrived in, at a fraction of ``rinv.query_key``. Rows
    that tie are ordered by ``row_rank``'s content hash."""
    tensor = query.mon_cat
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        tensor = tensor.detach().cpu().contiguous()
    size = tensor.numel() * tensor.element_size()
    buffer = (ctypes.c_char * size).from_address(tensor.data_ptr())
    key = (seed & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "big")
    return int.from_bytes(hashlib.blake2b(buffer, digest_size=16, key=key).digest(), "big")


def row_rank(query: EncodedQuery, seed: int = 0) -> tuple[int, str]:
    """The full ranking of a row: its cheap rank, ties broken by its content hash."""
    return cheap_rank(query, seed), rinv.query_key(query)


def _owned(query: EncodedQuery) -> EncodedQuery:
    """A copy that owns its data: a served row may be a view of a ring section's memory, which
    the next half-wave overwrites."""
    changes: dict[str, Any] = {
        f.name: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
        for f in dataclasses.fields(query)
        if (value := getattr(query, f.name)) is not None
    }
    return dataclasses.replace(query, **changes)


class Reservoir:
    """The ``size`` rows of smallest ``row_rank`` among the distinct rows offered so far.

    A bounded sample of what was served that is the same for any arrival order of the same rows
    (the k smallest of a fixed ranking), and holds one copy of a repeated row. A row whose cheap
    rank is above the largest one kept (once full) is dropped after that hash alone: only a row
    that may enter is keyed in full and copied.
    """

    def __init__(self, size: int = RESERVOIR_ROWS, seed: int = 0) -> None:
        if size < 1:
            raise ValueError("a reservoir keeps at least one row")
        self.size = size
        self.seed = seed
        self._kept: dict[str, tuple[tuple[int, str], EncodedQuery]] = {}
        self._threshold: int | None = None  # the largest cheap rank kept, once full

    def offer(self, query: EncodedQuery) -> None:
        rank = cheap_rank(query, self.seed)
        if self._threshold is not None and rank > self._threshold:
            return
        key = rinv.query_key(query)
        if key in self._kept:
            return
        order = (rank, key)
        if len(self._kept) >= self.size:
            worst = max(self._kept, key=lambda k: self._kept[k][0])
            if order >= self._kept[worst][0]:
                return
            del self._kept[worst]
        self._kept[key] = (order, _owned(query))
        if len(self._kept) >= self.size:
            self._threshold = max(order[0] for order, _ in self._kept.values())

    def rows(self) -> list[EncodedQuery]:
        """The kept rows, smallest rank first."""
        return [q for _, q in sorted(self._kept.values(), key=lambda item: item[0])]

    def __len__(self) -> int:
        return len(self._kept)


def gate_plan(
    inference: RowForward,
    reservoirs: Mapping[tuple[str, int], Reservoir],
    fallback: Sequence[EncodedQuery],
    roles: Sequence[str],
) -> dict[tuple[str, int], list[EncodedQuery]]:
    """The queries the reload gate probes in each (role, bucket) graph, filler last.

    Per graph: up to ``GATE_PER_BUCKET`` rows of its reservoir (served rows, smallest rank first);
    a graph whose reservoir is empty takes the same number of ``fallback`` queries of its role
    that fit its width (smallest rank first). A role short of ``GATE_MIN_PER_ROLE`` distinct
    queries is topped up from ``fallback``, each in the narrowest graph that holds it. Every
    graph has the filler, so every (role, bucket) graph is probed.
    """
    plan: dict[tuple[str, int], list[EncodedQuery]] = {}
    for role in roles:
        widest = inference.buckets[-1].max_candidates
        mine = sorted(
            (q for q in fallback if q.kind == role and q.pending.shape[0] <= widest), key=row_rank
        )
        for index, bucket in enumerate(inference.buckets):
            served = reservoirs.get((role, index))
            chosen = served.rows()[:GATE_PER_BUCKET] if served is not None else []
            if not chosen:
                chosen = [q for q in mine if q.pending.shape[0] <= bucket.max_candidates][
                    :GATE_PER_BUCKET
                ]
            plan[(role, index)] = list(chosen)
        have = {rinv.query_key(q) for qs in plan.values() for q in qs if q.kind == role}
        missing = GATE_MIN_PER_ROLE - len(have)
        if missing > 0:
            # even steps over the candidate counts, as the start-up probe is spread
            rest = sorted(
                (q for q in mine if rinv.query_key(q) not in have),
                key=lambda q: (q.pending.shape[0], row_rank(q)),
            )
            step = max(1, len(rest) // missing)
            for query in rest[::step][:missing]:
                width = query.pending.shape[0]
                plan[(role, bucket_index(width, inference.buckets))].append(query)
    for (role, _), queries in plan.items():
        queries.append(inference.filler(role))
    return plan


def gate_probe(
    inference: RowForward, plan: Mapping[tuple[str, int], Sequence[EncodedQuery]], seed: int
) -> dict[str, str] | None:
    """The self-referential probe on every graph of ``plan``: each query's answer alone in row 0
    equals its answer at random rows in the four modes (PRNG seeded with ``seed``) and is finite.
    The digests, keyed ``role:bucket:query``, or None when any query fails."""
    rng = random.Random(seed)
    found: dict[str, str] = {}
    for (role, index), queries in sorted(plan.items()):
        for query in queries:
            digest = probe_answer(inference, role, index, query, queries, rng)
            if digest is None:
                return None
            found[f"{role}:{index}:{rinv.query_key(query)}"] = digest
    return found


def _report_matches(report: Any, r_inv: Mapping[str, Any]) -> bool:
    try:
        return (
            isinstance(report, dict)
            and report.get("passed") is True
            and report.get("mismatch_count") == 0
            and report.get("queries") == r_inv["queries"]
            and sha256_hex(jcs(report)) == r_inv["report_sha256"]
        )
    except (TypeError, ValueError):
        return False


def _valid_entry(r_inv: Any) -> bool:
    return (
        isinstance(r_inv, dict)
        and set(r_inv) == set(fp.R_INV_FIELDS)
        and r_inv["result"] == "passed"
        and isinstance(r_inv["queries"], int)
        and not isinstance(r_inv["queries"], bool)
        and r_inv["queries"] > 0
        and isinstance(r_inv["report_sha256"], str)
        and KEY_PATTERN.fullmatch(r_inv["report_sha256"]) is not None
    )


@dataclass(frozen=True)
class CachedResult:
    """A cache entry that passed every check of the file: the entry and its report."""

    r_inv: dict[str, Any]
    report: dict[str, Any]


class RinvCache:
    """A directory of passed R-inv results, one file per key.

    The directory must be a real directory owned by the current user that no one else can write
    to; otherwise nothing is read or written (``log`` gets a sentence stating the rule).
    """

    def __init__(self, directory: Path, log: Callable[[str], None] | None = None) -> None:
        self.directory = directory
        self._log = log or (lambda _message: None)

    def _path(self, key: str, prefix: str = "") -> Path:
        if KEY_PATTERN.fullmatch(key) is None:
            raise ValueError("a cache key is 64 lower-case hex digits")
        return self.directory / f"{prefix}{key}.json"

    def trusted(self) -> bool:
        """Whether the directory may hold results (a missing one is made on the first store)."""
        try:
            info = os.lstat(self.directory)
        except FileNotFoundError:
            return True
        except OSError:
            self._log("the R-inv cache directory cannot be inspected: not used")
            return False
        if not stat.S_ISDIR(info.st_mode):
            self._log("the R-inv cache is a directory, not a link or a file: not used")
            return False
        if info.st_uid != os.getuid():
            self._log("the R-inv cache directory must be owned by the current user: not used")
            return False
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            self._log("the R-inv cache directory must not be writable by group or others: not used")
            return False
        return True

    def lookup(self, key: str) -> CachedResult | None:
        """The result stored under ``key`` if every check of the file holds, else None."""
        path = self._path(key)
        if not self.trusted():
            return None
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(document, dict)
            or set(document) != {"format", "key", "r_inv", "report"}
            or document["format"] != CACHE_FORMAT
            or document["key"] != key
            or not _valid_entry(document["r_inv"])
            or not _report_matches(document["report"], document["r_inv"])
        ):
            return None
        return CachedResult(document["r_inv"], document["report"])

    def store(
        self,
        key: str,
        r_inv: Mapping[str, Any],
        report: Mapping[str, Any],
    ) -> None:
        """Write a passed result (atomically: a reader sees all of it or none)."""
        if not _valid_entry(dict(r_inv)) or not _report_matches(dict(report), r_inv):
            raise ValueError("only a passed R-inv result, with its report, is cached")
        path = self._path(key)
        if not self.trusted():
            return
        body = (
            jcs(
                {
                    "format": CACHE_FORMAT,
                    "key": key,
                    "r_inv": dict(r_inv),
                    "report": dict(report),
                }
            )
            + b"\n"
        )
        scratch = path.with_name(f".{key}.{os.getpid()}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(body)
            os.replace(scratch, path)
        except OSError:
            scratch.unlink(missing_ok=True)
            self._log("the R-inv cache entry cannot be written: not stored")

    def lookup_cross(self, key: str) -> bool:
        """Whether a passed cross-worker check is stored under ``key`` (a failed one never is)."""
        path = self._path(key, CROSS_PREFIX)
        if not self.trusted():
            return False
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            isinstance(document, dict)
            and set(document) == {"format", "key", "checks", "passed"}
            and document["format"] == CROSS_FORMAT
            and document["key"] == key
            and document["passed"] is True
            and isinstance(document["checks"], int)
            and not isinstance(document["checks"], bool)
            and document["checks"] > 0
        )

    def store_cross(self, key: str, checks: int) -> None:
        """Write a passed cross-worker check (atomically)."""
        if checks < 1:
            raise ValueError("a cached cross-worker check ran at least one placement")
        path = self._path(key, CROSS_PREFIX)
        if not self.trusted():
            return
        body = jcs({"format": CROSS_FORMAT, "key": key, "checks": checks, "passed": True}) + b"\n"
        scratch = path.with_name(f".{CROSS_PREFIX}{key}.{os.getpid()}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(body)
            os.replace(scratch, path)
        except OSError:
            scratch.unlink(missing_ok=True)
            self._log("the cross-worker cache entry cannot be written: not stored")

    def lookup_pool(self, key: str) -> list[EncodedQuery] | None:
        """The encoded pool stored under ``key`` if the file is exactly one, else None."""
        if KEY_PATTERN.fullmatch(key) is None:
            raise ValueError("a cache key is 64 lower-case hex digits")
        path = self.directory / f"{POOL_PREFIX}{key}{POOL_SUFFIX}"
        if not self.trusted():
            return None
        try:
            data = path.read_bytes()
            document = json.loads(_safetensors_metadata(data).get(POOL_METADATA, ""))
            tensors = _unpack_tensors(data)
        except Exception:  # an unreadable or foreign file is a miss, whatever it is
            return None
        if tensors is None:
            return None
        return _pool_of(document, tensors, key)

    def store_pool(self, key: str, pool: Sequence[EncodedQuery]) -> None:
        """Write an encoded pool (atomically) and remove every other stored pool: one is kept.

        A safetensors file: tensor ``q{index:06d}.{field}`` is that field of that query, and the
        metadata holds the format, the key and each query's kind and own count as one JSON text.
        """
        if KEY_PATTERN.fullmatch(key) is None:
            raise ValueError("a cache key is 64 lower-case hex digits")
        if not self.trusted():
            return
        path = self.directory / f"{POOL_PREFIX}{key}{POOL_SUFFIX}"
        document = {
            "format": POOL_FORMAT,
            "key": key,
            "queries": [{"kind": q.kind, "n_own": q.n_own} for q in pool],
        }
        tensors = {
            f"q{index:06d}.{name}": tensor.detach().cpu().contiguous()
            for index, query in enumerate(pool)
            for name, tensor in query.tensors().items()
        }
        body = _pack_tensors(tensors, {POOL_METADATA: json.dumps(document, sort_keys=True)})
        scratch = path.with_name(f".{POOL_PREFIX}{key}.{os.getpid()}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(body)
            os.replace(scratch, path)
            for other in self.directory.glob(f"{POOL_PREFIX}*{POOL_SUFFIX}"):
                if other != path:
                    other.unlink(missing_ok=True)
        except OSError:
            scratch.unlink(missing_ok=True)
            self._log("the R-inv pool cannot be written: not stored")

    def record(self, event: Mapping[str, Any]) -> None:
        """Append one evidence line (JCS) to the directory's events file; best effort."""
        if not self.trusted():
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(
                self.directory / EVIDENCE_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
            )
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(jcs(dict(event)) + b"\n")
        except OSError:
            self._log("the R-inv cache events file cannot be written")
