"""The R-inv result cache of the wave host (ADR-032 section 4; K1 round 2, #1539).

A wave host process runs R-inv (about 46 s of host CPU) before it plays, and a generation starts
many host processes on one machine with one pair of networks. R-inv is a measurement of this
machine's inference (device, drivers, torch), these weights, these bucket shapes and this pool of
queries: when every one of those is the same, so is the result it would write into
``inference-env.json``. The cache stores a *passed* result under a key over every input the
result depends on, and a process that finds its exact key adopts the entry instead of measuring
again. It never skips the check for an input it has not seen: any change of an input is another
key, and a missing, unreadable, malformed or failed entry is a miss (R-inv then runs).

What the key covers: the cache format and the sources of every module whose code produces or
shapes the measurement (``CODE_MODULES``); the environment fingerprint without its R-inv entry
(GPU, drivers, torch, TF32 and workspace settings, and the graph configuration hash: buckets, row
counts, token rows, model configs, temperature); the weights of both networks; the fillers; the
pool's identity (the views, the seed and each role's encoder version); the number of checks and
the seed; and the runtime (``runtime_inputs``): the device actually used with its index and GPU
identity, the determinism and cuDNN flags, the thread counts and CUDA_VISIBLE_DEVICES, the Python,
numpy and torch builds.

A hit is never taken on the key alone. Every process that finds its key re-runs a small probe on
its own device (``probe_digests``: ``PROBE_PER_ROLE`` queries per role, spread over the candidate
counts, each alone in row 0 and repeated in every row) and adopts the entry only when the probe's
digests equal the ones the entry stored; any difference is a miss and the full R-inv runs, so a
nondeterministic or faulty device is caught in every process. The entry stores the whole R-inv
report, whose hash must equal the ``report_sha256`` it carries, and the cache directory must be
owned by the current user and writable by nobody else, or it is not used.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import re
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv
from areneon_ml.native_play.buckets import bucket_index
from areneon_ml.native_play.inference import BucketedInference

CACHE_FORMAT = "rinv-cache/2"
CACHE_ENV = "ARENEON_RINV_CACHE"
KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
#: Probe queries per role on a hit. Eight per role, taken at even steps of the candidate counts,
#: reach every bucket width a pool has while costing about two dozen small forwards (well under a
#: second on a GPU), against the 46 s of the full check they stand in for.
PROBE_PER_ROLE = 8
EVIDENCE_FILE = "rinv-cache-events.jsonl"

#: The modules whose code decides what R-inv measures: the check itself, the forward it runs, the
#: bucket shapes, the softmax, the collation and the network and encoder that make its queries.
CODE_MODULES = (
    "areneon_ml.native_play.rinv",
    "areneon_ml.native_play.inference",
    "areneon_ml.native_play.buckets",
    "areneon_ml.native_play.softmax",
    "areneon_ml.native_play.fingerprint",
    "areneon_ml.native_play.queries",
    "areneon_ml.native_play.setup",
    "areneon_ml.native_play.startup_cache",
    "areneon_ml.model.batch",
    "areneon_ml.model.encoder",
    "areneon_ml.model.network",
    "areneon_ml.reducer.reducer",
    "areneon_ml.worker.view",
)


def code_digest() -> str:
    """One hash of the source files of ``CODE_MODULES``."""
    digest = hashlib.sha256()
    for name in CODE_MODULES:
        path = inspect.getsourcefile(importlib.import_module(name))
        assert path is not None, name  # the modules are source files of this package
        digest.update(name.encode())
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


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


def rinv_key(  # noqa: PLR0913
    *,
    base: Mapping[str, Any],
    runtime: Mapping[str, Any],
    networks: Mapping[str, PolicyNetwork],
    fillers: Mapping[str, EncodedQuery],
    pool_identity: str,
    checks: int,
    seed: int,
) -> str:
    """The key of an R-inv result: every input it depends on, hashed together.

    ``base`` is the environment fingerprint with a placeholder R-inv entry (its other fields are
    the key's environment part); ``runtime`` is ``runtime_inputs``.
    """
    environment = {k: v for k, v in base.items() if k != "r_inv"}
    return sha256_hex(
        jcs(
            {
                "format": CACHE_FORMAT,
                "code": code_digest(),
                "environment": environment,
                "runtime": dict(runtime),
                "weights": {role: weights_digest(networks[role]) for role in sorted(networks)},
                "fillers": {role: rinv.query_key(fillers[role]) for role in sorted(fillers)},
                "pool": pool_identity,
                "checks": checks,
                "seed": seed,
            }
        )
    )


def probe_digests(
    inference: BucketedInference, queries: Sequence[EncodedQuery]
) -> dict[str, str] | None:
    """The probe: each query's digest alone in row 0 of its bucket, held to the same answer when
    the query fills every row (row 0 and the last row). None when a replay disagrees with the
    reference: the device is not row-invariant now."""
    found: dict[str, str] = {}
    for query in queries:
        role = query.kind
        index = bucket_index(query.pending.shape[0], inference.buckets)
        rows = inference.buckets[index].rows
        logits, value, _ = inference.forward_rows(role, index, [query])
        want = (logits[0].clone(), value[0].clone())
        logits, value, _ = inference.forward_rows(role, index, [query] * rows)
        for row in (0, rows - 1):
            if not (torch.equal(logits[row], want[0]) and torch.equal(value[row], want[1])):
                return None
        found[rinv.query_key(query)] = rinv._digest(*want)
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


def _valid_probe(probe: Any) -> bool:
    return (
        isinstance(probe, dict)
        and bool(probe)
        and all(
            isinstance(k, str)
            and isinstance(v, str)
            and KEY_PATTERN.fullmatch(k) is not None
            and KEY_PATTERN.fullmatch(v) is not None
            for k, v in probe.items()
        )
    )


@dataclass(frozen=True)
class CachedResult:
    """A cache entry that passed every check of the file: the entry, its report, its probe."""

    r_inv: dict[str, Any]
    report: dict[str, Any]
    probe: dict[str, str]


class RinvCache:
    """A directory of passed R-inv results, one file per key.

    The directory must be a real directory owned by the current user that no one else can write
    to; otherwise nothing is read or written (``log`` gets a sentence stating the rule).
    """

    def __init__(self, directory: Path, log: Callable[[str], None] | None = None) -> None:
        self.directory = directory
        self._log = log or (lambda _message: None)

    def _path(self, key: str) -> Path:
        if KEY_PATTERN.fullmatch(key) is None:
            raise ValueError("a cache key is 64 lower-case hex digits")
        return self.directory / f"{key}.json"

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
            or set(document) != {"format", "key", "r_inv", "report", "probe"}
            or document["format"] != CACHE_FORMAT
            or document["key"] != key
            or not _valid_entry(document["r_inv"])
            or not _report_matches(document["report"], document["r_inv"])
            or not _valid_probe(document["probe"])
        ):
            return None
        return CachedResult(document["r_inv"], document["report"], document["probe"])

    def store(
        self,
        key: str,
        r_inv: Mapping[str, Any],
        report: Mapping[str, Any],
        probe: Mapping[str, str],
    ) -> None:
        """Write a passed result (atomically: a reader sees all of it or none)."""
        if not _valid_entry(dict(r_inv)) or not _report_matches(dict(report), r_inv):
            raise ValueError("only a passed R-inv result, with its report, is cached")
        if not _valid_probe(dict(probe)):
            raise ValueError("a cached result carries its probe digests")
        path = self._path(key)
        if not self.trusted():
            return
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        body = (
            jcs(
                {
                    "format": CACHE_FORMAT,
                    "key": key,
                    "r_inv": dict(r_inv),
                    "report": dict(report),
                    "probe": dict(probe),
                }
            )
            + b"\n"
        )
        scratch = path.with_name(f".{key}.{os.getpid()}.tmp")
        descriptor = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(body)
        os.replace(scratch, path)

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
