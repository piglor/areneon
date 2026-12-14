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
the seed.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv

CACHE_FORMAT = "rinv-cache/1"
CACHE_ENV = "ARENEON_RINV_CACHE"
KEY_PATTERN = re.compile(r"[0-9a-f]{64}")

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


def rinv_key(  # noqa: PLR0913
    *,
    base: Mapping[str, Any],
    networks: Mapping[str, PolicyNetwork],
    fillers: Mapping[str, EncodedQuery],
    pool_identity: str,
    checks: int,
    seed: int,
) -> str:
    """The key of an R-inv result: every input it depends on, hashed together.

    ``base`` is the environment fingerprint with a placeholder R-inv entry (its other fields are
    the key's environment part).
    """
    environment = {k: v for k, v in base.items() if k != "r_inv"}
    return sha256_hex(
        jcs(
            {
                "format": CACHE_FORMAT,
                "code": code_digest(),
                "environment": environment,
                "weights": {role: weights_digest(networks[role]) for role in sorted(networks)},
                "fillers": {role: rinv.query_key(fillers[role]) for role in sorted(fillers)},
                "pool": pool_identity,
                "checks": checks,
                "seed": seed,
            }
        )
    )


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


class RinvCache:
    """A directory of passed R-inv entries, one file per key."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, key: str) -> Path:
        if KEY_PATTERN.fullmatch(key) is None:
            raise ValueError("a cache key is 64 lower-case hex digits")
        return self.directory / f"{key}.json"

    def lookup(self, key: str) -> dict[str, Any] | None:
        """The passed R-inv entry stored under ``key``, or None (a miss, whatever the reason)."""
        path = self._path(key)
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(document, dict)
            or set(document) != {"format", "key", "r_inv"}
            or document["format"] != CACHE_FORMAT
            or document["key"] != key
            or not _valid_entry(document["r_inv"])
        ):
            return None
        entry: dict[str, Any] = document["r_inv"]
        return entry

    def store(self, key: str, r_inv: Mapping[str, Any]) -> None:
        """Write a passed entry (atomically: a concurrent reader sees all of it or none)."""
        if not _valid_entry(dict(r_inv)):
            raise ValueError("only a passed R-inv entry is cached")
        path = self._path(key)
        self.directory.mkdir(parents=True, exist_ok=True)
        body = jcs({"format": CACHE_FORMAT, "key": key, "r_inv": dict(r_inv)}) + b"\n"
        scratch = path.with_name(f".{key}.{os.getpid()}.tmp")
        scratch.write_bytes(body)
        os.replace(scratch, path)
