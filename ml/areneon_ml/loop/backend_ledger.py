"""The loop driver's check of a run's native battle backend against its root ledger (ADR-031
section 4, erratum E31.1).

A run config declares the backend in ``generation.backends`` (its version, the root ledger's
``admission_hash``, the ledger's tier and ``routing_format``) and, for an experiment arm,
``experiment_arm``. Loading the ledger refuses a run whose declaration differs from the ledger:
another hash, another backend version or pin, another tier, and a routing the tier and the
corpus's actor mix do not allow. The TS twin of the routing rules is ``checkRouting`` in
``@areneon/differential``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import (
    AdmissionError,
    admission_hash,
    check_routing,
    read_backend_admission_lines,
)

from areneon_ml.loop.driver import LoopError


def _entry(config: Any) -> dict[str, Any] | None:
    found = config.raw["generation"].get("backends")
    entry: dict[str, Any] | None = None if not found else found[0]
    return entry


def routing_of(config: Any) -> dict[str, Any] | None:
    """The routing a run declares (``routing_format`` absent means 1, ``experiment_arm`` absent
    means false), or ``None`` for a run with no native backend."""
    entry = _entry(config)
    if entry is None:
        return None
    return {
        "routing_format": entry.get("routing_format", 1),
        "tier": entry["tier"],
        "experiment_arm": config.raw.get("experiment_arm") is True,
    }


def load_backend_ledger(config: Any, path: Path, showdown_commit: str) -> dict[str, Any]:
    """Read the root ledger (the lines form) of a run and check the run's declaration against it."""
    entry = _entry(config)
    routing = routing_of(config)
    if entry is None or routing is None:
        raise LoopError("the run config declares no native battle backend")
    try:
        ledger = read_backend_admission_lines(path.read_text(encoding="utf-8"), showdown_commit)
    except AdmissionError as exc:
        raise LoopError(f"backend ledger: {exc}") from exc
    if admission_hash(ledger) != entry["admission_hash"]:
        raise LoopError("backend ledger: it is not the one the run's admission_hash names")
    backend = ledger["backend"]
    if (backend["backend_format"], backend["backend_commit"]) != (
        entry["backend_format"],
        entry["backend_commit"],
    ):
        raise LoopError("backend ledger: it is for another backend version than the run declares")
    try:
        check_routing(ledger, **routing)
    except AdmissionError as exc:
        raise LoopError(f"backend ledger: {exc}") from exc
    return ledger
