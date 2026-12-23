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
    check_routing,
    read_backend_admission_lines_hashed,
)

from areneon_ml.loop.driver import LoopError


def _entry(config: Any, kind: str = "battle-native") -> dict[str, Any] | None:
    found: list[dict[str, Any]] = config.raw["generation"].get("backends", [])
    return next((entry for entry in found if entry["kind"] == kind), None)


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


def declared_admission_hash(config: Any) -> str | None:
    """The admission hash the run's config names for its ledger (``None``: no native backend)."""
    entry = _entry(config)
    return None if entry is None else str(entry["admission_hash"])


def load_backend_ledger(
    config: Any, path: Path, showdown_commit: str, text: str | None = None
) -> dict[str, Any]:
    """Read the root ledger (the lines form) of a run and check the run's declaration against it.

    ``text`` is the file's content when the caller has already read it (the one read it keys on).
    """
    entry = _entry(config)
    routing = routing_of(config)
    if entry is None or routing is None:
        raise LoopError("the run config declares no native battle backend")
    if _entry(config, "probe-native") is not None:
        raise LoopError(
            "the run config names a native probe, which native play does not serve yet: no run may "
            "say its probe answered when every query went to Showdown"
        )
    try:
        ledger, ledger_hash = read_backend_admission_lines_hashed(
            path.read_text(encoding="utf-8") if text is None else text, showdown_commit
        )
    except AdmissionError as exc:
        raise LoopError(f"backend ledger: {exc}") from exc
    if ledger_hash != entry["admission_hash"]:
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
