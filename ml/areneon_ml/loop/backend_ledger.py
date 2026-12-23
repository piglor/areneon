"""The loop driver's check of a run's native battle backend against its root ledger (ADR-031
section 4, erratum E31.1).

A run config declares the backend in ``generation.backends`` (its version, the root ledger's
``admission_hash``, the ledger's tier and ``routing_format``) and, for an experiment arm,
``experiment_arm``. Loading the ledger refuses a run whose declaration differs from the ledger:
another hash, another backend version or pin, another tier, and a routing the tier and the
corpus's actor mix do not allow. The TS twin of the routing rules is ``checkRouting`` in
``@areneon/differential``.

A run whose games read the damage feature rows also names the native probe's ledger (a
``probe-native`` entry). That ledger is the committed file of the run's two engine commits, held to
the declared hash and the same rules, and it must be of the battle ledger's engine commit.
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

#: The committed admission ledgers of the native backends.
BACKENDS = Path(__file__).resolve().parents[3] / "config/backends"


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


def probe_ledger_file(config: Any, showdown_commit: str, directory: Path = BACKENDS) -> Path | None:
    """The committed ledger file of the native probe the run names (``None``: it names none): its
    name carries the pinned engine's commit and the probe's, eight digits each."""
    entry = _entry(config, "probe-native")
    if entry is None:
        return None
    pins = f"{showdown_commit[:8]}-{entry['backend_commit'][:8]}"
    path = directory / f"{config.raw['format_id']}.native-probe.admission.{pins}.jsonl"
    if not path.is_file():
        raise LoopError("probe ledger: there is no committed ledger of the run's engine commits")
    return path


def check_probe_ledger(config: Any, showdown_commit: str, directory: Path = BACKENDS) -> None:
    """Hold the probe ledger a run names to the run's declaration; a run that names none passes."""
    entry = _entry(config, "probe-native")
    path = probe_ledger_file(config, showdown_commit, directory)
    if entry is None or path is None:
        return
    try:
        ledger, ledger_hash = read_backend_admission_lines_hashed(
            path.read_text(encoding="utf-8"), showdown_commit
        )
    except AdmissionError as exc:
        raise LoopError(f"probe ledger: {exc}") from exc
    if ledger_hash != entry["admission_hash"]:
        raise LoopError("probe ledger: it is not the one the run's admission_hash names")
    backend = ledger["backend"]
    if (ledger["level"], backend["kind"]) != ("mechanics-query", "native-probe"):
        raise LoopError("probe ledger: it is not a ledger of the native probe")
    if (backend["backend_format"], backend["backend_commit"]) != (
        entry["backend_format"],
        entry["backend_commit"],
    ):
        raise LoopError("probe ledger: it is for another backend version than the run declares")
    battle = _entry(config)
    if battle is None or battle["backend_commit"] != entry["backend_commit"]:
        raise LoopError("probe ledger: it is of another engine commit than the run's battle ledger")


def load_backend_ledger(
    config: Any,
    path: Path,
    showdown_commit: str,
    text: str | None = None,
    directory: Path = BACKENDS,
) -> dict[str, Any]:
    """Read the root ledger (the lines form) of a run and check the run's declaration against it.

    ``text`` is the file's content when the caller has already read it (the one read it keys on).
    """
    entry = _entry(config)
    routing = routing_of(config)
    if entry is None or routing is None:
        raise LoopError("the run config declares no native battle backend")
    check_probe_ledger(config, showdown_commit, directory)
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
