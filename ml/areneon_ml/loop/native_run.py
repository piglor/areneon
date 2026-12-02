"""The driver's side of a natively played generation (ADR-032 section 7, N7 S7f).

The Node play script runs the attempt machine (``native-generation.ts``) and knows nothing of the
run directory's log. This module builds what it is handed (the standing: the ledger in force, the
routing, the run's event log and the committed generations' native entities) and reads back what it
returns (the events the generation added, its history entry, the tensor audit). The events are
staged in the generation's partial directory and appended to the run log after the commit, by the
one writer in ``backend_events.py``, under the run lock.

Where things live: ``<generation>/native-history.json`` is part of the generation (hashed with it;
it is what a later revocation taints and is deterministic), and ``<run>/native/g<N>.json`` is the
generation's summary (audit cost, attempts), written after the commit and outside every hash, like
the run-metrics record.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import read_run_log

HISTORY = "native-history.json"
SUMMARY_DIR = "native"


@dataclass(frozen=True)
class NativeRun:
    """A run's native battle backend: its root ledger (read and checked by ``load_backend_ledger``)
    and the routing the config declares."""

    ledger: dict[str, Any]
    routing: dict[str, Any]


@dataclass(frozen=True)
class NativeRequest:
    """What one generation's play call is given: the standing file the Node side reads, where it
    writes its summary, and the policy id the games routed to Showdown are labelled with."""

    state_path: Path
    summary_path: Path
    routed_policy_id: str


def routed_policy_id_of(policy_id: str) -> str:
    """The behaviour id of the routed Showdown games (ADR-032 section 4): ``policy:`` + the
    SHA-256 of the JCS of ``{native_routed_of: <the pair's id>}``, a valid policy id that is
    another policy than the pair's own and than any baseline."""
    return f"policy:{sha256_hex(jcs({'native_routed_of': policy_id}))}"


def committed_history(run_dir: Path, generations: list[int]) -> list[dict[str, Any]]:
    """The native entities of each committed generation that played a native game."""
    found: list[dict[str, Any]] = []
    for generation in generations:
        path = layout.generation_dir(run_dir, generation) / HISTORY
        if path.exists():
            entry = layout.read_json(path)
            found.append({"generation": entry["generation"], "entities": entry["entities"]})
    return found


def standing_state(native: NativeRun, run_dir: Path, last_committed: int) -> dict[str, Any]:
    """The JSON the play script resumes its standing from."""
    committed_generations = [
        g for g in range(1, last_committed + 1) if layout.generation_dir(run_dir, g).is_dir()
    ]
    return {
        "ledger": native.ledger,
        "routing": native.routing,
        "events": read_run_log(run_dir),
        "committed": committed_history(run_dir, committed_generations),
        "journaled": [],
        "last_committed": max(committed_generations, default=0),
    }


def summary_dir(run_dir: Path) -> Path:
    return run_dir / SUMMARY_DIR
