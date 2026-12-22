"""``python -m areneon_ml.loop adoptable --run-dir R [--generation G]``: may this pair be adopted,
as far as the engine that played its games is concerned (ADR-031 section 4, errata E31.1, E31.2)?

It refuses a pair whose ancestry holds a tainted generation nobody cleared, a native engine below
the full tier, or, for a lineage from a fresh network, an engine that the run's own model has not
checked. A recorded difference refuses every natively played pair of the run. How strong the pair
is, is another question. Nothing is written.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import uncleared_taints

from areneon_ml.checkpoint.provenance import ProvenanceGraph
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import read_run_log
from areneon_ml.loop.driver import LoopError, provenance_inputs
from areneon_ml.loop.own_model_check import recorded_difference, recorded_pass


def _pair(run_dir: Path, generation: int) -> list[str]:
    manifest = layout.read_json(layout.generation_dir(run_dir, generation) / layout.MANIFEST)
    if "checkpoints" not in manifest:
        raise LoopError("a population has no single pair: this command reads a single lineage")
    return sorted(manifest["checkpoints"].values())


def adoptable(run_dir: Path, generation: int | None = None) -> dict[str, Any]:
    """The answer the command prints; a refusal is a ``ProvenanceError`` or a ``LoopError``."""
    newest = layout.latest_complete(run_dir)
    if newest is None:
        raise LoopError("the run directory holds no committed generation")
    asked = newest.generation if generation is None else generation
    if not 0 <= asked <= newest.generation:
        raise LoopError(f"generation {asked} is not committed")
    pair = _pair(run_dir, asked)
    records, sources = provenance_inputs(run_dir)
    tainted = {
        checkpoint
        for tainted_generation in uncleared_taints(read_run_log(run_dir))
        for checkpoint in _pair(run_dir, tainted_generation)
    }
    graph = ProvenanceGraph(records, sources, tainted)
    ancestry = graph.ancestry(pair).checkpoints
    native = any(r.simulators for r in records if r.checkpoint_id in ancestry)
    # The taints of a difference wait for the driver's next start: the result itself decides.
    if native and recorded_difference(run_dir):
        raise LoopError("the check with this run's own model found a difference: not adoptable")
    graph.assert_adoptable(pair, recorded_pass(run_dir))
    return {"generation": asked, "checkpoints": pair, "native": native, "adoptable": True}
