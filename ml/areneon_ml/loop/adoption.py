"""May a pair be adopted, as far as the engine that played its games is concerned (ADR-031 section
4, errata E31.1 and E31.2)? ``python -m areneon_ml.loop adoptable`` asks it, and every step that
hands a checkpoint on as evidence asks it too (``loop provenance``).

It is refused when the pair's ancestry holds a tainted generation nobody cleared, a native
generation whose records do not name the engine or that no tensor audit checked, a native engine
below the full tier, or, for a lineage from a fresh network, an engine that the run's own model has
not checked; when that check found a difference; and while battles declared for it are not
accounted for. How strong the pair is, is another question. The run is only read.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import log_head
from areneon_contracts.contracts import jcs

from areneon_ml.checkpoint.binding import ADOPTION_FORMAT
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import known_events
from areneon_ml.loop.driver import (
    LoopError,
    export_provenance,
    native_generations,
    provenance_graph,
)
from areneon_ml.loop.native_run import summary_dir
from areneon_ml.loop.own_model_check import (
    OwnModelCheckError,
    recorded_difference,
    recorded_pass,
    unaccounted,
)
from areneon_ml.loop.start_point import ancestry

#: The modes of a tensor audit that compared something (ADR-032 section 5.4).
AUDITED = ("full", "sampled")


def _audited(run_dir: Path, generation: int) -> bool:
    """Whether a generation's native games were audited: the kept summary says that decisions were
    compared and none differed. One that is gone or cannot be read says nothing."""
    try:
        summary = layout.read_json(summary_dir(run_dir) / f"g{generation:06d}.json")
        audit = summary["tensor_audit"]
        return bool(audit["mode"] in AUDITED and audit["checked"] > 0 and audit["mismatched"] == 0)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def adoption_answer(
    run_dir: Path, generation: int | None = None, *, allow_pruned: bool = False
) -> dict[str, Any]:
    """The answer for a pair of a run (default: the newest), with every reason against it and what
    it was read from."""
    newest = layout.latest_complete(run_dir)
    if newest is None:
        raise LoopError("the run directory holds no committed generation")
    if "checkpoints" not in newest.manifest:
        raise LoopError("a population has no single pair: this reads a single lineage")
    asked = newest.generation if generation is None else generation
    if not 0 <= asked <= newest.generation:
        raise LoopError(f"generation {asked} is not committed")
    manifest = layout.read_json(layout.generation_dir(run_dir, asked) / layout.MANIFEST)
    pair = sorted(manifest["checkpoints"].values())
    graph = provenance_graph(run_dir, allow_pruned=allow_pruned)
    played = native_generations(run_dir, asked)
    unnamed = [str(number) for number, said in played.items() if not said]
    unaudited = [str(number) for number in played if not _audited(run_dir, number)]
    before = ancestry(run_dir)
    inherited = [] if before is None else list(before.not_adoptable)
    # A warm start's own records, or an earlier run's, may name an engine as well.
    native = bool(played or inherited or graph.simulated_ancestry(pair))
    known = known_events(run_dir)
    if known.warning is not None:
        sys.stderr.write(f"areneon loop: WARNING: {known.warning}\n")
    # The log holds a difference also when the state that led to it is gone.
    differs = any(event["cause"] == "check_difference" for event in known.events)
    passed, difference, open_ranges, distrust = None, None, [], []
    try:
        passed, difference = recorded_pass(run_dir), recorded_difference(run_dir)
        open_ranges = unaccounted(run_dir)
    except OwnModelCheckError as error:
        distrust = [str(error)]
    reasons = [
        f"{what}: {', '.join(found)}"
        for what, found in (
            # The taints of a difference wait for the driver's next start: the result decides.
            (
                "the check with this run's own model found a difference",
                [difference or "in the event log"]
                if native and (differs or difference is not None)
                else [],
            ),
            (
                "the backend event log lacks events that the newest generation holds: lines of it "
                "are lost, and later ones may be as well",
                [str(known.lost)] if known.lost else [],
            ),
            ("what is recorded of that check cannot be trusted", distrust if native else []),
            (
                "battles declared for that check are not accounted for (record-check, or "
                "drop-check with the reason)",
                open_ranges if native else [],
            ),
            ("the generation this run started from may not be adopted", inherited),
            ("a native generation names no simulator", unnamed),
            ("a native generation has no tensor audit", unaudited),
            ("the lineage holds an uncleared taint", graph.tainted_ancestry(pair)[:1]),
            (
                "the lineage holds a provisional-tier native simulator",
                graph.provisional_ancestry(pair)[:1],
            ),
            (
                "the lineage started from a fresh network and played natively without a passed "
                "check of the engine with its own model",
                graph.unchecked_ancestry(pair, passed)[:1],
            ),
        )
        if found
    ]
    return {
        "format": ADOPTION_FORMAT,
        "generation": asked,
        "checkpoints": pair,
        "run_config_hash": manifest["run_config_hash"],
        "native": native,
        "adoptable": reasons == [],
        "reasons": reasons,
        "own_model_check": passed,
        # Of the log itself: what it lost is not put back into the head.
        "event_log_head": log_head(known.events[: len(known.events) - known.lost]),
    }


def native_answer(run_dir: Path) -> dict[str, Any] | None:
    """The newest pair's answer for a single lineage with natively played games; None for every
    other run, which has nothing to say of its engine."""
    newest = layout.latest_complete(run_dir)
    if newest is None or "checkpoints" not in newest.manifest:
        return None
    answer = adoption_answer(run_dir)
    return answer if answer["native"] else None


def adoptable(run_dir: Path, generation: int | None = None) -> dict[str, Any]:
    """The answer when it is yes; else a ``LoopError`` with every reason. Whatever adopts, exports
    or publishes a checkpoint, or restores one for that, calls this."""
    answer = adoption_answer(run_dir, generation)
    if not answer["adoptable"]:
        raise LoopError(f"not adoptable: {'; '.join(answer['reasons'])}")
    return answer


def export_run(
    run_dir: Path, out_dir: Path, *, not_for_adoption: bool = False, mark_refused: bool = False
) -> str:
    """``loop provenance``: the export of a run's records and sources, as evidence for adoption.

    A run with native games is exported with the answer for its newest pair beside it, and refused
    when that is no, unless the export is marked ``not_for_adoption``. ``mark_refused`` marks it
    exactly then, and says so: for a copy of a run, which has to work for every run and must not
    look like evidence. Every other run's export is the bytes it always was. Returns the
    registry's hash."""
    answer = native_answer(run_dir)
    if answer is None:
        if not_for_adoption:
            raise LoopError("--not-for-adoption is for a run with natively played games")
        return export_provenance(run_dir, out_dir)
    if not answer["adoptable"] and mark_refused:
        not_for_adoption = True
        sys.stderr.write(
            f"areneon loop: WARNING: no pair of this run may be adopted: "
            f"{'; '.join(answer['reasons'])}. Its provenance export is marked as no evidence\n"
        )
    if not answer["adoptable"] and not not_for_adoption:
        raise LoopError(
            f"not adoptable: {'; '.join(answer['reasons'])}. Give --not-for-adoption for an "
            "export that is marked as no evidence for adoption"
        )
    marked = {**answer, "not_for_adoption": not_for_adoption}
    return export_provenance(run_dir, out_dir, jcs(marked))
