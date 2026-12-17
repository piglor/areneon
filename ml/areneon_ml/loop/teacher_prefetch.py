"""Fetching the teacher draw while the generation plays (``ppo.imitation``).

The learner's teacher draw for a generation is the first K indices of a permutation fixed by its
seed and update index, and K follows the generation's Battle steps, which exist only after the
play. The permutation does not wait for them: this module starts the fetch of a prefix a quarter
longer than the previous generation's K, before the play, in forked workers, and the update then
finds those steps in memory (``TeacherSet.fetch``) and reads only a shortfall. The steps and the
draw are the same bytes as without it, so a run is the same bytes; only the train phase's time
moves.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from areneon_ml.learner.imitation import PendingFetch, TeacherSet
from areneon_ml.learner.trainer import Learner
from areneon_ml.loop import layout


def previous_battle_steps(report: Path) -> int | None:
    """The Battle steps a stored ``train-report.json`` counts, or ``None`` where there is no such
    report (the first generation, a member that did not train)."""
    if not report.is_file():
        return None
    raw = layout.read_json(report)
    battle = raw.get("battle") if isinstance(raw, dict) else None
    steps = battle.get("steps") if isinstance(battle, dict) else None
    return steps if isinstance(steps, int) and not isinstance(steps, bool) else None


def start(
    teacher: TeacherSet, drawers: Sequence[tuple[Learner, int | None]]
) -> PendingFetch | None:
    """Begin fetching what the learners' coming updates will draw (one pass over the union, each
    index once). ``drawers`` pairs a learner with its previous generation's Battle steps, ``None``
    where unknown (it then gets no prefetch). Call it from the main thread before the play; the
    workers are forked, so a later generation's fork also carries the play session's open pipes."""
    wanted: dict[int, None] = {}
    for learner, steps in drawers:
        if steps is not None:
            wanted.update(dict.fromkeys(learner.teacher_prefetch_indices(steps, len(teacher))))
    return teacher.prefetch(list(wanted))


def finish(teacher: TeacherSet | None, pending: PendingFetch | None) -> None:
    """Stop and reap any worker still running and free the prefetched steps."""
    if pending is not None:
        pending.cancel()
    if teacher is not None:
        teacher.drop_prefetch()
