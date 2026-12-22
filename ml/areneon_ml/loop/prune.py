"""Free the disk of a run's old bulk files, once the results bucket holds them.

A committed generation keeps its training stream, its learner state's tensors and its Episodes,
which no later generation reads. :class:`Pruner` deletes them (``layout.prunable`` is the
rule for which files; the manifest, the records, the reports and the checkpoints stay) from every
generation that

* the results push has confirmed in the bucket (``<run-dir>.push/state.json``), and
* is older than the newest ``keep`` committed ones: a resume verifies and reads the newest whole.

Nothing is confirmed without that state file, so nothing is deleted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from areneon_ml.loop import layout


class PruneError(ValueError):
    """The push state is not of this run, or a rule of the call is broken."""


def confirmed_generation(run_dir: Path) -> int | None:
    """The newest generation the push confirmed (and every one before it), None without a state."""
    state = run_dir.with_name(f"{run_dir.name}.push") / "state.json"
    if not state.exists():
        return None
    try:
        value = json.loads(state.read_text(encoding="utf-8"))
        run_key = layout.read_json(run_dir / layout.CONFIG)["seeds"]["run_key"]
        confirmed = value["confirmed_generation"]
        ok = value["format"] == "run-push/1" and value["run_key"] == run_key
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PruneError("the push state cannot be read") from exc
    if not ok or not isinstance(confirmed, int) or isinstance(confirmed, bool) or confirmed < 0:
        raise PruneError("the push state is not of this run")
    return confirmed


def prune_generation(folder: Path) -> int:
    """Delete one generation's bulk files; returns the bytes freed."""
    freed = 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if layout.prunable(path.relative_to(folder).as_posix()):
            freed += path.stat().st_size
            path.unlink()
    return freed


@dataclass
class Pruner:
    run_dir: Path
    #: The newest committed generations that stay whole, at least one.
    keep: int
    #: The next generation to prune: every one before it is done.
    next: int = 0

    def __post_init__(self) -> None:
        if self.keep < 1:
            raise PruneError("the newest generation is always kept")

    def step(self, newest: int, needed: int) -> int:
        """Prune what may go; ``needed`` and later are still read. Returns the bytes freed."""
        confirmed = confirmed_generation(self.run_dir)
        if confirmed is None:
            return 0
        last = min(confirmed, newest - self.keep, needed - 1)
        freed = 0
        while self.next <= last:
            freed += prune_generation(layout.generation_dir(self.run_dir, self.next))
            self.next += 1
        return freed
