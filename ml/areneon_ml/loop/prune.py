"""Free the disk of a run's old bulk files, once the results bucket holds them.

A committed generation keeps its training stream, its learner state's tensors and its Episodes,
which hardly any later generation reads. :class:`Pruner` deletes them (``layout.prunable`` is the
rule for which files; the manifest, the records, the reports and the checkpoints stay) from every
generation that

* the results push has confirmed in the bucket: ``<run-dir>.push/state.json`` names its index and
  the hash of the very manifest that is here (the push removes the file as soon as the bucket no
  longer holds an index it names), and
* is older than the newest ``keep`` committed ones: a resume verifies and reads the newest whole,
  and
* is not read by the generation being made: with ``ppo.search_distill`` that one verifies every
  generation whose labels it trains on.

Nothing is confirmed without that state file, so nothing is deleted.

A run pushed without its games (``run-archive.ts push --without-games``) has them here only: what is
deleted of those is gone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from areneon_ml.learner.config import oldest_labels
from areneon_ml.loop import layout


class PruneError(ValueError):
    """The push state is not of this run, or a rule of the call is broken."""


def aggregated_generations(config: Path) -> int:
    """The generations of labels one update of this run config reads, its own included; 1 without
    search distillation."""
    try:
        found = json.loads(config.read_text(encoding="utf-8")).get("ppo", {}).get("search_distill")
        return 1 if found is None else int(found["aggregate_generations"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PruneError(
            "the run config does not say which generations the training reads"
        ) from exc


def confirmed_manifests(run_dir: Path) -> list[str]:
    """The manifest hash of every confirmed generation, from 0; empty without a push state."""
    state = run_dir.with_name(f"{run_dir.name}.push") / "state.json"
    if not state.exists():
        return []
    try:
        value = json.loads(state.read_text(encoding="utf-8"))
        run_key = layout.read_json(run_dir / layout.CONFIG)["seeds"]["run_key"]
        found = [str(entry["manifest_sha256"]) for entry in value["generations"]]
        ok = (
            value["format"] == "run-push/1"
            and value["run_key"] == run_key
            and value["confirmed_generation"] == len(found) - 1
            and all(entry["index_hash"] for entry in value["generations"])
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PruneError("the push state cannot be read") from exc
    if not ok:
        raise PruneError("the push state is not of this run")
    return found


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
    #: ``aggregated_generations`` of the run's config.
    aggregate: int = 1
    #: The next generation to prune: every one before it is done.
    next: int = 0

    def __post_init__(self) -> None:
        if self.keep < 1:
            raise PruneError("the newest generation is always kept")

    def step(self, newest: int, needed: int) -> int:
        """Prune what may go; ``needed`` and later are still read. Returns the bytes freed."""
        confirmed = confirmed_manifests(self.run_dir)
        labels = oldest_labels(newest + 1, self.aggregate)  # of the generation being made
        last = min(len(confirmed) - 1, newest - self.keep, needed - 1, labels - 1)
        freed = 0
        while self.next <= last:
            folder = layout.generation_dir(self.run_dir, self.next)
            if layout.sha256_file(folder / layout.MANIFEST) != confirmed[self.next]:
                raise PruneError("the bucket holds another archive of a generation")
            freed += prune_generation(folder)
            self.next += 1
        return freed
