"""Copies of the run's changing records, one per generation, for the results archive.

The event log and the JSON records in ``native/`` change as the run goes on, and an archive of a
generation must hold them as they were while it was the newest one. The results push takes them
itself while it runs beside the loop. When it did not run, or was late, only the loop can: with
``--keep-records`` it writes them to ``<run-dir>.records/<generation>/`` before it plays the next
generation, so every generation that is not the newest has its copy. The push reads the copies
and deletes those of the generations that are in the bucket.

``packages/team-dataset/src/run-archive-records.ts`` reads them, and decides by the same names
what a changing record is.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from areneon_ml.loop import layout

EVENT_LOG = "backend-events.jsonl"
_RECORD = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*\.json")
_OF_A_GENERATION = re.compile(r"g[0-9]{6}\.json")


def records_dir(run_dir: Path) -> Path:
    return run_dir.with_name(f"{run_dir.name}.records")


def changing_records(run_dir: Path) -> dict[str, bytes]:
    """The event log, up to its last whole line, and the run's records in ``native/``, by path."""
    found: dict[str, bytes] = {}
    log = run_dir / EVENT_LOG
    if log.is_file():
        data = log.read_bytes()
        found[EVENT_LOG] = data[: data.rfind(b"\n") + 1]
    for path in sorted((run_dir / "native").glob("*.json")):
        if _RECORD.fullmatch(path.name) and not _OF_A_GENERATION.fullmatch(path.name):
            found[f"native/{path.name}"] = path.read_bytes()
    return found


def _held(copy: Path) -> dict[str, bytes]:
    files = (path for path in copy.rglob("*") if path.is_file())
    return {path.relative_to(copy).as_posix(): path.read_bytes() for path in files}


def keep_records(run_dir: Path, generation: int) -> None:
    """Keep the records as they are now with ``generation``, the newest one, in place of an older
    copy. Only between two generations: nothing else changes the records then."""
    root = records_dir(run_dir)
    target = root / layout.generation_name(generation)
    records = changing_records(run_dir)
    if target.is_dir() and _held(target) == records:
        return  # the push may be reading it
    partial = root / f".{target.name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)  # a run without such records has an empty copy
    for name, data in records.items():
        layout.write_file(partial / name, data)
    layout.fsync_tree(partial)
    # A kill between these two leaves no copy; the next start makes it before it plays.
    shutil.rmtree(target, ignore_errors=True)
    partial.replace(target)
    layout.sync_dir(root)
