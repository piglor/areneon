"""The run directory and its generation commits (ADR-010 §1).

A run directory holds the run config, the checkpoint store (``checkpoints/``,
shared with the worker) and ``generations/g<NNNNNN>/``, one directory per
completed generation. A generation is built in a ``.partial`` sibling and
becomes real by one ``os.replace`` of the directory, after every file in it is
written: the rename is the commit, so a killed run leaves either a complete
generation or a ``.partial`` that the next start deletes and replays from its
plan. Each committed generation carries ``manifest.json``, the SHA-256 of
every other file in it; resuming refuses a generation whose files differ.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import CanonicalError, jcs

from areneon_ml.loop.left_out import LeftOutError, left_out
from areneon_ml.loop.tree_hash import Known, seen

MANIFEST = "manifest.json"
CONFIG = "run-config.json"
#: The records of the games that a native engine played wrongly (``refused-games.ts`` writes them):
#: part of their generation, never pruned, and kept when an unfinished generation is discarded.
REFUSED_GAMES = "refused-games"
_GENERATION = re.compile(r"g(\d{6})")
# The bulk files the storage rule deletes from a committed generation once a run is decided:
# the training stream, the learner state's tensors and the Episodes, at the generation root or
# under ``members/<member>/`` (a population run). Everything else of a generation is kept.
_PRUNABLE = re.compile(r"(?:members/[^/]+/)?(?:stream\.jsonl|learner-\d+\.safetensors|episodes/.+)")


class RunDirError(ValueError):
    """A run directory is not in a state this build can continue."""


def generation_name(generation: int) -> str:
    return f"g{generation:06d}"


def generations_dir(run_dir: Path) -> Path:
    return run_dir / "generations"


def generation_dir(run_dir: Path, generation: int) -> Path:
    return generations_dir(run_dir) / generation_name(generation)


def partial_dir(run_dir: Path, generation: int) -> Path:
    return generations_dir(run_dir) / f".{generation_name(generation)}.partial"


def held_games_dir(run_dir: Path, generation: int) -> Path:
    """Where the refused games of a discarded try wait for the next try of that generation."""
    return generations_dir(run_dir) / f".{REFUSED_GAMES}.{generation_name(generation)}.partial"


def begin_generation(run_dir: Path, generation: int) -> Path:
    """The new directory a generation is built in, with the refused games of its earlier tries."""
    work = partial_dir(run_dir, generation)
    work.mkdir(parents=True)
    held = held_games_dir(run_dir, generation)
    if held.is_dir():
        os.replace(held, work / REFUSED_GAMES)
        sync_dir(work)
        sync_dir(generations_dir(run_dir))
    return work


def _hold_games(partial: Path, held: Path) -> None:
    """Move the refused games of an unfinished generation aside, each by one rename."""
    records = sorted((partial / REFUSED_GAMES).glob("*.json"))
    if not records:
        return
    held.mkdir(exist_ok=True)
    for path in records:
        # A name carries the hash of its content: one that is there already is the same record.
        os.replace(path, held / path.name)
    sync_dir(held)
    sync_dir(held.parent)


def write_file(path: Path, data: bytes) -> None:
    """Write ``data`` and flush it to disk, so a later rename commits finished files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` so that ``path`` holds all of it or none: temp file, fsync, rename, fsync."""
    partial = path.with_name(f".{path.name}.partial")
    write_file(partial, data)
    os.replace(partial, path)
    sync_dir(path.parent)


def write_json(path: Path, value: Mapping[str, Any] | list[Any]) -> bytes:
    data = jcs(value) + b"\n"
    write_file(path, data)
    return data


def read_json(path: Path) -> Any:
    """A canonical JSON file (JCS bytes and one newline), parsed; anything else is refused."""
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
        canonical = jcs(value)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, CanonicalError) as exc:
        raise RunDirError(f"{path.name} is not canonical JSON") from exc
    if raw != canonical + b"\n":
        raise RunDirError(f"{path.name} is not in RFC 8785 (JCS) form")
    return value


def sync_dir(path: Path) -> None:
    """Flush a directory's entries (a rename is durable only once its directory is)."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _unchanged(path: Path, root: Path, known: Known) -> str | None:
    """The hash ``known`` has for this file, if it is still the file that was hashed."""
    found = known.get(path.relative_to(root).as_posix())
    return found[1] if found is not None and found[0] == seen(path.stat()) else None


def fsync_tree(root: Path, known: Known | None = None) -> None:
    """Flush every file and every directory under ``root`` (and ``root``) to disk. A file of
    ``known`` that has not changed since was flushed when it was hashed.

    Files written by another process (the Node side) are made durable here, before their
    bytes are hashed into the manifest and before the one rename that commits them.
    """
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if known and _unchanged(path, root, known) is not None:
                continue
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for path in [*sorted(p for p in root.rglob("*") if p.is_dir()), root]:
        sync_dir(path)


def hash_tree(root: Path, known: Known | None = None) -> dict[str, str]:
    """SHA-256 of every file under ``root`` except the manifest, by relative path; a file of
    ``known`` that has not changed since is not read again."""
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != MANIFEST):
        digest = _unchanged(path, root, known) if known else None
        out[path.relative_to(root).as_posix()] = digest or sha256_file(path)
    return out


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks (a generation's stream is over a gigabyte)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def commit_generation(
    run_dir: Path, generation: int, facts: Mapping[str, Any], known: Known | None = None
) -> Path:
    """Write the manifest into the partial directory, then rename it into place.

    ``facts`` (checkpoint ids and hashes the driver recorded) go into the manifest
    beside the file hashes. ``known``: what was flushed and hashed already (``tree_hash``).
    """
    work = partial_dir(run_dir, generation)
    fsync_tree(work, known)
    files = hash_tree(work, known)
    manifest = {"schema_version": 1, "generation": generation, **facts, "files": files}
    write_json(work / MANIFEST, manifest)
    sync_dir(work)
    target = generation_dir(run_dir, generation)
    if target.exists():
        raise RunDirError(f"generation {generation} is already committed")
    os.replace(work, target)
    sync_dir(generations_dir(run_dir))
    return target


@dataclass(frozen=True)
class Committed:
    """The newest complete generation of a run directory."""

    generation: int
    path: Path
    manifest: dict[str, Any]


def prunable(name: str) -> bool:
    """Whether a generation's file (its path relative to the generation) is pruned bulk data."""
    return _PRUNABLE.fullmatch(name) is not None


def verify_generation(
    path: Path,
    generation: int,
    *,
    allow_pruned: bool = False,
    absent: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The manifest of a committed generation, once every file matches it.

    With ``allow_pruned`` (read-only evaluation of a run whose bulk data was deleted) a file the
    manifest lists may be absent if it is ``prunable``; every file present must still hash as
    committed, and a file the manifest does not list, or any other absent file, still fails.
    ``absent`` names files that may be missing, each with the hash the manifest must state for it.
    """
    manifest = read_json(path / MANIFEST)
    if not isinstance(manifest, dict) or manifest.get("generation") != generation:
        raise RunDirError(f"{path.name}: its manifest is not generation {generation}'s")
    stated, found = manifest.get("files"), hash_tree(path)
    if stated == found:
        return manifest
    if (
        isinstance(stated, dict)
        and all(stated.get(name) == digest for name, digest in found.items())
        and all(
            (allow_pruned and prunable(name)) or (absent or {}).get(name) == stated[name]
            for name in stated.keys() - found.keys()
        )
    ):
        return manifest
    raise RunDirError(f"{path.name}: its files differ from its manifest")


def verify_without_games(
    run_dir: Path, generation: int, *, allow_pruned: bool = False
) -> dict[str, Any]:
    """``verify_generation`` for a reader that needs no games: in a run rebuilt without them, the
    files that the list beside it names (``left_out``) may be missing."""
    try:
        absent = left_out(run_dir, generation).files
    except LeftOutError as exc:
        raise RunDirError(str(exc)) from exc
    path = generation_dir(run_dir, generation)
    return verify_generation(path, generation, allow_pruned=allow_pruned, absent=absent)


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """Hold ``<run_dir>/.lock`` for the whole run: a second driver on the directory fails fast.

    Two drivers would race: the second would delete the first's live ``.partial`` generation.
    The lock is an advisory ``flock`` on an open file, so the operating system releases it when
    the holder dies, however it dies. Caveats: ``fcntl`` is POSIX only; on NFS the lock needs a
    working lock service; and on WSL2 a directory under ``/mnt/c`` (DrvFs or 9p) may not honour
    ``flock`` at all, in which case two drivers would not exclude each other. Keep run
    directories on a local Linux filesystem.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunDirError(
                f"another process is running in {run_dir}: its .lock is held"
            ) from exc
        yield


def ensure_run_dirs(run_dir: Path) -> None:
    """Create ``generations/`` and ``checkpoints/`` and flush the new entries and their parents.

    A directory is durable only once its parent's entry is, so the run directory and its parent
    are flushed too.
    """
    for path in (run_dir / "generations", run_dir / "checkpoints"):
        if not path.is_dir():
            path.mkdir(parents=True)
            sync_dir(path)
    sync_dir(run_dir)
    sync_dir(run_dir.parent)


def discard_stale_checkpoint_files(run_dir: Path) -> list[str]:
    """Delete the temp files of checkpoint writes that a killed run left in ``checkpoints/``."""
    found = []
    store = run_dir / "checkpoints"
    if store.is_dir():
        for path in sorted(store.glob(".*.partial")):
            path.unlink()
            found.append(path.name)
    return found


def discard_partials(run_dir: Path) -> list[str]:
    """Delete every unfinished generation; they are replayed from the plan.

    Only the records of its refused games stay, for the next try (``begin_generation``).
    """
    found = []
    base = generations_dir(run_dir)
    if base.is_dir():
        for path in sorted(base.glob(".g*.partial")):
            name = path.name.removeprefix(".").removesuffix(".partial")
            if (number := _GENERATION.fullmatch(name)) is not None:
                _hold_games(path, held_games_dir(run_dir, int(number[1])))
            shutil.rmtree(path)
            found.append(path.name)
    return found


def latest_complete(run_dir: Path) -> Committed | None:
    """The newest committed generation, if any; the numbers must run 0..n with no gap.

    Only the newest generation's manifest is verified (every file against its hash): resuming
    needs the learner state, records and team set that live there, and an older generation
    is not read again by the loop. ``export_provenance`` verifies all of them.
    """
    base = generations_dir(run_dir)
    names = sorted(p.name for p in base.iterdir()) if base.is_dir() else []
    numbers = []
    for name in names:
        found = _GENERATION.fullmatch(name)
        if found is None or not (base / name).is_dir():
            if name.startswith(".") and name.endswith(".partial"):
                continue
            raise RunDirError(f"generations/{name} is not a generation of this run")
        numbers.append(int(found[1]))
    if not numbers:
        return None
    if numbers != list(range(len(numbers))):
        raise RunDirError(f"the committed generations are {numbers}, not 0..{len(numbers) - 1}")
    newest = numbers[-1]
    path = generation_dir(run_dir, newest)
    return Committed(newest, path, verify_without_games(run_dir, newest))
