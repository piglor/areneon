"""The teacher stream's encoded Battle examples, made once and kept beside the stream.

``TeacherSet.fetch`` reads, parses and encodes the drawn teacher examples at every update, and a
queue starts a new process per generation, so the same examples were encoded again and again. The
first fetch that finds no cache encodes every Battle example once and writes them here; every later
process reads only the examples it draws, as the bytes the loader's workers already exchange
(``parallel.pack_piece``, tensors bit for bit). The draw (which examples, in which order) is not
touched: the cache changes the time a fetch takes, never a value it returns.

The file is ``encoded-<SHA-256 of the key>.bin``: one blob per example, then a sealed footer (the
key, each blob's place, the SHA-256 of the blobs) and the footer's length. The key is the marker's
(``teacher_marker.marker_key``: the teacher manifest and stream digest, the stream's size, each
role's encoder version and engine-data hash, the code identity and the libraries' versions). A file
is used only when the footer seals, holds this key and describes exactly the blobs, and the blobs
hash to the footer's digest; anything else is not used and the caller builds it again. It is
written atomically (a temporary file, fsync, rename, fsync of the directory) and is never
committed: it lives with the stream in the run directory.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
from array import array
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.learner.data import Collected, Step
from areneon_ml.learner.parallel import _Piece, pack_piece, unpack_piece

#: The cache's format; another value is a file this code does not know.
FORMAT = "teacher-encoded/1"
PREFIX = "encoded-"
SUFFIX = ".bin"

#: The largest footer read (an example's place is under 40 bytes).
MAX_FOOTER_BYTES = 256 * 1024 * 1024

#: A temporary file of ours older than this is the remains of a killed writer.
STALE_PARTIAL_SECONDS = 24 * 3600

_READ_CHUNK = 8 * 1024 * 1024


def cache_path(directory: Path, key: Mapping[str, Any]) -> Path:
    return directory / f"{PREFIX}{sha256_hex(jcs(dict(key)))}{SUFFIX}"


def _sealed(body: dict[str, Any]) -> dict[str, Any]:
    return {**body, "sha256": sha256_hex(jcs(body))}


def _places_fit(places: object, count: int, body_bytes: int) -> bool:
    """Whether ``places`` are ``count`` consecutive, non-empty extents that tile the body."""
    if not isinstance(places, list) or len(places) != count:
        return False
    at = 0
    for place in places:
        if (
            not isinstance(place, list)
            or len(place) != 2  # noqa: PLR2004
            or type(place[0]) is not int
            or type(place[1]) is not int
            or place[0] != at
            or place[1] <= 0
        ):
            return False
        at += place[1]
    return at == body_bytes


def _hash_body(path: Path, body_bytes: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        left = body_bytes
        while left:
            chunk = handle.read(min(_READ_CHUNK, left))
            if not chunk:
                break
            digest.update(chunk)
            left -= len(chunk)
    return digest.hexdigest()


def one_blob(step: Step) -> bytes:
    """One example as the loader's byte blob."""
    collected = Collected(["teacher"], {"teacher": 0.0}, {("teacher", "battle"): [step]})
    return pack_piece(_Piece(collected, set(), set()))


class EncodedCache:
    """A verified cache file: ``read`` gives the steps of the indices asked for, in that order."""

    def __init__(self, path: Path, places: list[list[int]]) -> None:
        self.path = path
        # Two flat arrays, not a list of [at, size] lists: the cache holds one place per teacher
        # example (hundreds of thousands), and every small list is an object the garbage collector
        # tracks, so a full collection during a fetch would rescan them all.
        self._at = array("q", (at for at, _ in places))
        self._size = array("q", (size for _, size in places))

    def __len__(self) -> int:
        return len(self._at)

    def read(self, indices: Sequence[int]) -> tuple[Step, ...]:
        out = []
        with self.path.open("rb") as handle:
            for i in indices:
                handle.seek(self._at[i])
                blob = handle.read(self._size[i])
                out.append(unpack_piece(blob).collected.steps[("teacher", "battle")][0])
        return tuple(out)


def open_cache(directory: Path, key: Mapping[str, Any], count: int) -> EncodedCache | None:
    """The verified cache for ``key`` holding ``count`` examples, or ``None`` where there is none
    this code can trust (absent, unreadable, damaged, truncated, another format, key or count, or
    blobs that do not hash to the footer's digest)."""
    path = cache_path(directory, key)
    try:
        total = path.stat().st_size
        with path.open("rb") as handle:
            if total < 8:  # noqa: PLR2004
                return None
            handle.seek(total - 8)
            length = int.from_bytes(handle.read(8), "little")
            if length > MAX_FOOTER_BYTES or length + 8 > total:
                return None
            handle.seek(total - 8 - length)
            found = json.loads(handle.read(length))
        body_bytes = total - 8 - length
        if not isinstance(found, dict) or set(found) != {
            "body_bytes",
            "body_sha256",
            "format",
            "key",
            "places",
            "sha256",
        }:
            return None
        body = {n: found[n] for n in found if n != "sha256"}
        if (
            body["format"] != FORMAT
            or body["key"] != dict(key)
            or found["sha256"] != sha256_hex(jcs(body))
            or body["body_bytes"] != body_bytes
            or not _places_fit(body["places"], count, body_bytes)
            or _hash_body(path, body_bytes) != body["body_sha256"]
        ):
            return None
    except (OSError, ValueError, RecursionError):
        return None
    places: list[list[int]] = body["places"]
    return EncodedCache(path, places)


def _prune_partials(directory: Path) -> None:
    limit = time.time() - STALE_PARTIAL_SECONDS
    with contextlib.suppress(OSError):
        for path in directory.glob(f".{PREFIX}*.partial"):
            with contextlib.suppress(OSError):
                if path.stat().st_mtime < limit:
                    os.unlink(path)


def _remove_other_caches(directory: Path, keep: Path) -> None:
    """Delete the caches of other keys (older code identities, other encoders): each is as large
    as the whole encoded stream and is never read again."""
    with contextlib.suppress(OSError):
        for path in directory.glob(f"{PREFIX}*{SUFFIX}"):
            if path != keep:
                with contextlib.suppress(OSError):
                    os.unlink(path)


def write_cache(
    directory: Path, key: Mapping[str, Any], batches: Iterable[Sequence[Step]]
) -> EncodedCache | None:
    """Write the cache for ``key`` from ``batches`` of steps in stream order, atomically, and
    return it; ``None`` (nothing written) where the directory cannot take it, which never fails a
    run."""
    _prune_partials(directory)
    target = cache_path(directory, key)
    partial: str | None = None
    try:
        descriptor, partial = tempfile.mkstemp(
            dir=directory, prefix=f".{PREFIX}", suffix=".partial"
        )
        digest = hashlib.sha256()
        places: list[list[int]] = []
        at = 0
        with os.fdopen(descriptor, "wb") as handle:
            for batch in batches:
                for step in batch:
                    blob = one_blob(step)
                    handle.write(blob)
                    digest.update(blob)
                    places.append([at, len(blob)])
                    at += len(blob)
            footer = jcs(
                _sealed(
                    {
                        "body_bytes": at,
                        "body_sha256": digest.hexdigest(),
                        "format": FORMAT,
                        "key": dict(key),
                        "places": places,
                    }
                )
            )
            handle.write(footer + len(footer).to_bytes(8, "little"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
        partial = None
        _remove_other_caches(directory, target)
        flush = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(flush)
        finally:
            os.close(flush)
    except OSError:
        if partial is not None:
            with contextlib.suppress(OSError):
                os.unlink(partial)
        return None
    return EncodedCache(target, places)
