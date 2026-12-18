"""The teacher imitation mix: the teacher stream and its draw (ADR-010 erratum A11.3, #1367).

``ppo.imitation`` mixes a supervised term on the fixed states of a scripted teacher's
``TrainingSet`` into the Battle update. This module holds the two things the term needs that are
not the loss: reading the teacher stream (``open_teacher``, which refuses everything the erratum
lists) and the draw of one update's teacher steps (``DrawStream``, a generator of its own, so the
learner's main generator, and with it every run without the block and the Preview role's orders,
is untouched).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Protocol

import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.training import TrainingStreamError, check_stream_digest, check_stream_file

from areneon_ml.learner import teacher_cache, teacher_marker
from areneon_ml.learner.data import Collected, LearnerDataError, Step, _Collector
from areneon_ml.learner.parallel import _Piece, pack_piece, unpack_piece
from areneon_ml.model.encoder import EncodedQuery, Encoder, EncodingError
from areneon_ml.worker.view import IncrementalView

#: The purpose string of the draw's seed (A11.3).
PURPOSE = "imitation/1"

#: The largest integer JCS (RFC 8785) holds exactly, plus one.
SAFE_INTEGER = 2**53

#: A scripted teacher's policy id, ``<name>@<version>`` (the clone config's pattern); a learned
#: pair's ``policy:<hash>`` is not a teacher.
TEACHER_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*@[A-Za-z0-9._-]+$")


def check_teacher_manifest(manifest: Mapping[str, Any], expected_hash: str | None) -> str:
    """The manifest's hash after the checks that need no stream; refuses what A11.3 lists.

    ``expected_hash`` is ``ppo.imitation.training_set_hash`` (``None`` where no config is at hand:
    the import before a run's config exists). Returns the manifest's own hash.
    """
    found = sha256_hex(jcs(dict(manifest)))
    if expected_hash is not None and found != expected_hash:
        raise LearnerDataError(
            "the teacher TrainingSet's manifest does not hash to ppo.imitation.training_set_hash"
        )
    if manifest.get("data_class") != "synthetic":
        raise LearnerDataError("the teacher TrainingSet is not synthetic")
    if manifest.get("learner_ready") is not True:
        raise LearnerDataError("the teacher TrainingSet is not learner_ready")
    if "routed_behaviour_policy_id" in manifest:
        raise LearnerDataError(
            "the teacher TrainingSet has a routed_behaviour_policy_id: a native generation's set"
            " is never a teacher set (ADR-032 section 7)"
        )
    behaviour = manifest.get("behaviour_policy_id")
    if not isinstance(behaviour, str) or TEACHER_ID.match(behaviour) is None:
        raise LearnerDataError(
            "the teacher TrainingSet was not played by a scripted teacher "
            f"(<name>@<version>): {behaviour!r}"
        )
    return found


class TeacherSource(Protocol):
    """What the trainer needs of the teacher's Battle steps: how many there are and, for the
    indices an update drew, their encoded steps (held only for that update)."""

    def __len__(self) -> int: ...

    def fetch(self, indices: Sequence[int]) -> tuple[Step, ...]: ...


#: The fewest examples a fetch worker is given: below this the fork costs more than it saves.
MIN_FETCH_PER_WORKER = 128

#: A fetch with fewer workers than this is read in place.
MIN_FETCH_WORKERS = 2

#: The set a forked fetch worker reads (set before the pool starts, cleared after).
_FETCHING: list[TeacherSet] = []


class TeacherSet:
    """The teacher stream's Battle examples as a light index: their byte offsets in the stream
    file, in stream order. Nothing encoded is kept: ``fetch`` reads and encodes only the examples
    asked for, so memory is bounded by the draw (K), not by the set's size (A11.3, #1367)."""

    def __init__(
        self,
        stream: Path,
        offsets: Sequence[int],
        encoder: Encoder,
        cache_key: Mapping[str, Any] | None = None,
    ) -> None:
        self._stream = stream
        #: The key of the encoded-example cache beside the stream (``teacher_cache``); ``None``
        #: encodes every fetch from the stream, as before the cache.
        self._cache_key = None if cache_key is None else dict(cache_key)
        self._cache: teacher_cache.EncodedCache | None = None
        self._cache_tried = False
        self._build_tried = False
        self._offsets = tuple(offsets)
        self._encoder = encoder
        #: Worker processes a ``fetch`` may use (operational: the steps are the same bytes for
        #: any number, in the same order); 1 reads them here.
        self.processes = 1
        #: Steps a ``prefetch`` has brought in, by index, kept until ``drop_prefetch``.
        self._ready: dict[int, Step] = {}

    def __len__(self) -> int:
        return len(self._offsets)

    @property
    def prefetched(self) -> int:
        """How many steps a joined prefetch holds."""
        return len(self._ready)

    def prefetch(self, indices: Sequence[int]) -> PendingFetch | None:
        """Start reading and encoding ``indices`` in worker processes of their own and return at
        once; ``None`` where there is nothing to fetch or no ``fork``.

        Call it from the main thread, before the play phase, and ``join`` the result before the
        update. The workers are forked: from the second generation on the play session's reader
        thread and child pipes already exist and are inherited, so a worker only reads the
        teacher file and sends bytes back, and touches nothing else. After
        the ``join``, ``fetch`` takes these steps from memory and reads only the indices missing.
        The steps are the same bytes a ``fetch`` of the same indices gives, so a prefetch changes
        the time, never a value.
        """
        if not indices or "fork" not in multiprocessing.get_all_start_methods():
            return None
        self._open_cache()  # the workers inherit a verified cache, and never build one
        workers = max(1, min(self.processes, -(-len(indices) // MIN_FETCH_PER_WORKER)))
        bounds = [round(k * len(indices) / workers) for k in range(workers + 1)]
        pieces = [list(indices[bounds[k] : bounds[k + 1]]) for k in range(workers)]
        context = multiprocessing.get_context("fork")
        pending = PendingFetch(self, pieces)
        try:
            for piece in pieces:
                receiver, sender = context.Pipe(duplex=False)
                process = context.Process(
                    target=_prefetch_worker, args=(self, piece, sender), daemon=True
                )
                process.start()
                sender.close()  # only the worker holds the sending end: its death is an EOF here
                pending.add(process, receiver)
        except BaseException:
            pending.cancel()
            raise
        return pending

    def drop_prefetch(self) -> None:
        """Forget the prefetched steps (their memory goes back)."""
        self._ready = {}

    def fetch(self, indices: Sequence[int]) -> tuple[Step, ...]:
        """The steps of ``indices``, in that order: prefetched ones from memory, the rest read.

        The first fetch of a run (of a stream, an encoder and a code) with no cache beside the
        stream encodes every Battle example once and writes it; every later one, in this process
        or another, reads only the drawn examples from it."""
        self._ensure_cache()
        if self._ready:
            missing = list(dict.fromkeys(i for i in indices if i not in self._ready))
            found = dict(zip(missing, self._read_all(missing), strict=True)) if missing else {}
            return tuple(self._ready[i] if i in self._ready else found[i] for i in indices)
        return self._read_all(indices)

    def _open_cache(self) -> None:
        """Use the verified cache beside the stream if there is one (looked for once)."""
        if self._cache_tried or self._cache_key is None:
            return
        self._cache_tried = True
        self._cache = teacher_cache.open_cache(
            self._stream.parent, self._cache_key, len(self._offsets)
        )

    def _ensure_cache(self) -> None:
        """The cache, built from the whole stream where it is missing or not trusted. The build
        is tried once per set: where it fails (a full disk, a read-only directory) every fetch
        goes on reading only its own draw."""
        self._open_cache()
        if self._cache is not None or self._cache_key is None or self._build_tried:
            return
        self._build_tried = True
        step = MIN_FETCH_PER_WORKER * max(1, self.processes) * 8
        batches = (
            self._read_all(range(start, min(start + step, len(self._offsets))))
            for start in range(0, len(self._offsets), step)
        )
        self._cache = teacher_cache.write_cache(self._stream.parent, self._cache_key, batches)

    def _read_all(self, indices: Sequence[int]) -> tuple[Step, ...]:
        if self._cache is not None:
            return self._read(indices)
        workers = min(self.processes, len(indices) // MIN_FETCH_PER_WORKER)
        if workers < MIN_FETCH_WORKERS or "fork" not in multiprocessing.get_all_start_methods():
            return self._read(indices)
        # Contiguous pieces in the drawn order, joined in that order: the same steps as one read.
        bounds = [round(k * len(indices) / workers) for k in range(workers + 1)]
        pieces = [list(indices[bounds[k] : bounds[k + 1]]) for k in range(workers)]
        _FETCHING.append(self)
        try:
            context = multiprocessing.get_context("fork")
            # An executor, not a Pool: a worker the operating system kills raises here.
            with ProcessPoolExecutor(workers, mp_context=context) as pool:
                blobs = list(pool.map(_fetch_piece, pieces))
        except BrokenProcessPool as exc:
            raise LearnerDataError("a teacher fetch worker died before it finished") from exc
        finally:
            _FETCHING.clear()
        return tuple(step for blob in blobs for step in _steps_of(unpack_piece(blob)))

    def _read(self, indices: Sequence[int]) -> tuple[Step, ...]:
        if self._cache is not None:
            return self._cache.read(indices)
        out = []
        with self._stream.open("rb") as handle:
            for i in indices:
                handle.seek(self._offsets[i])
                example = json.loads(handle.readline())
                if example["observation"]["kind"] != "battle":  # offsets are Battle starts only
                    raise LearnerDataError(
                        f"teacher example {i} (offset {self._offsets[i]}) is not a Battle example"
                    )
                chosen = [c["choice"] for c in example["candidates"]].index(example["choice"])
                out.append(Step(_encode(self._encoder, example), chosen))
        return tuple(out)


class PendingFetch:
    """A ``TeacherSet.prefetch`` in flight: forked workers, each sending its piece's steps as one
    byte blob; this object starts no thread. ``join`` collects the pieces into the set;
    ``cancel`` stops and reaps the workers (safe at any time, and a no-op once they are gone)."""

    def __init__(self, owner: TeacherSet, pieces: list[list[int]]) -> None:
        self._owner = owner
        self._pieces = pieces
        self.processes: list[BaseProcess] = []
        self._receivers: list[Connection] = []

    def add(self, process: BaseProcess, receiver: Connection) -> None:
        self.processes.append(process)
        self._receivers.append(receiver)

    def join(self) -> None:
        """Wait for every piece and hand the steps to the set; the workers are reaped either way."""
        try:
            blobs = []
            for receiver in self._receivers:
                try:
                    status = receiver.recv_bytes()
                    if status != _OK:
                        name = status[len(_FAILED) :].decode("ascii", "replace")
                        raise LearnerDataError(f"a teacher fetch worker failed with {name}")
                    blobs.append(receiver.recv_bytes())
                except (EOFError, OSError) as exc:
                    raise LearnerDataError(
                        "a teacher fetch worker died before it finished"
                    ) from exc
            for piece, blob in zip(self._pieces, blobs, strict=True):
                steps = _steps_of(unpack_piece(blob))
                self._owner._ready.update(zip(piece, steps, strict=True))
        finally:
            self.cancel()

    def cancel(self) -> None:
        """Stop the workers that still run and reap every one."""
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join()
        for receiver in self._receivers:
            receiver.close()


_KEY = ("teacher", "battle")
#: A prefetch worker sends ``_OK`` then its blob, or ``_FAILED`` and its exception's class name.
_OK = b"ok"
_FAILED = b"failed:"


def _blob(steps: list[Step]) -> bytes:
    return pack_piece(_Piece(Collected(["teacher"], {"teacher": 0.0}, {_KEY: steps}), set(), set()))


def _fetch_piece(indices: list[int]) -> bytes:
    """One worker's share of a fetch, as the loader's byte blob (a tensor sent as an object costs
    a file descriptor each; see ``parallel._run_piece``)."""
    torch.set_num_threads(1)
    return _blob(list(_FETCHING[0]._read(indices)))


def _prefetch_worker(source: TeacherSet, indices: list[int], sender: Connection) -> None:
    """One prefetch worker: its piece's steps to the parent as one blob. It gets example indices
    and the set's own file and encoder, nothing else."""
    torch.set_num_threads(1)
    try:
        blob = _blob(list(source._read(indices)))
    except Exception as exc:  # the parent names the class in its own error; no message crosses
        sender.send_bytes(_FAILED + type(exc).__name__.encode("ascii", "replace"))
        sender.close()
        return
    sender.send_bytes(_OK)
    sender.send_bytes(blob)
    sender.close()


def _steps_of(piece: _Piece) -> list[Step]:
    return piece.collected.steps[_KEY]


def _encode(encoder: Encoder, example: dict[str, Any]) -> EncodedQuery:
    """One example's tensors, equal to what the incremental reader gives it inside its Episode
    (the encoder session's documented property: it restarts on a log that does not extend)."""
    return encoder.session().encode(
        IncrementalView().encoder_input(
            {
                "observation": example["observation"],
                "candidates": example["candidates"],
                **{k: example[k] for k in ("candidate_features", "opponent_sheet") if k in example},
            }
        )
    )


def _full_pass(
    stream: Path, manifest: Mapping[str, Any], encoders: dict[str, Encoder]
) -> list[int]:
    """The check and the encode of every example, and the byte offsets of the Battle examples."""
    try:
        check_stream_file(stream, dict(manifest), False)
    except TrainingStreamError as exc:
        raise LearnerDataError(str(exc)) from exc
    collector = _Collector(encoders)
    offsets: list[int] = []
    position = 0
    try:
        with stream.open("rb") as handle:
            for raw in handle:
                example = json.loads(raw)
                if example["observation"]["kind"] == "battle":
                    offsets.append(position)
                collector.add(example)
                collector.steps.clear()  # encoded to check it, kept for nobody
                position += len(raw)
    except EncodingError as exc:
        raise LearnerDataError(f"the teacher TrainingSet does not encode: {exc}") from exc
    return offsets


def _size(stream: Path) -> int | None:
    """The stream's size, or ``None`` where it cannot be read (it is gone: no marker is written
    for a file that is not there, and the pass already returned what it found)."""
    try:
        return stream.stat().st_size
    except OSError:
        return None


def _marker_key(
    stream: Path, manifest: Mapping[str, Any], found: str, encoders: dict[str, Encoder]
) -> dict[str, Any] | None:
    """The key of the stream's marker, or ``None`` where there can be none (a manifest or a stream
    the full pass refuses with its own message)."""
    digest = manifest.get("stream_sha256")
    if not isinstance(digest, str):
        return None
    size = _size(stream)
    if size is None:
        return None
    return teacher_marker.marker_key(
        training_set_hash=found, stream_sha256=digest, stream_bytes=size, encoders=encoders
    )


def _digest_holds(stream: Path, manifest: Mapping[str, Any]) -> bool:
    """The file-level checks of the full pass (the manifest, the digest, the last newline and the
    line count): the one read of the whole stream a marker keeps. Whatever is wrong with the
    stream is the full pass's to refuse, in its own words."""
    try:
        check_stream_digest(stream, dict(manifest), private_pool=False)
    except (ValueError, OSError):  # TrainingStreamError and ContractError are ValueErrors
        return False
    return True


def open_teacher(
    stream: Path,
    manifest: Mapping[str, Any],
    expected_hash: str,
    encoders: dict[str, Encoder],
) -> TeacherSet:
    """The teacher's Battle examples as a ``TeacherSet``, after every refusal of A11.3.

    The manifest checks and ``check_stream_file`` (digest, line count, every line) run once here,
    and every example, Previews included, is encoded once and dropped at once so a stream the
    run's encoder refuses fails at the first update (a ``LearnerDataError``, the encoder's own
    message wrapped). Only the Battle examples' byte offsets are kept.

    That full pass is minutes for a large stream and a queue starts a driver process per
    generation, so a pass that succeeded leaves a marker beside the stream
    (``teacher_marker``, #1501). A later call with a marker for the same key keeps only the
    digest check: the stream is read once and hashed, and the offsets come from the marker. A
    marker that does not match, or a stream that fails the digest, takes the full pass, with its
    refusals and messages, and a pass that succeeds writes the marker again.
    """
    found = check_teacher_manifest(manifest, expected_hash)
    if "search_labels" in manifest:
        raise LearnerDataError("the teacher TrainingSet must not carry search_labels")
    key = _marker_key(stream, manifest, found, encoders)
    if key is not None:
        offsets = teacher_marker.read_marker(stream.parent, key)
        if offsets is not None and _digest_holds(stream, manifest):
            return TeacherSet(stream, offsets, encoders["battle"], key)
    offsets = _full_pass(stream, manifest, encoders)
    if key is not None and _size(stream) == key["stream_bytes"]:
        teacher_marker.write_marker(stream.parent, key, offsets)
    return TeacherSet(stream, offsets, encoders["battle"], key)


class DrawStream:
    """A generator for one update's teacher draw, seeded from the learner seed, the update index
    and the purpose (the first 8 bytes of SHA-256 over their JCS bytes).

    A population member's learner seed is a ``population-seed/1`` draw up to 2^63, beyond the
    integers JCS can hold; such a seed enters the preimage as its decimal string (a seed within
    the safe range, every single run's, keeps the integer and so its bytes)."""

    def __init__(self, learner_seed: int, update: int) -> None:
        seed: int | str = learner_seed if learner_seed < SAFE_INTEGER else str(learner_seed)
        digest = hashlib.sha256(jcs({"purpose": PURPOSE, "seed": seed, "update": update})).digest()
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int.from_bytes(digest[:8], "big") % 2**63)

    def draw(self, size: int, count: int) -> list[int]:
        """``count`` of ``size`` indices without replacement, in drawn order."""
        return torch.randperm(size, generator=self.generator).tolist()[:count]

    def shuffle(self, items: list[int]) -> list[int]:
        """``items`` in a new order (one epoch's shuffle), from this stream."""
        order = torch.randperm(len(items), generator=self.generator).tolist()
        return [items[i] for i in order]
