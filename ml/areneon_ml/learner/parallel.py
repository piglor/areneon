"""Check and encode a stream file in worker processes, in order (#1069, #964).

The load phase checks every line against its contract and encodes it, one process, one core. A
stream lists an Episode's examples together, so it can be cut between Episodes into pieces that
need nothing from each other: each worker checks and encodes one piece (``StreamChecker`` with the
piece's own line numbers, ``_Collector`` for the steps) and the pieces are put back together in
file order. The result is the serial one, tensor for tensor: the encoder is a pure function of its
line and the Episode's earlier lines, which are in the same piece, and the workers run torch on
one thread.

What the serial path refuses, this refuses, with the same exception, in the same order of
precedence: the manifest, the file's digest, last newline and line count (read first, here too),
then the first line that breaks the contract, then the rules over the whole stream, then the first
line the encoder or the collector refuses. A worker that meets a contract error stops at it; one
that meets an encoder error keeps checking its piece (a later contract error outranks it) and
encodes nothing more. Workers are forked, so they share the encoders and the manifest without
copying them; a platform without ``fork`` reads the stream in one process.
"""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import importlib
import json
import math
import multiprocessing
import os
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.training import (
    StreamChecker,
    TrainingStreamError,
    check_stream_digest,
    stream_split_points,
)

from areneon_ml import stopwatch
from areneon_ml.learner.aux_moves import AuxTarget
from areneon_ml.learner.aux_opponent import OppLabels
from areneon_ml.learner.data import Collected, LearnerDataError, Step, Trajectory, _Collector
from areneon_ml.learner.situation import Groups
from areneon_ml.model.encoder import EncodedQuery, Encoder

#: Pieces per worker: more pieces than workers keep them all busy when Episodes differ in size.
PIECES_PER_WORKER = 4
#: The fewest workers and pieces for which a parallel read is worth its start-up.
MIN_WORKERS = 2
MIN_POINTS = 3  # a piece needs two points
#: Never cut a stream into pieces smaller than this many bytes.
MIN_PIECE_BYTES = 1 << 20


#: What one worker adds to the driver's memory, in MB, for sizing: the largest resident set of a
#: worker measured on a 1.2 GB stream was 286 MB, of which the part shared with the driver by
#: fork is not new. Deliberately above what was measured.
WORKER_MB = 400


def fit_processes(requested: int, memory_mb: int | None) -> int:
    """``requested`` workers, or fewer if ``WORKER_MB`` each does not fit in ``memory_mb``."""
    if memory_mb is None:
        return requested
    return max(1, min(requested, memory_mb // WORKER_MB))


#: Load workers with ``--load-processes auto``: one per this many usable cores (the rest stay for
#: whatever else runs beside the load phase, such as game processes), and never more than
#: ``MAX_AUTO_WORKERS`` (measured on a 28-core machine: 6 workers 23 s, 12 workers 16 s).
CORES_PER_WORKER = 2
MAX_AUTO_WORKERS = 16
#: Memory kept free of the default workers, in MB: what is available above this is shared out at
#: ``WORKER_MB`` a worker.
AUTO_RESERVE_MB = 2048


def usable_cores() -> int:
    """The cores this process may run on (its affinity set where the system reports one)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def available_memory_mb() -> int | None:
    """``MemAvailable`` in MB from ``/proc/meminfo``, or None where it cannot be read."""
    try:
        with Path("/proc/meminfo").open(encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def auto_processes(cores: int | None = None, available_mb: int | None = None) -> int:
    """The load workers ``auto`` picks for a machine as of this moment: cores, then free memory.

    ``cores // CORES_PER_WORKER`` workers (at most ``MAX_AUTO_WORKERS``), fewer if ``WORKER_MB``
    each does not fit in what is available above ``AUTO_RESERVE_MB`` (unknown memory caps
    nothing; the figures are estimates, not a guarantee). Operational only: the trajectories are
    the same for any number of workers.
    """
    cores = usable_cores() if cores is None else cores
    memory = available_memory_mb() if available_mb is None else available_mb
    wanted = max(1, min(cores // CORES_PER_WORKER, MAX_AUTO_WORKERS))
    return fit_processes(wanted, None if memory is None else max(0, memory - AUTO_RESERVE_MB))


def load_workers(requested: int, auto: bool, memory_mb: int | None) -> int:
    """The workers for one load phase, decided now: ``requested``, or, with ``auto``, what the
    machine can spare at this moment (``auto_processes``). ``memory_mb`` caps either one."""
    return fit_processes(auto_processes() if auto else requested, memory_mb)


@dataclass
class _Piece:
    """What one worker saw of its piece of the stream."""

    collected: Collected
    seen: set[str]
    classes: set[str]
    #: The first contract error: its message (the first of the stream wins).
    contract_error: str | None = None
    #: The first error of the encoder or the collector: its class (module and name) and message.
    encode_error: tuple[str, str] | None = None
    #: The stop-watch totals of the piece (``stopwatch.take``), empty unless the profile is on.
    timings: dict[str, dict[str, int]] = field(default_factory=dict)


# What the workers inherit by fork; set before the pool starts, cleared after.
_SHARED: dict[str, Any] = {}


def _run_piece(piece: tuple[int, int, int]) -> bytes:
    """``_check_piece`` as bytes (``pack_piece``).

    ``multiprocessing`` would send a tensor through shared memory, one file descriptor per
    storage (``torch.multiprocessing`` registers that), and thousands of small tensors make that
    slower than the encoding itself; one blob of bytes is one read.
    """
    return pack_piece(_check_piece(piece))


def _check_piece(piece: tuple[int, int, int]) -> _Piece:
    """Check and encode the lines in bytes ``[start, end)``, the first being line ``first``."""
    stopwatch.reset()  # a forked worker starts from nothing; the parent absorbs what it took
    result = _check_lines(piece)
    result.timings = stopwatch.take()
    return result


def _check_lines(piece: tuple[int, int, int]) -> _Piece:
    start, end, first = piece
    torch.set_num_threads(1)
    with Path(_SHARED["path"]).open("rb") as handle:
        handle.seek(start)
        data = handle.read(end - start)
    return check_bytes(
        data,
        first,
        StreamChecker(_SHARED["manifest"], _SHARED.get("private_pool", False)),
        _Collector(
            _SHARED["encoders"],
            _SHARED.get("shaping", False),
            _SHARED.get("aux_moves", False),
            _SHARED.get("groups"),
            _SHARED.get("aux_opponent", ()),
        ),
    )


def check_bytes(data: bytes, first: int, checker: StreamChecker, collector: _Collector) -> _Piece:
    """Check and encode whole stream lines, the first being line ``first`` of the stream."""
    result = _Piece(collector.collected(), checker.seen, checker.classes)
    for number, raw_line in enumerate(data.split(b"\n")[:-1], start=first):
        try:
            text = raw_line.decode("utf-8") + "\n"
        except UnicodeDecodeError:
            result.contract_error = "the stream is not UTF-8"
            return result
        mark = stopwatch.begin()
        try:
            raw, _ = checker.line(number, text)
        except TrainingStreamError as error:
            result.contract_error = str(error)
            return result
        stopwatch.end("validate", mark)
        if result.encode_error is None:
            try:
                collector.add(raw)
            except Exception as error:  # re-raised by the caller, in line order
                kind = type(error)
                result.encode_error = (f"{kind.__module__}.{kind.__qualname__}", str(error))
    if result.encode_error is None:
        # The move-reveal labels need the whole Episode (the dicts are shared: made in place).
        collector.finish()
    return result


_DTYPES = {"int64": torch.int64, "float32": torch.float32}
_ALIGN = 8
_FIELDS = tuple(f.name for f in dataclasses.fields(EncodedQuery))


class _Columns:
    """The tensors of a piece's steps, one block for each field: the rows of every step's tensor,
    one step after the other. A field has another block for each width or number type it comes in.
    So the reader makes a few large tensors and cuts all the small ones out of them at once."""

    def __init__(self) -> None:
        self._at: dict[tuple[str, torch.dtype, torch.Size], int] = {}
        self._parts: list[list[torch.Tensor]] = []
        self._heads: list[dict[str, Any]] = []
        self._kinds: dict[tuple[tuple[str, int], ...], int] = {}

    def add(self, query: EncodedQuery) -> list[Any]:
        """Take a query's tensors: which blocks they are in, and its other fields."""
        blocks, others = [], {}
        for name in _FIELDS:
            value = getattr(query, name)
            if isinstance(value, torch.Tensor):
                blocks.append((name, self._add(name, value)))
            else:
                others[name] = value
        return [self._kinds.setdefault(tuple(blocks), len(self._kinds)), others]

    def _add(self, name: str, value: torch.Tensor) -> int:
        dtype = str(value.dtype).removeprefix("torch.")
        if dtype not in _DTYPES:
            raise LearnerDataError(f"a worker cannot send a {dtype} tensor")
        if value.dim() == 0:
            raise LearnerDataError("a worker cannot send a tensor without rows")
        key = (name, value.dtype, value.shape[1:])
        if key not in self._at:
            self._at[key] = len(self._parts)
            self._parts.append([])
            self._heads.append({"t": dtype, "width": list(value.shape[1:]), "rows": []})
        at = self._at[key]
        self._parts[at].append(value)
        self._heads[at]["rows"].append(value.shape[0])
        return at

    def packed(self) -> tuple[dict[str, Any], list[bytes]]:
        """The header's part, and the blocks' bytes, each block at a multiple of ``_ALIGN``."""
        chunks = []
        for parts in self._parts:
            block = torch.cat([part.detach().cpu() for part in parts]).contiguous()
            data = ctypes.string_at(block.data_ptr(), block.numel() * block.element_size())
            chunks.append(data + bytes(-len(data) % _ALIGN))
        return {"blocks": self._heads, "kinds": list(self._kinds)}, chunks


def _queries(coded: dict[str, Any], data: memoryview) -> Callable[[list[Any]], EncodedQuery]:
    """What makes the query of each step again from its entry (``_Columns.add``). The entries are to
    be given in the order they were made in: each takes the next rows of its blocks."""
    at = 0
    cut: list[Callable[[], torch.Tensor]] = []
    for head in coded["blocks"]:
        dtype, rows = _DTYPES[head["t"]], head["rows"]
        shape = (sum(rows), *head["width"])
        size = math.prod(shape) * dtype.itemsize
        block = (
            torch.frombuffer(data[at : at + size], dtype=dtype).reshape(shape)
            if size
            else torch.empty(shape, dtype=dtype)
        )
        cut.append(iter(torch.split(block, rows)).__next__)
        at += size + -size % _ALIGN
    kinds = [[(name, cut[block]) for name, block in kind] for kind in coded["kinds"]]

    def query(entry: list[Any]) -> EncodedQuery:
        kind, others = entry
        return EncodedQuery(**others, **{name: take() for name, take in kinds[kind]})

    return query


def pack_piece(piece: _Piece) -> bytes:
    """A piece as one blob: an 8-byte header length, a JSON header, the tensors' bytes.

    Neither pickle nor numpy (a guard bans both in this package): the header names every Episode,
    step and field, the tensors are raw little-endian bytes, one block for each field
    (``_Columns``).
    """
    if sys.byteorder != "little":
        raise LearnerDataError("the loader's workers send little-endian bytes; this machine is not")
    columns = _Columns()
    steps = []
    for (episode, role), items in piece.collected.steps.items():
        coded = []
        for step in items:
            # potential_d and the Threatened flag (None, 0 or 1) travel as entries 3 and 4, the
            # move-reveal targets (ppo.aux_moves; None or [row, known, next] lists) as entry 5 and
            # their masked count as entry 6, the situation group (clone.situation_weights) as entry
            # 7, the streak step's per-candidate stall flags (None or 0/1 list) as entry 8 and the
            # count of request slots no roster entry names as entry 9 and the opponent-head targets
            # (ppo.aux_opponent; None or [action, item, ability, masked]) as entry 10.
            coded.append(
                [
                    step.chosen,
                    columns.add(step.query),
                    step.potential_d,
                    None if step.threatened is None else int(step.threatened),
                    None
                    if step.aux is None
                    else [[t.row, list(t.known), list(t.next)] for t in step.aux],
                    step.aux_masked,
                    step.group,
                    None if step.stall is None else [int(flag) for flag in step.stall],
                    step.unmatched,
                    None
                    if step.opp is None
                    else [
                        [list(pair) for pair in step.opp.action],
                        [list(pair) for pair in step.opp.item],
                        [list(pair) for pair in step.opp.ability],
                        list(step.opp.masked),
                    ],
                ]
            )
        steps.append([episode, role, coded])
    tensors, chunks = columns.packed()
    header = json.dumps(
        {
            "order": piece.collected.order,
            "scores": piece.collected.scores,
            "steps": steps,
            "tensors": tensors,
            "seen": sorted(piece.seen),
            "classes": sorted(piece.classes),
            "contract_error": piece.contract_error,
            "encode_error": piece.encode_error,
            "timings": piece.timings,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return len(header).to_bytes(8, "little") + header + b"".join(chunks)


@contextmanager
def _no_collections() -> Iterator[None]:
    """Keep the garbage collector from starting. Unpacking makes very many small objects and leaves
    no cycle behind, and every collection on the way would go through them in vain."""
    collects = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if collects:
            gc.enable()


@_no_collections()
def unpack_piece(blob: bytes | memoryview) -> _Piece:
    """The piece ``pack_piece`` made; its tensors equal the sent ones bit for bit. Those of a
    ``memoryview`` are not copied: they are the memory it shows, and keep it alive."""
    length = int.from_bytes(blob[:8], "little")
    header = json.loads(bytes(blob[8 : 8 + length]))
    data = memoryview(blob)[8 + length :]
    query = _queries(
        header["tensors"], data if isinstance(blob, memoryview) else memoryview(bytearray(data))
    )

    steps: dict[tuple[str, str], list[Step]] = {}
    for episode, role, coded in header["steps"]:
        steps[(episode, role)] = [
            Step(
                query(entry),
                chosen,
                potential,
                None if threatened is None else bool(threatened),
                None
                if aux is None
                else tuple(AuxTarget(row, tuple(known), tuple(nxt)) for row, known, nxt in aux),
                masked,
                group,
                None if stall is None else tuple(bool(flag) for flag in stall),
                unmatched,
                opp=_opp(opponent),
            )
            for (
                chosen,
                entry,
                potential,
                threatened,
                aux,
                masked,
                group,
                stall,
                unmatched,
                opponent,
            ) in coded
        ]
    return _Piece(
        Collected(header["order"], header["scores"], steps),
        set(header["seen"]),
        set(header["classes"]),
        header["contract_error"],
        None if header["encode_error"] is None else tuple(header["encode_error"]),
        header["timings"],
    )


def _opp(coded: list[Any] | None) -> OppLabels | None:
    """The opponent-head targets ``pack_piece`` made (``None`` without the option)."""
    if coded is None:
        return None
    action, item, ability, masked = coded
    return OppLabels(
        tuple((r, label) for r, label in action),
        tuple((r, label) for r, label in item),
        tuple((r, label) for r, label in ability),
        (masked[0], masked[1], masked[2]),
    )


def _raised(kind: str, message: str) -> Exception:
    """The exception a worker met, as its own class when that class is ours and says the same."""
    module, _, name = kind.rpartition(".")
    if module.startswith("areneon_ml.") or module == "builtins":
        try:
            found = getattr(importlib.import_module(module), name)
            if isinstance(found, type) and issubclass(found, Exception):
                error: Exception = found(message)
                if str(error) == message:
                    return error
        except Exception:  # an odd class or constructor: reported by message below
            pass
    return LearnerDataError(message)


def parallel_trajectories(  # noqa: PLR0913
    path: Path,
    manifest: dict[str, Any],
    encoders: dict[str, Encoder],
    processes: int,
    *,
    private_pool: bool = False,
    shaping: bool = False,
    aux_moves: bool = False,
    groups: Groups | None = None,
    aux_opponent: tuple[str, ...] = (),
) -> list[Trajectory] | None:
    """The trajectories of a stream file read by ``processes`` workers; None if it cannot be cut.

    None (nothing checked or read) means "read it yourself": no ``fork`` here, or too few pieces.
    """
    if "fork" not in multiprocessing.get_all_start_methods():
        return None
    workers = min(processes, os.cpu_count() or 1)
    points = stream_split_points(path, workers * PIECES_PER_WORKER)
    points = _coarsen(points)
    if workers < MIN_WORKERS or len(points) < MIN_POINTS:
        return None
    mark = stopwatch.begin()
    try:
        marks = check_stream_digest(path, manifest, points[:-1], private_pool)
    except TrainingStreamError as exc:
        raise LearnerDataError(str(exc)) from exc
    stopwatch.end("validate", mark)
    pieces = [(points[i], points[i + 1], marks[i] + 1) for i in range(len(points) - 1)]
    results = run_pieces(
        pieces,
        workers,
        manifest=manifest,
        encoders=encoders,
        path=str(path),
        private_pool=private_pool,
        shaping=shaping,
        aux_moves=aux_moves,
        groups=groups,
        aux_opponent=aux_opponent,
    )
    return join_pieces(results, manifest, private_pool)


def run_pieces(pieces: list[tuple[int, int, int]], workers: int, **shared: Any) -> list[_Piece]:
    """The pieces ``(start, end, first line)`` of a stream file, checked and encoded by workers.

    ``shared`` is what the workers inherit by fork: the stream's ``path``, its ``manifest``, the
    ``encoders`` and the options of ``parallel_trajectories``.
    """
    _SHARED.update(shared)
    try:
        context = multiprocessing.get_context("fork")
        # An executor, not a Pool: a worker the operating system kills (the out-of-memory
        # killer) raises BrokenProcessPool here, where a Pool would wait for it forever.
        with ProcessPoolExecutor(min(workers, len(pieces)), mp_context=context) as pool:
            return [unpack_piece(data) for data in pool.map(_run_piece, pieces)]
    except BrokenProcessPool as exc:
        raise LearnerDataError("a load worker died before it finished its piece") from exc
    finally:
        _SHARED.clear()


def _coarsen(points: list[int]) -> list[int]:
    """Drop cut points that would leave a piece under ``MIN_PIECE_BYTES``."""
    kept = [points[0]]
    for point in points[1:-1]:
        if point - kept[-1] >= MIN_PIECE_BYTES and points[-1] - point >= MIN_PIECE_BYTES:
            kept.append(point)
    kept.append(points[-1])
    return kept


def join_pieces(
    results: list[_Piece], manifest: dict[str, Any], private_pool: bool = False
) -> list[Trajectory] | None:
    """Put the pieces back together the way one pass over the whole stream would have."""
    for piece in results:
        stopwatch.absorb(piece.timings)
    check_pieces(results, manifest, private_pool)
    return merge_pieces(results)


def check_pieces(
    results: list[_Piece], manifest: dict[str, Any], private_pool: bool = False
) -> None:
    """Refuse what the whole stream's check refuses: a piece's own error, or the pieces together
    against the ``manifest``. Merged pieces can still be checked."""
    for piece in results:
        if piece.contract_error is not None:
            raise LearnerDataError(piece.contract_error)
    whole = StreamChecker(manifest, private_pool)
    for piece in results:
        whole.seen |= piece.seen
        whole.classes |= piece.classes
    try:
        whole.finish()
    except TrainingStreamError as exc:
        raise LearnerDataError(str(exc)) from exc


def merge_pieces(results: list[_Piece]) -> list[Trajectory] | None:
    """The trajectories of the pieces in their order; None if two of them share an Episode."""
    joined = results[0].collected
    for piece in results[1:]:
        if not joined.absorb(piece.collected):
            return None  # an Episode in two pieces: the stream does not list its Episodes together
    for piece in results:
        if piece.encode_error is not None:
            raise _raised(*piece.encode_error)
    return joined.trajectories()
