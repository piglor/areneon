"""Encode finished Episodes while others are still played, so the load phase finds them ready.

A generation's stream is written when its last game has been checked, but the play side leaves
each finished Episode's lines as they will stand in the stream long before that. The workers here
take those (from any ``Source``: a directory the local play side writes, or games that arrive from
elsewhere), check and encode them as the loader does and keep the result in memory. When the
stream is there, ``trajectories`` uses an early result only if it was made from exactly the bytes
the stream holds for that Episode (by SHA-256) and reads every other Episode as
``parallel_trajectories`` does. So the result, tensor for tensor, and every refusal are those of a
plain load: an early result that is missing, stale, refused or lost costs time and nothing else.

What became of every Episode is counted (``EarlyLoad.report``), with the reason where the early
result was not used. The results may take ``limit_mb`` in all: a worker that reaches its share
stops encoding. The results of a voided attempt are dropped as soon as the source no longer counts
it. The workers write no file and end with the process that started them, also when it is killed.

With a ``Crew`` they are forked once and serve one generation after another: a worker that has
handed over forgets everything and waits for the next generation's source. One that did not get that
far, or is asked anything else meanwhile, ends, and the next generation forks new ones.

With ``share`` a worker writes its results to memory the driver has as well (``room.Room``) and
sends only where they are. One for which there is no room goes through the pipe as without it.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import multiprocessing
import os
import re
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import torch
from areneon_contracts.training import (
    EpisodeSpan,
    StreamChecker,
    TrainingStreamError,
    stream_episodes,
)

from areneon_ml import phase_log, stopwatch
from areneon_ml.learner import parallel
from areneon_ml.learner.data import LearnerDataError, Trajectory, _Collector
from areneon_ml.learner.parallel import _Piece
from areneon_ml.learner.room import Place, Room
from areneon_ml.learner.situation import Groups
from areneon_ml.model.encoder import Encoder
from areneon_ml.parent_death import set_pdeathsig

#: The first line of a file the play side leaves names this format (``training-loader.ts``).
SPOOL_FORMAT = "training-spool/2"
#: How long a worker that found nothing new waits before it looks for finished Episodes again (after
#: one that did, it looks once more as soon as it is done with them). A look lists all of them:
#: about 14 ms of processor time at 3,840 Episodes, 56 ms at 16,000.
LOOK_SECONDS = 1.0
#: A worker that has not answered after this long is ended and its Episodes are read as before.
ANSWER_SECONDS = 60.0
#: How long the workers may go on with finished Episodes when the stream is read ahead of the load
#: phase, before they hand over: well below ``ANSWER_SECONDS``.
FINISH_SECONDS = 30.0
#: A process that has not compared a stream after this long is ended and the driver does it itself.
CONFIRM_SECONDS = 180.0
#: How often the driver looks whether the play side has written a stream.
MARKER_SECONDS = 0.1
#: How often the driver takes over what the workers have finished while games are still played.
TAKE_SECONDS = 2.0
#: How long the driver waits before it asks again when no worker had a new result after the games.
AGAIN_SECONDS = 0.05
#: The workers give way to the games that are still played.
NICENESS = 10
MIB = 1 << 20
#: The memory limit of a run that names none, in MB.
DEFAULT_LIMIT_MB = 4096

#: A batch (an attempt, a play unit) and an Episode's hash.
Key = tuple[str, str]


class EarlyLoadError(ValueError):
    """A file that is not the finished Episode its name says."""


class Look(NamedTuple):
    """What a source has at one moment."""

    #: The finished Episodes, whole and never written again, by batch and Episode hash.
    files: Mapping[Key, Path]
    #: The batches whose Episodes may still count; the results of any other are dropped.
    #: None: all of them.
    live: set[str] | None


class Source(Protocol):
    """Where finished Episodes appear. Every worker asks its own copy."""

    def look(self) -> Look: ...

    def body(self, path: Path, episode: str) -> bytes:
        """The Episode's stream lines from its file, each ended by its newline."""
        ...


_EPISODE_FILE = re.compile(r"[0-9a-f]{64}\.jsonl")


class SpoolDirectory:
    """The finished Episodes of the attempts the local play side makes under ``out``.

    An attempt's directory is ``attempts/<n>``, its finished Episodes ``spool/<hash>.jsonl`` in
    it. The spool goes when the games are written. The attempt's directory goes when the attempt
    is voided or when it is taken as the generation, which leaves ``stream.jsonl`` in ``out``.
    """

    def __init__(self, out: Path) -> None:
        self._out = out

    def look(self) -> Look:
        files: dict[Key, Path] = {}
        live: set[str] = set()
        for attempt in _names(self._out / "attempts"):
            live.add(attempt)
            spool = self._out / "attempts" / attempt / "spool"
            for name in _names(spool):
                if _EPISODE_FILE.fullmatch(name):
                    files[(attempt, name.removesuffix(".jsonl"))] = spool / name
        return Look(files, None if (self._out / "stream.jsonl").exists() else live)

    def body(self, path: Path, episode: str) -> bytes:
        head, _, body = path.read_bytes().partition(b"\n")
        try:
            named = json.loads(head)
            sound = (named["format"], named["episode_hash"]) == (SPOOL_FORMAT, episode)
        except (ValueError, KeyError, TypeError):
            sound = False
        if not sound:
            raise EarlyLoadError("the file is not the finished Episode its name says")
        return body


def _now() -> float:
    return time.monotonic()


def _names(directory: Path) -> list[str]:
    try:
        return os.listdir(directory)
    except (FileNotFoundError, NotADirectoryError):
        return []


@dataclass(frozen=True)
class Options:
    """What besides the encoders decides an Episode's steps (see ``data.trajectories``)."""

    private_pool: bool = False
    shaping: bool = False
    aux_moves: bool = False
    groups: Groups | None = None
    aux_opponent: tuple[str, ...] = ()


@dataclass(frozen=True)
class Held:
    """What the workers hold at one moment."""

    episodes: int = 0
    bytes: int = 0
    refused: int = 0
    over_limit: int = 0


#: Why an Episode was read in the load phase: see ``EarlyReport.loaded``.
REASONS = ("missing", "unfinished", "changed", "refused", "limit", "worker", "apart")


@dataclass
class EarlyReport:
    """What became of the early results of one stream."""

    #: The stream's Episodes, and those taken from an early result.
    episodes: int
    used: int = 0
    #: The Episodes read as before, by reason: ``missing`` (no worker saw it finished),
    #: ``unfinished`` (seen, but not encoded in time), ``changed`` (made from other bytes than the
    #: stream's), ``refused`` (it did not pass the checks), ``limit`` (the memory limit),
    #: ``worker`` (its worker ended or did not answer), ``apart`` (the stream does not list its
    #: Episodes together, so none was used).
    loaded: dict[str, int] = field(default_factory=dict)
    #: The class names of what refused an Episode (never a message).
    errors: dict[str, int] = field(default_factory=dict)
    held_bytes: int = 0
    limit_bytes: int = 0
    workers: int = 0
    #: Processor time the workers used beside the play.
    cpu_ms: int = 0
    #: The stream was read while the generation's checks ran (``EarlyLoad.follow``).
    beside: bool = False
    #: With ``share``: how many results were read where their worker had written them.
    shared: int | None = None

    def record(self) -> dict[str, Any]:
        """The ``early_load`` value of the run metrics: every reason, also those nothing met."""
        found = asdict(self)
        del found["errors"], found["beside"], found["shared"]
        return {**found, "loaded": {reason: self.loaded.get(reason, 0) for reason in REASONS}}

    def words(self) -> str:
        """One line for the run's log."""
        reasons = ", ".join(f"{count} {reason}" for reason, count in self.loaded.items())
        kinds = ", ".join(f"{count} {name}" for name, count in self.errors.items())
        return (
            f"early load: {self.used} of {self.episodes} Episodes were ready"
            + (", loaded beside the checks" if self.beside else "")
            + (f", {self.shared} results in shared memory" if self.shared is not None else "")
            + (f"; read as before: {reasons}" if reasons else "")
            + (f" (refused by {kinds})" if kinds else "")
        )


def worker_of(episode: str, workers: int) -> int:
    """The worker an Episode belongs to: the workers share the work without speaking."""
    return int(episode[:8], 16) % workers


#: The encoders, the options, which worker of how many, its part of the memory limit, and
#: the memory it writes its results to.
_Share = tuple[dict[str, Encoder], Options, int, int, int, Room | None]


class _Keeper:
    """One worker's share: what it has seen, what it keeps, and why it does not keep the rest."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        source: Source,
        encoders: dict[str, Encoder],
        options: Options,
        index: int,
        workers: int,
        limit: int,
        room: Room | None = None,
    ) -> None:
        self._source = source
        self._encoders = encoders
        self._options = options
        self._index = index
        self._workers = workers
        self._limit = limit
        self._room = room
        self._checker: StreamChecker | None = None
        self._full = False
        self._seen: set[Key] = set()
        self._queue: list[tuple[Key, Path]] = []
        self._next_look = 0.0
        #: The SHA-256 of the lines an Episode was encoded from, and the piece as one blob, or
        #: where that is in the room. None: the driver has it already.
        self.kept: dict[Key, tuple[str, bytes | Place | None]] = {}
        #: The size of every kept blob, wherever it is: the limit is for all of them.
        self._sizes: dict[Key, int] = {}
        #: What the driver has of voided batches, to be named when it asks next.
        self._dropped: list[Key] = []
        self.reasons: dict[Key, str] = {}
        self.errors: dict[Key, str] = {}
        self.bytes = 0
        #: The processor time this process had used before this generation.
        self.cpu_before = 0

    @property
    def share(self) -> _Share:
        """What stays the same for this worker from one generation to the next."""
        return (
            self._encoders,
            self._options,
            self._index,
            self._workers,
            self._limit,
            self._room,
        )

    def look(self) -> dict[Key, Path]:
        """This worker's finished Episodes with no verdict yet; forgets every voided batch."""
        files, live = self._source.look()
        if live is not None:
            voided = {key for key in self._seen if key[0] not in live}
            if voided:
                self._forget(voided)
        mine = {k: p for k, p in files.items() if worker_of(k[1], self._workers) == self._index}
        self._seen.update(mine)
        return {k: p for k, p in mine.items() if k not in self.kept and k not in self.reasons}

    def _forget(self, voided: set[Key]) -> None:
        self._seen -= voided
        for key in voided:
            self.reasons.pop(key, None)
            self.errors.pop(key, None)
            _, blob = self.kept.pop(key, ("", b""))
            self.bytes -= self._sizes.pop(key, 0)
            if blob is None:
                self._dropped.append(key)
        self._full = False

    def turn(self) -> bool:
        """Encode one finished Episode; False when there is none to encode now.

        A look lists every finished Episode, so it is not made for each of them: what one look
        found is worked through, with a new look every ``LOOK_SECONDS``.
        """
        if not self._queue or _now() >= self._next_look:
            self._queue = list(self.look().items())
            self._next_look = _now() + LOOK_SECONDS
        while self._queue:
            key, path = self._queue.pop()
            if self._full:
                self.reasons[key] = "limit"
                continue
            try:
                body = self._source.body(path, key[1])
            except OSError:
                continue  # it went between the look and the read
            except EarlyLoadError as error:
                self._refuse(key, type(error).__name__)
                return True
            self._encode(key, body)
            return True
        return False

    def _refuse(self, key: Key, kind: str) -> None:
        self.reasons[key] = "refused"
        self.errors[key] = kind

    def _encode(self, key: Key, body: bytes) -> None:
        self._checker = StreamChecker.of_episode(key[1], self._checker)
        options = self._options
        collector = _Collector(
            self._encoders,
            options.shaping,
            options.aux_moves,
            options.groups,
            options.aux_opponent,
        )
        piece = parallel.check_bytes(body, 1, self._checker, collector)
        if piece.contract_error is not None:
            self._refuse(key, TrainingStreamError.__name__)
        elif piece.encode_error is not None:
            self._refuse(key, piece.encode_error[0].rpartition(".")[2])
        else:
            blob = parallel.pack_piece(piece)
            if self.bytes + len(blob) > self._limit:
                self._full = True
                self.reasons[key] = "limit"
                return
            place = None if self._room is None else self._room.put(blob)
            self.kept[key] = (hashlib.sha256(body).hexdigest(), place or blob)
            self._sizes[key] = len(blob)
            self.bytes += len(blob)

    def idle(self) -> bool:
        """Whether every finished Episode it can see has a verdict."""
        if not self._queue:
            self._queue = list(self.look().items())
            self._next_look = _now() + LOOK_SECONDS
        return not self._queue

    def give(self) -> tuple[list[Key], list[bytes | Place], list[Key]]:
        """The results the driver has not got yet, which are its own from now on, and those it is
        to drop. All of them stay known here, so ``answer`` still says which ones count."""
        new = [(key, blob) for key, (_, blob) in self.kept.items() if blob is not None]
        for key, _ in new:
            self.kept[key] = (self.kept[key][0], None)
        dropped, self._dropped = self._dropped, []
        return [key for key, _ in new], [blob for _, blob in new], dropped

    def key_of(self, episode: str) -> Key | None:
        """A kept result of the Episode, whichever attempt it is from; None: there is none."""
        return next((key for key in self.kept if key[1] == episode), None)

    def held(self) -> Held:
        reasons = Counter(self.reasons.values())
        return Held(len(self.kept), self.bytes, reasons["refused"], reasons["limit"])

    def answer(
        self, path: str, asked: list[tuple[str, int, int]]
    ) -> tuple[list[Key], dict[str, str]]:
        """Of the asked Episodes (hash, first and last byte in the stream): the results made from
        those bytes, and the reason for every other."""
        found: dict[str, list[Key]] = {}
        for key in self._seen:
            found.setdefault(key[1], []).append(key)
        given: list[Key] = []
        reasons: dict[str, str] = {}
        with Path(path).open("rb") as handle:
            for episode, start, end in asked:
                keys = sorted(found.get(episode, []))
                kept = [key for key in keys if key in self.kept]
                if kept:
                    handle.seek(start)
                    digest = hashlib.sha256(handle.read(end - start)).hexdigest()
                    same = [key for key in kept if self.kept[key][0] == digest]
                    if same:
                        given.append(same[0])
                    else:
                        reasons[episode] = "changed"
                elif keys:
                    reasons[episode] = self.reasons.get(keys[-1], "unfinished")
                else:
                    reasons[episode] = "missing"
        return given, reasons


def _serve(keeper: _Keeper | None, connection: Connection, parent: int, keep: bool = False) -> None:
    """A worker: encode what has finished until asked for it, then hand it over and end, or, with
    ``keep``, wait for the next generation."""
    # The handlers are the driver's, inherited by the fork: this process has nothing to save.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the driver ends its workers
    set_pdeathsig()
    os.nice(NICENESS)
    torch.set_num_threads(1)
    if keep:
        gc.freeze()  # a collection would write to the driver's objects, and so copy them
    try:
        while keeper is not None:
            over = _serve_generation(keeper, connection, parent)
            share = keeper.share
            vars(keeper).clear()  # the process object holds on to the first one
            keeper = None
            if over and keep:
                keeper = _next_generation(share, connection, parent)
    except Exception as error:
        # Only the class: a message may hold a value of the Episode. The driver counts the loss.
        sys.stderr.write(f"an early load worker ended: {type(error).__name__}\n")
        sys.stderr.flush()
        raise SystemExit(1) from None


def _serve_generation(keeper: _Keeper, connection: Connection, parent: int) -> bool:
    """One generation; False when the driver is gone, True when everything is handed over."""
    while os.getppid() == parent:
        busy = keeper.turn()
        if not connection.poll(0 if busy else LOOK_SECONDS):
            continue
        ask = json.loads(connection.recv_bytes())
        if ask is None:
            connection.send_bytes(json.dumps(asdict(keeper.held())).encode())
            continue
        if "give" in ask:
            keys, blobs, dropped = keeper.give()
            idle = ask["give"] == "rest" and keeper.idle()
            head = {"keys": keys, "dropped": dropped, "idle": idle, "places": _places(blobs)}
            connection.send_bytes(json.dumps(head).encode())
            while blobs:
                blob = blobs.pop(0)
                if isinstance(blob, bytes):
                    connection.send_bytes(blob)  # its memory goes as it is sent
            continue
        finish = _now() + ask["finish_s"]
        while _now() < finish and keeper.turn():
            pass
        if "ready" in ask:
            ready = all(key is not None for key in map(keeper.key_of, ask["ready"]))
            connection.send_bytes(json.dumps(ready).encode())
            continue
        _hand_over(keeper, connection, ask["path"], ask["episodes"])
        return True
    return False


def _places(results: list[bytes | Place | None] | list[bytes | Place]) -> list[Place | None]:
    """Where each result is in the room; None for one that is not there."""
    return [result if isinstance(result, tuple) else None for result in results]


def _next_generation(share: _Share, connection: Connection, parent: int) -> _Keeper | None:
    """Wait for the next generation and take it. None when the driver is gone, or asks anything
    else: then it takes this worker for one that still has something of the last generation."""
    _give_memory_back()
    while os.getppid() == parent:
        if not connection.poll(LOOK_SECONDS):
            continue
        ask = json.loads(connection.recv_bytes())
        if not isinstance(ask, dict) or "next" not in ask:
            return None
        keeper = _Keeper(connection.recv(), *share)
        if (room := share[-1]) is not None:
            room.begin(ask["room"])
        keeper.cpu_before = time.process_time_ns()
        connection.send_bytes(b"true")
        return keeper
    return None


def _give_memory_back() -> None:
    """Give what this process no longer uses back to the machine, where the C library can."""
    gc.collect()
    with suppress(OSError, AttributeError):
        ctypes.CDLL(None).malloc_trim(0)


def _hand_over(keeper: _Keeper, connection: Connection, path: str | None, asked: list[Any]) -> None:
    held = keeper.bytes
    given: list[Key] = []
    reasons: dict[str, str] = {}
    if path is None:  # no stream yet: whoever takes the results compares their digests with it
        found = [keeper.key_of(episode) for episode, _, _ in asked]
        given = [key for key in found if key is not None]
    else:
        given, reasons = keeper.answer(path, [(e, start, end) for e, start, end in asked])
    errors = Counter(name for key, name in keeper.errors.items() if key[1] in reasons)
    head = {
        "given": given,
        "sent": [keeper.kept[key][1] is not None for key in given],
        "places": _places([keeper.kept[key][1] for key in given]),
        "digests": [keeper.kept[key][0] for key in given],
        "reasons": reasons,
        "errors": errors,
        "bytes": held,
        "cpu_ms": (time.process_time_ns() - keeper.cpu_before) // 1_000_000,
    }
    connection.send_bytes(json.dumps(head).encode())
    for key in given:
        _, blob = keeper.kept.pop(key)
        if isinstance(blob, bytes):
            connection.send_bytes(blob)  # its memory goes as it is sent


def _digests(
    path: Path, manifest: dict[str, Any], private_pool: bool
) -> list[tuple[EpisodeSpan, str]]:
    """The checks of the whole file, and the SHA-256 of each Episode's lines."""
    spans = stream_episodes(path, manifest, private_pool)
    found = []
    with path.open("rb") as handle:
        for span in spans:  # they cover the file in its order
            found.append((span, hashlib.sha256(handle.read(span.end - span.start)).hexdigest()))
    return found


def _serve_digests(connection: Connection, parent: int, keep: bool = False) -> None:
    """A process that waits for one stream, answers with its ``_digests`` and ends, or, with
    ``keep``, waits for the next one. It keeps the driver's priority: the generation waits for it.
    """
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the driver ends it
    set_pdeathsig()
    try:
        while os.getppid() == parent:
            if connection.poll(LOOK_SECONDS):
                ask = json.loads(connection.recv_bytes())
                found = _digests(Path(ask["path"]), ask["manifest"], ask["private_pool"])
                answer = [(asdict(span), digest) for span, digest in found]
                connection.send_bytes(json.dumps(answer).encode())
                if not keep:
                    return
    except Exception as error:
        # Only the class: a message may hold a value. The driver reads the stream itself then.
        sys.stderr.write(f"the comparison with the stream ended: {type(error).__name__}\n")
        sys.stderr.flush()
        raise SystemExit(1) from None


@dataclass
class _Read:
    """A stream whose early results are here."""

    spans: list[EpisodeSpan]
    report: EarlyReport
    #: The early results by Episode; None: its Episodes are not listed together.
    early: dict[str | None, _Piece] | None
    #: The trajectories, when nothing was left to read and they are joined already.
    joined: list[Trajectory] | None = None


@dataclass
class _Games:
    """The results of a generation's Episodes, taken over before their stream was written."""

    #: In the order of the stream that is to come.
    episodes: list[str]
    #: The SHA-256 of the lines each result was made from.
    digests: dict[str, str]
    pieces: list[_Piece]
    joined: list[Trajectory]
    report: EarlyReport


class Follow(NamedTuple):
    """The files between the play side and the reader: a word it leaves, and a free name on the
    file system of what the word is about."""

    marker: Path
    link: Path


class _Ahead:
    """Reads the stream while the generation's checks still run, in a thread of the driver.

    The play side leaves word in ``stream.marker`` once an attempt's stream is written. A link
    keeps that file while the attempt is moved or voided. What was read counts only if the load
    phase asks for the same file and the same TrainingSet; it asks only after every check has
    passed. The thread starts no process: the one that compares the stream is there before it.
    Whatever goes wrong here costs time and nothing else.

    With ``games``, the play side also leaves word when the attempt's last game is finished, and
    ``then`` gets the trajectories at that moment if the workers have them all. They count only
    once the stream is there and holds exactly the bytes they were made from.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        load: EarlyLoad,
        stream: Follow,
        games: Follow | None,
        then: Callable[[list[Trajectory]], None] | None,
        voided: Callable[[], None] | None,
        take_over: bool,
        may_begin: threading.Event | None,
    ) -> None:
        self._load = load
        self._may_begin = may_begin
        self._take_over = take_over
        self._then = then
        self._voided = voided
        self._stream = stream
        self._games = games
        self._stop = threading.Event()
        self._found: tuple[os.stat_result, dict[str, Any], _Read] | None = None
        self._clear()
        self._keeper = threading.Thread(target=self._keep_stream, name="keep-stream", daemon=True)
        self._thread = threading.Thread(target=self._run, name="load-beside", daemon=True)
        self._keeper.start()
        self._thread.start()

    def _clear(self) -> None:
        for follow in (self._stream, self._games):
            if follow is not None:
                follow.marker.unlink(missing_ok=True)
                follow.link.unlink(missing_ok=True)

    def _run(self) -> None:
        begun = None if self._games is None or self._then is None else self._begin(self._games)
        if self._written(begun):
            self._follow_stream(begun)

    def _keep_stream(self) -> None:
        """Link the stream as soon as there is word of it. The results of the games may still come
        over then, and a play that ends meanwhile moves the stream away from where the word says."""
        while not self._stream.marker.exists():
            if self._stop.wait(MARKER_SECONDS):
                return
        # Whoever reads the stream links it itself if this did not, and says what is wrong.
        with suppress(OSError, ValueError, KeyError, TypeError):
            played = json.loads(self._stream.marker.read_bytes())
            os.link(played["stream_path"], self._stream.link)

    def _written(self, begun: _Games | None) -> bool:
        """Wait for the stream; False if it is not to be read here."""
        marker = self._stream.marker
        while not marker.exists():
            gone = begun is not None and self._games is not None and _deleted(self._games.link)
            if (gone or self._stop.wait(MARKER_SECONDS)) and not marker.exists():
                if gone:
                    self._undo()
                return False
        return True

    def _follow_stream(self, begun: _Games | None) -> None:
        link = self._stream.link
        with self._timed("load_beside" if begun is None else "confirm_stream"):
            self._keeper.join()  # there is word already, so it does not wait
            played = json.loads(self._stream.marker.read_bytes())
            if not link.exists():
                os.link(played["stream_path"], link)
            seen = link.stat()
            manifest = played["training_set"]
            if begun is not None:
                read = self._load._confirm(begun, link, manifest)
            else:
                read = self._load._read(link, manifest, FINISH_SECONDS)
                if read.early is not None and len(read.early) == len(read.spans):
                    read.joined = self._load._join(read, [], manifest)
                read.report.beside = True
            if read is not None:
                self._found = (seen, manifest, read)
        if self._found is None:
            if begun is not None:
                self._undo()
            return
        joined = self._found[2].joined
        if self._then is None or joined is None or self._stop.is_set():
            return
        if begun is None:
            if not self._waited() or _deleted(link):
                return
            self._then(joined)
        while not _deleted(link):
            if self._stop.wait(MARKER_SECONDS):
                return
        self._undo()

    def _begin(self, games: Follow) -> _Games | None:
        """Wait for the last game, take the results over and give them away; None if the stream is
        to be read as without this."""
        with self._taking_over():
            while not games.marker.exists():
                over = self._stream.marker.exists() or self._stop.wait(MARKER_SECONDS)
                if over and not games.marker.exists():  # a short play leaves both between two looks
                    return None
        found = None
        with self._timed("load_games"):
            finished = json.loads(games.marker.read_bytes())
            episodes = finished["episodes"]
            # The attempt's own file of its first Episode: it goes when the attempt is voided. A
            # game that was not played natively has none: its Episode is read from the stream.
            with suppress(FileNotFoundError):
                os.link(Path(finished["spool"]) / f"{episodes[0]}.jsonl", games.link)
                if self._take_over:
                    self._load.take_the_rest()
                found = self._load._read_games(episodes)
        if found is None:
            return None
        assert self._then is not None  # or nobody waits for the last game
        if self._waited():
            self._then(found.joined)
        return found

    def _waited(self) -> bool:
        """Wait until ``then`` may be called; False if the load ends before that. An attempt that is
        voided meanwhile is noticed afterwards, as one that is voided later."""
        while self._may_begin is not None and not self._may_begin.wait(MARKER_SECONDS):
            if self._stop.is_set():
                return False
        return True

    @contextmanager
    def _taking_over(self) -> Iterator[None]:
        """With ``take_over``: the results come over while this waits for the last game."""
        if not self._take_over:
            yield
            return
        ended = threading.Event()

        def take() -> None:
            with self._timed("take_over"):
                self._load.take_over(ended)

        thread = threading.Thread(target=take, name="take-over", daemon=True)
        thread.start()
        try:
            yield
        finally:
            ended.set()
            thread.join()

    @contextmanager
    def _timed(self, phase: str) -> Iterator[None]:
        """One phase of the log. An error in it ends the phase and nothing else."""
        began, cpu = time.monotonic_ns(), time.thread_time_ns()
        try:
            yield
        except Exception as error:
            # Only the class: a message may hold a value of the Episode. The load phase reads the
            # stream itself and says what is wrong with it.
            sys.stderr.write(f"loading beside the checks ended: {type(error).__name__}\n")
            sys.stderr.flush()
        phase_log.record(
            "loop",
            phase,
            stopwatch.ms(time.thread_time_ns() - cpu),
            stopwatch.ms(time.monotonic_ns() - began),
        )

    def _undo(self) -> None:
        """What was given away counts no more: its attempt is voided, or its stream is another."""
        self._found = None
        if self._voided is not None:
            self._voided()

    def running(self) -> bool:
        return self._keeper.is_alive() or self._thread.is_alive()

    def take(self, path: Path, manifest: dict[str, Any]) -> _Read | None:
        """What was read, if it was this file and this TrainingSet; waits for a read under way."""
        self._stop.set()
        self._keeper.join()
        self._thread.join()
        found, self._found = self._found, None
        if found is None:
            return None
        then, read_manifest, read = found
        now = path.stat()
        same = all(
            getattr(then, name) == getattr(now, name)
            for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns")
        )
        return read if same and read_manifest == manifest else None

    def close(self) -> None:
        self._stop.set()
        self._keeper.join()
        self._thread.join()
        self._found = None
        self._clear()


def _deleted(link: Path) -> bool:
    """Whether the link is the file's last name: a move of the attempt keeps its own. A play that
    failed may have taken the link as well."""
    try:
        return link.stat().st_nlink == 1
    except FileNotFoundError:
        return True


#: A process and the driver's end of its pipe.
_Worker = tuple[BaseProcess, Connection]


#: What workers were forked with: the encoders, the options, the memory limit and ``share``.
_MadeFor = tuple[dict[str, Encoder], Options, int, bool]


class Crew:
    """The processes of ``EarlyLoad`` between two generations of a run (``--keep-loaders``).

    Give the same one to every ``EarlyLoad.start`` of a run, and ``end`` it with the run. An
    ``EarlyLoad`` takes the processes out and brings them back when every worker has handed over
    whole; otherwise it ends them, and the next one forks its own.
    """

    def __init__(self) -> None:
        self._workers: list[_Worker] = []
        #: The memory each of them writes its results to; empty without ``share``.
        self._rooms: list[Room] = []
        self._made_for: _MadeFor | None = None
        self._reader: _Worker | None = None

    def take(
        self, source: Source, made_for: _MadeFor, count: int
    ) -> tuple[list[_Worker], list[Room]] | None:
        """The workers, each with the next generation, and their rooms; None, and none is left, if
        one of them does not take it or they were made for something else. A worker whose results
        of the last generation are still in use here sends the next ones through its pipe."""
        workers, made = self._workers, self._made_for  # still the crew's: an error may end it here
        rooms, self._rooms = self._rooms, []
        free = [room.free() for room in rooms] or [False] * len(workers)
        if (
            made is not None
            and len(workers) == count
            and made[0] is made_for[0]
            and made[1:] == made_for[1:]
            and all([_give_next(*w, source, room) for w, room in zip(workers, free, strict=True)])
            and all([_receive(*worker) == b"true" for worker in workers])
        ):
            self._workers = []
            return workers, rooms
        if rooms:
            self.end()  # the comparing process too: it was forked with these rooms and holds them
        else:
            _end(workers)
            self._workers = []
        return None

    def take_reader(self) -> _Worker | None:
        """The process that compares a stream, if it is still there."""
        reader, self._reader = self._reader, None
        if reader is None or reader[0].is_alive():
            return reader
        _end([reader])
        return None

    def bring(
        self,
        workers: list[_Worker],
        reader: _Worker | None,
        made_for: _MadeFor,
        rooms: list[Room],
    ) -> None:
        self._workers, self._made_for, self._rooms = workers, made_for, rooms
        if reader is not None:
            self._reader = reader

    def end(self) -> None:
        """End and reap every process that is here; safe at any time, and twice."""
        workers, self._workers, self._rooms = self._workers, [], []
        reader, self._reader = self._reader, None
        _end(workers if reader is None else [*workers, reader])


def _end(workers: list[_Worker]) -> None:
    for process, _ in workers:
        process.kill()
    for process, connection in workers:
        process.join()
        connection.close()


def _give_next(worker: BaseProcess, connection: Connection, source: Source, room: bool) -> bool:
    """Tell an idle worker where the next generation's Episodes appear, and whether its room is
    free again; False if it has ended."""
    try:
        with _limited(worker):
            connection.send_bytes(json.dumps({"next": True, "room": room}).encode())
            connection.send(source)
    except OSError:
        return False
    return True


class EarlyLoad:
    """The early results of one generation: ``start`` before its games, ``trajectories`` after."""

    def __init__(
        self,
        encoders: dict[str, Encoder],
        options: Options,
        limit: int,
        crew: Crew | None = None,
    ) -> None:
        self.encoders = encoders
        self._crew = crew
        #: How many workers have handed over whole: each then has nothing of this generation left.
        self._over = 0
        self.options = options
        self.processes: list[BaseProcess] = []
        self.report: EarlyReport | None = None
        self._limit = limit
        self._connections: list[Connection] = []
        #: With ``share``: each worker's room, and this generation's view of it.
        self._rooms: list[Room] = []
        self._views: dict[Connection, memoryview] = {}
        self._in_place = 0
        #: The results taken over while games were still played.
        self._taken: dict[Key, _Piece] = {}
        self._ahead: _Ahead | None = None
        #: The process that compares the stream with results given away before it was written.
        self._reader: _Worker | None = None
        self._closed = False

    @classmethod
    def start(  # noqa: PLR0913
        cls,
        source: Source,
        encoders: dict[str, Encoder],
        *,
        workers: int,
        limit_mb: int,
        private_pool: bool = False,
        shaping: bool = False,
        aux_moves: bool = False,
        groups: Groups | None = None,
        aux_opponent: tuple[str, ...] = (),
        crew: Crew | None = None,
        share: bool = False,
    ) -> EarlyLoad | None:
        """Fork the workers and return at once; None without ``fork`` or with no worker.

        Call it from the main thread: the workers end when the thread that started them does.
        ``limit_mb`` is for the results of all workers together; a worker process itself takes up
        to ``parallel.WORKER_MB`` beside it. With a ``crew`` the workers of the generation before
        are used again where they can be; the ``source`` must then be one that pickles. With
        ``share`` the results are read where the workers wrote them; the trajectories are then that
        memory. After a voided attempt the results may take up to twice ``limit_mb``.
        """
        if workers < 1 or "fork" not in multiprocessing.get_all_start_methods():
            return None
        options = Options(private_pool, shaping, aux_moves, groups, aux_opponent)
        load = cls(encoders, options, limit_mb * MIB, crew)
        if crew is not None:
            taken = crew.take(source, (encoders, options, limit_mb * MIB, share), workers)
            if taken is not None:
                kept, load._rooms = taken
                load.processes = [process for process, _ in kept]
                load._connections = [connection for _, connection in kept]
                load._open_rooms()
                return load
        context = multiprocessing.get_context("fork")
        limit = limit_mb * MIB // workers
        try:
            if share:
                load._rooms = [Room(limit) for _ in range(workers)]
            for index in range(workers):
                room = load._rooms[index] if share else None
                keeper = _Keeper(source, encoders, options, index, workers, limit, room)
                ours, theirs = context.Pipe()
                load._connections.append(ours)
                process = context.Process(
                    target=_serve,
                    args=(keeper, theirs, os.getpid(), crew is not None),
                    daemon=True,
                )
                process.start()
                load.processes.append(process)
                theirs.close()  # only the worker holds its end: its death is an EOF here
        except BaseException:
            load.close()
            raise
        load._open_rooms()
        return load

    def _open_rooms(self) -> None:
        if self._rooms:
            views = [room.read() for room in self._rooms]
            self._views = dict(zip(self._connections, views, strict=True))

    def follow(  # noqa: PLR0913, PLR0917
        self,
        stream: Follow,
        then: Callable[[list[Trajectory]], None] | None = None,
        voided: Callable[[], None] | None = None,
        games: Follow | None = None,
        take_over: bool = False,
        may_begin: threading.Event | None = None,
    ) -> None:
        """Read the stream as soon as the play side names it in ``stream.marker``, beside the checks
        that follow the games. Call it once, after ``start``. ``then`` gets the trajectories if the
        whole stream was read there: the list that ``trajectories`` returns when the play ends with
        this stream. With ``games``, ``then`` gets that list already when the attempt's last game is
        finished, before the stream is written, if every Episode is encoded by then. ``voided`` is
        called after ``then`` if the stream turns out to hold other bytes, or if the play side
        deletes the attempt, as it does when a check has voided it, before it plays another. With
        ``games`` and ``take_over``, the results leave the workers while games are still played.
        ``then`` is not called before ``may_begin`` is set: all the rest goes on meanwhile."""
        if games is not None and then is not None:
            self._reader = self._start_reader()  # before there is a thread
        self._ahead = _Ahead(self, stream, games, then, voided, take_over, may_begin)

    def _start_reader(self) -> _Worker:
        kept = None if self._crew is None else self._crew.take_reader()
        if kept is not None:
            return kept
        context = multiprocessing.get_context("fork")
        ours, theirs = context.Pipe()
        keep = self._crew is not None
        process = context.Process(
            target=_serve_digests, args=(theirs, os.getpid(), keep), daemon=True
        )
        process.start()
        theirs.close()
        return process, ours

    def close(self) -> None:
        """End and reap every worker, with what it holds; safe at any time, and twice. With a crew,
        workers that have all handed over go back to it instead."""
        self._closed = True
        if self._crew is not None and self._idle():
            workers = list(zip(self.processes, self._connections, strict=True))
            made_for = (self.encoders, self.options, self._limit, bool(self._rooms))
            self._crew.bring(workers, self._reader, made_for, self._rooms)
            self.processes, self._connections, self._reader = [], [], None
        if self._reader is not None:
            self._reader[0].kill()
        for process in self.processes:
            process.kill()
        if self._ahead is not None:
            self._ahead.close()  # it may wait for a worker's answer: they have ended
            if self._rooms:
                # It holds on to this, and to whom it gave the trajectories: without it all of them
                # go as soon as nobody uses them, and with them the last hold on the rooms.
                self._ahead = None
        for process in self.processes:
            process.join()
        for connection in self._connections:
            connection.close()
        if self._reader is not None:
            self._reader[0].join()
            self._reader[1].close()
        self._rooms, self._views = [], {}

    def _idle(self) -> bool:
        """Whether nobody waits for an answer and every worker has given its last one."""
        reading = self._ahead is not None and self._ahead.running()
        return bool(self.processes) and self._over == len(self.processes) and not reading

    def held(self) -> Held:
        """What the workers hold now; a worker that has ended holds nothing."""
        total = Held()
        for worker, connection in zip(self.processes, self._connections, strict=True):
            asked = _send(worker, connection, None)
            answer = _receive(worker, connection) if asked else None
            if answer is not None:
                more = json.loads(answer)
                total = Held(**{k: v + more[k] for k, v in asdict(total).items()})
        return total

    def trajectories(
        self,
        path: Path,
        manifest: dict[str, Any],
        encoders: dict[str, Encoder],
        processes: int,
        options: Options,
    ) -> list[Trajectory] | None:
        """The stream's trajectories; None (nothing checked but the file) if its Episodes are not
        listed together. The workers have ended afterwards, whatever happens."""
        try:
            if encoders is not self.encoders or options != self.options:
                raise LearnerDataError("the early results were made with other options")
            return self._trajectories(path, manifest, processes)
        finally:
            self.close()

    def _trajectories(
        self, path: Path, manifest: dict[str, Any], processes: int
    ) -> list[Trajectory] | None:
        read = None if self._ahead is None else self._ahead.take(path, manifest)
        if read is None:
            read = self._read(path, manifest, 0.0)
        self.report = read.report
        if read.joined is not None or read.early is None:
            return read.joined
        early = read.early
        rest = _pieces([s for s in read.spans if s.episode not in early], processes)
        pieces: list[tuple[int, _Piece]] = []
        if rest:
            found = parallel.run_pieces(
                rest,
                max(1, min(processes, os.cpu_count() or 1)),
                manifest=manifest,
                encoders=self.encoders,
                path=str(path),
                **vars(self.options),
            )
            pieces = [(start, piece) for (start, _, _), piece in zip(rest, found, strict=True)]
        return self._join(read, pieces, manifest)

    def _join(
        self, read: _Read, pieces: list[tuple[int, _Piece]], manifest: dict[str, Any]
    ) -> list[Trajectory] | None:
        """The early results and the ``pieces`` read beside them (by first byte), in file order."""
        early = read.early or {}
        pieces = pieces + [(s.start, early[s.episode]) for s in read.spans if s.episode in early]
        pieces.sort(key=lambda entry: entry[0])
        return parallel.join_pieces(
            [piece for _, piece in pieces], manifest, self.options.private_pool
        )

    def _read(self, path: Path, manifest: dict[str, Any], finish_s: float) -> _Read:
        """Check the file and take over the early results; the workers may go on with finished
        Episodes for ``finish_s`` first."""
        mark = stopwatch.begin()
        try:
            spans = stream_episodes(path, manifest, self.options.private_pool)
        except TrainingStreamError as exc:
            raise LearnerDataError(str(exc)) from exc
        stopwatch.end("validate", mark)
        names = [span.episode for span in spans]
        report = EarlyReport(len(set(names)), limit_bytes=self._limit, workers=len(self.processes))
        if len(set(names)) != len(names):
            report.loaded = {"apart": report.episodes}
            return _Read(spans, report, None)
        known = set(manifest["episode_hashes"])
        asked = [(s.episode, s.start, s.end) for s in spans if s.episode and s.episode in known]
        return _Read(spans, report, self._collect(path, asked, report, finish_s, {}))

    def take_over(self, stop: threading.Event) -> None:
        """Take over what the workers have finished, again and again until ``stop``, so that little
        is left to take after the last game. Call it from a thread of its own, which gives way to
        the games from then on, and ask the workers nothing else until it has returned."""
        own = threading.get_native_id()  # on Linux a thread has a priority of its own
        os.setpriority(os.PRIO_PROCESS, own, max(NICENESS, os.getpriority(os.PRIO_PROCESS, own)))
        pairs = list(zip(self.processes, self._connections, strict=True))
        while not stop.wait(TAKE_SECONDS):
            for pair in pairs:
                if stop.is_set() or self._take(*pair) is None:
                    return

    def take_the_rest(self) -> None:
        """After the last game: take over what each worker finishes while it goes on with the
        others, until they all have a verdict for every Episode or none has had a new result for
        ``FINISH_SECONDS``: a machine with few processors may need longer than that for all. So the
        results are unpacked while the rest is encoded, not after it. What is not here then is asked
        for as without this."""
        end = _now() + FINISH_SECONDS
        busy = list(zip(self.processes, self._connections, strict=True))
        while busy and _now() < end:
            before = len(self._taken)
            for pair in list(busy):
                idle = self._take(*pair, "rest")
                if idle is None:
                    return
                if idle:
                    busy.remove(pair)
            if len(self._taken) == before:
                time.sleep(AGAIN_SECONDS)
            else:
                end = _now() + FINISH_SECONDS

    def _take(self, worker: BaseProcess, connection: Connection, which: str = "new") -> bool | None:
        """What one worker has that is not here yet; None if it has ended, else whether it has
        nothing left to encode (only told for the "rest"). One whose answer did not
        come over whole is ended here: it counts its results as given, and the rest of the answer
        would be read as the next one."""
        try:
            idle = self._take_over_from(worker, connection, which)
        except BaseException:  # also when there is no memory for a result
            worker.kill()
            raise
        if idle is None:
            worker.kill()
        return idle

    def _take_over_from(
        self, worker: BaseProcess, connection: Connection, which: str
    ) -> bool | None:
        sent = _send(worker, connection, {"give": which})
        answer = _receive(worker, connection) if sent else None
        if answer is None:
            return None
        head = json.loads(answer)
        for attempt, episode in head["dropped"]:
            self._taken.pop((attempt, episode), None)
        for (attempt, episode), place in zip(head["keys"], head["places"], strict=True):
            piece = self._result(worker, connection, place)
            if piece is None:
                return None
            self._taken[(attempt, episode)] = piece
        return bool(head["idle"])

    def _result(
        self, worker: BaseProcess, connection: Connection, place: Place | None
    ) -> _Piece | None:
        """A worker's result, from its room or else its pipe; None if it does not come."""
        if place is not None:
            start, end = place
            self._in_place += 1
            return parallel.unpack_piece(self._views[connection][start:end])
        blob = _receive(worker, connection)
        return None if blob is None else parallel.unpack_piece(blob)

    def _read_games(self, episodes: list[str]) -> _Games | None:
        """The results of these Episodes in this order, before their stream is written. None, with
        the workers as they were, if one of them has no result in ``FINISH_SECONDS``."""
        workers = len(self._connections)
        shares: list[list[str]] = [[] for _ in range(workers)]
        for episode in episodes:
            shares[worker_of(episode, workers)].append(episode)
        ask = [{"ready": share, "finish_s": FINISH_SECONDS} for share in shares]
        pairs = list(zip(self.processes, self._connections, strict=True))
        sent = [_send(*pair, question) for pair, question in zip(pairs, ask, strict=True)]
        # Every answer is read, or the next question to that worker would get this one's.
        answers = [_receive(*pair) if ok else None for pair, ok in zip(pairs, sent, strict=True)]
        if any(answer is None or json.loads(answer) is not True for answer in answers):
            return None
        report = EarlyReport(len(episodes), limit_bytes=self._limit, workers=workers, beside=True)
        digests: dict[str, str] = {}
        found = self._collect(None, [(e, 0, 0) for e in episodes], report, 0.0, digests)
        if len(found) != len(episodes):
            return None
        pieces = [found[episode] for episode in episodes]
        joined = parallel.merge_pieces(pieces)
        return None if joined is None else _Games(episodes, digests, pieces, joined, report)

    def _stream_digests(
        self, path: Path, manifest: dict[str, Any]
    ) -> list[tuple[EpisodeSpan, str]]:
        """``_digests`` from a process of its own: read here, a stream takes the interpreter from
        the update again and again. Read here all the same if that process does not answer."""
        private_pool = self.options.private_pool
        if self._reader is not None:
            ask = {"path": str(path), "manifest": manifest, "private_pool": private_pool}
            try:
                sent = _send(*self._reader, ask)
                answer = _receive(*self._reader, CONFIRM_SECONDS) if sent else None
            except BaseException:  # its answer may still come, and must not be the next one's
                self._reader[0].kill()
                raise
            if answer is not None:
                return [(EpisodeSpan(**span), digest) for span, digest in json.loads(answer)]
            self._reader[0].kill()
        if self._closed:
            raise EarlyLoadError("the early load was closed")
        return _digests(path, manifest, private_pool)

    def _confirm(self, games: _Games, path: Path, manifest: dict[str, Any]) -> _Read | None:
        """The games as the read of the stream they are now in; None if it is not made of exactly
        their bytes. The file and the TrainingSet are checked as when the stream is read."""
        found = self._stream_digests(path, manifest)
        spans = [span for span, _ in found]
        if [span.episode for span in spans] != games.episodes:
            return None
        if any(digest != games.digests[str(span.episode)] for span, digest in found):
            return None
        parallel.check_pieces(games.pieces, manifest, self.options.private_pool)
        return _Read(spans, games.report, {}, games.joined)

    def _collect(
        self,
        path: Path | None,
        spans: list[tuple[str, int, int]],
        report: EarlyReport,
        finish_s: float,
        digests: dict[str, str],
    ) -> dict[str | None, _Piece]:
        """The early results the workers still hold for these Episodes (with their first and last
        byte in the stream at ``path``, if there is one), counted in ``report``; ``digests`` gets
        the SHA-256 of the lines each was made from."""
        workers = len(self._connections)
        asked: list[list[tuple[str, int, int]]] = [[] for _ in range(workers)]
        for span in spans:
            asked[worker_of(span[0], workers)].append(span)
        sent = [
            _send(
                worker,
                connection,
                {
                    "path": None if path is None else str(path),
                    "episodes": episodes,
                    "finish_s": finish_s,
                },
            )
            for worker, connection, episodes in zip(
                self.processes, self._connections, asked, strict=True
            )
        ]
        found: dict[str | None, _Piece] = {}
        loaded: Counter[str] = Counter()
        errors: Counter[str] = Counter()
        for worker, connection, episodes, reached in zip(
            self.processes, self._connections, asked, sent, strict=True
        ):
            answer = _receive(worker, connection) if reached else None
            if answer is None:
                loaded["worker"] += len(episodes)
                continue
            head = json.loads(answer)
            loaded.update(head["reasons"].values())
            errors.update(head["errors"])
            report.held_bytes += head["bytes"]
            report.cpu_ms += head["cpu_ms"]
            given = [(attempt, episode) for attempt, episode in head["given"]]
            names = [episode for _, episode in given]
            digests.update(zip(names, head["digests"], strict=True))
            told = zip(given, head["sent"], head["places"], strict=True)
            for position, (key, sent_now, place) in enumerate(told):
                if not sent_now:
                    found[key[1]] = self._taken.pop(key)  # taken over before
                    continue
                piece = self._result(worker, connection, place)
                if piece is None:
                    loaded["worker"] += len(given) - position
                    break
                found[key[1]] = piece
            else:
                self._over += 1
        self._taken.clear()
        report.used = len(found)
        report.shared = self._in_place if self._rooms else None
        report.loaded = {reason: n for reason, n in sorted(loaded.items()) if n}
        report.errors = dict(sorted(errors.items()))
        return found


@contextmanager
def _limited(worker: BaseProcess) -> Iterator[None]:
    """A read from or write to the worker inside waits at most ``ANSWER_SECONDS``: a worker that is
    stopped, not dead, reads nothing and would hold the driver once its pipe is full. It is killed
    then, which ends its pipe, so the call fails as it does for a worker that died."""
    timer = threading.Timer(ANSWER_SECONDS, worker.kill)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()  # the load phase may fork next


def _send(worker: BaseProcess, connection: Connection, message: object) -> bool:
    """Ask a worker; False if it has ended or does not read."""
    try:
        with _limited(worker):
            connection.send_bytes(json.dumps(message).encode())
    except OSError:
        return False
    return True


def _receive(
    worker: BaseProcess, connection: Connection, seconds: float | None = None
) -> bytes | None:
    """A worker's next answer; None if it has ended or does not answer."""
    try:
        if not connection.poll(ANSWER_SECONDS if seconds is None else seconds):
            return None
        with _limited(worker):
            return connection.recv_bytes()
    except (EOFError, OSError):
        return None


def _pieces(spans: list[EpisodeSpan], processes: int) -> list[tuple[int, int, int]]:
    """The Episodes to read as the loader's pieces: neighbours together, up to a piece's size."""
    size = sum(span.end - span.start for span in spans)
    most = max(parallel.MIN_PIECE_BYTES, size // (max(1, processes) * parallel.PIECES_PER_WORKER))
    pieces: list[tuple[int, int, int]] = []
    for span in spans:
        if pieces and pieces[-1][1] == span.start and span.start - pieces[-1][0] < most:
            pieces[-1] = (pieces[-1][0], span.end, pieces[-1][2])
        else:
            pieces.append((span.start, span.end, span.first))
    return pieces
