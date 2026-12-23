"""Reader and writer of the ``ring/1`` shared-memory object.

``ServiceRing`` is the inference service's side: it creates the object as an anonymous memfd (no
name in ``/dev/shm``, so a killed process leaves nothing behind; the descriptor is sealed against
resizing and handed to the worker by inheritance) and the eventfd pair, finds published
half-waves, reads their rows as ``EncodedQuery`` through the existing
``ArenaQuerySource`` and answers with probabilities. ``WorkerRing`` is the worker's side, used here
as the fake peer of the tests (the real worker is Rust and codes against the same spec,
``docs/architecture/native-inference-ring.md``).

Every violation of the spec raises ``RingProtocolError`` (or ``RingTimeout``), with a message that
states a rule and no value. Ordering: the writer fills data, then stores the sequence word; on the
hardware this runs on (x86-64, total store order) the plain stores of ``struct.pack_into`` in that
order are the release/acquire pair of the spec. A wake is only a hint; the control words are the
truth.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import mmap
import os
import platform
import re
import select
import struct
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from areneon_ml.model.encoder import EncodedQuery, Layout
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play.arena import ArenaQuerySource
from areneon_ml.native_play.host import RowInfo
from areneon_ml.native_play.ring_layout import RingFormatError, RingParams, Section

DEFAULT_TIMEOUT_SECONDS = 30.0
# memfd_create(2) and the seal commands, by their Linux numbers: the Python builds this runs on
# (python-build-standalone) lack ``os.memfd_create`` and the ``fcntl`` seal constants.
SYS_MEMFD_CREATE = 319  # x86-64 (this module refuses every other machine)
MFD_CLOEXEC = 0x1
MFD_ALLOW_SEALING = 0x2
F_ADD_SEALS = 1033
F_GET_SEALS = 1034
F_SEAL_SEAL = 0x1
F_SEAL_SHRINK = 0x2
F_SEAL_GROW = 0x4
SEALS = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL  # no resize, no more seals
RUN_ID = re.compile(r"^[0-9a-f]{1,32}$")
FLAG_PREVIEW = 1
_NP: dict[str, tuple[Any, torch.dtype]] = {
    "int64": (ctypes.c_int64, torch.int64),
    "float32": (ctypes.c_float, torch.float32),
}


class RingProtocolError(RingFormatError):
    """A peer broke the ring protocol (the message states the rule)."""


class RingTimeout(RingProtocolError):
    """No progress within the wake timeout."""


SYS_PIDFD_OPEN = 434  # the same number on x86-64 and aarch64 (the unified syscall table)


class RingPlatformError(RingProtocolError):
    """The machine or kernel cannot give what the ring needs (the message states the rule)."""


def _syscall_pidfd(pid: int) -> int:
    """``pidfd_open`` by syscall: the descriptor, or ``-errno``."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_uint]
    libc.syscall.restype = ctypes.c_long
    fd = int(libc.syscall(SYS_PIDFD_OPEN, pid, 0))
    return fd if fd >= 0 else -ctypes.get_errno()


def pidfd_open(pid: int) -> int:
    """A pollable descriptor of a process (Linux 5.3+).

    Uses ``os.pidfd_open`` when this Python has it and the raw syscall otherwise. A process that
    does not exist is ``RingProtocolError``; any other failure (no syscall, no permission, a bad
    pid) is ``RingPlatformError``.
    """
    if hasattr(os, "pidfd_open"):
        try:
            return os.pidfd_open(pid)
        except ProcessLookupError:
            raise RingProtocolError("the service process is not running") from None
        except OSError:
            raise RingPlatformError("the kernel refused a pidfd for the service process") from None
    result = _syscall_pidfd(pid)
    if result >= 0:
        return result
    if -result == errno.ESRCH:
        raise RingProtocolError("the service process is not running")
    raise RingPlatformError("the kernel refused a pidfd for the service process")


def memfd_create(label: str, flags: int = MFD_CLOEXEC | MFD_ALLOW_SEALING) -> int:
    """An anonymous in-memory file (``memfd_create(2)``): the descriptor.

    It has no name in any directory: it lives while a process holds the descriptor or a mapping
    of it, so a killed process leaves nothing behind. ``label`` shows in ``/proc/<pid>/fd``.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_uint]
    libc.syscall.restype = ctypes.c_long
    fd = int(libc.syscall(SYS_MEMFD_CREATE, label.encode(), flags))
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


def _require_tso(machine: str) -> None:
    """The ring's release/acquire pairs are plain stores in the order written: x86-64 only."""
    if machine not in ("x86_64", "AMD64"):
        raise RingPlatformError(
            "ring/1 in Python relies on x86-64 store ordering; this machine is not x86-64"
        )


_require_tso(platform.machine())


NAME = re.compile(r"^areneon-ring-[0-9a-f]{1,32}-[0-9]{1,9}$")


def check_name(name: str) -> str:
    """The object's label, if it is exactly what ``ring_name`` makes (no ``/``, no ``..``)."""
    if not NAME.match(name):
        raise RingProtocolError("a ring name must be areneon-ring-<hex run id>-<worker index>")
    return name


def ring_name(run_id: str, index: int) -> str:
    """``areneon-ring-<run id>-<worker index>``, the label of a ring's memfd (it shows in
    ``/proc/<pid>/fd``); the run id is lowercase hex, at most 32 chars."""
    if not RUN_ID.match(run_id) or index < 0:
        raise RingProtocolError("a ring name needs a lowercase hex run id and a worker index")
    return f"areneon-ring-{run_id}-{index}"


class _Ring:
    def __init__(self, mm: mmap.mmap, params: RingParams, req_fd: int, done_fd: int) -> None:
        self.mm = mm
        self.params = params
        self.sections = params.sections()
        self.req_fd = req_fd
        self.done_fd = done_fd
        self.pidfd: int | None = None
        self.owned_fds: tuple[int, ...] = ()  # descriptors beside the eventfds this end closes
        self.closed = False
        holder = ctypes.c_char.from_buffer(mm)
        self.base = ctypes.addressof(holder)
        del holder  # the address stays valid for the mapping; the buffer export is released

    # -- control words ----------------------------------------------------------------------

    def _live(self) -> None:
        if self.closed:
            raise RingProtocolError("the ring is closed")

    def _u32(self, offset: int) -> int:
        self._live()
        return int(struct.unpack_from("<I", self.mm, offset)[0])

    def _u64(self, offset: int) -> int:
        self._live()
        return int(struct.unpack_from("<Q", self.mm, offset)[0])

    def _set(self, fmt: str, offset: int, *values: int) -> None:
        self._live()
        struct.pack_into(fmt, self.mm, offset, *values)

    @property
    def service_state(self) -> int:
        return self._u32(self.params.control_offset() + rl.G_SERVICE_STATE)

    def section_index(self, half: int, role: str, bucket: int) -> int:
        if not (0 <= half < self.params.halves and 0 <= bucket < len(self.params.buckets)):
            raise RingProtocolError("a half-wave or bucket is not in the ring")
        if role not in rl.ROLE_ORDER:
            raise RingProtocolError("a role is not in the ring")
        return self.params.section_index(half, rl.ROLE_ORDER.index(role), bucket)

    def req_seq(self, i: int) -> int:
        return self._u64(self.params.section_control(i) + rl.C_REQ_SEQ)

    def done_seq(self, i: int) -> int:
        return self._u64(self.params.section_control(i) + rl.C_DONE_SEQ)

    def live_rows(self, i: int) -> int:
        return self._u32(self.params.section_control(i) + rl.C_LIVE_ROWS)

    def status(self, i: int) -> int:
        return self._u32(self.params.section_control(i) + rl.C_STATUS)

    def row_meta(self, i: int, row: int) -> tuple[int, int, int, int]:
        offset = self.sections[i].meta_offset + rl.ROW_META_SIZE * row
        a, b, c, d = struct.unpack_from("<IIII", self.mm, offset)
        return int(a), int(b), int(c), int(d)

    # -- eventfds -----------------------------------------------------------------------------

    @staticmethod
    def _signal(fd: int) -> None:
        try:
            os.eventfd_write(fd, 1)
        except BlockingIOError:  # the counter is full: a wake is already pending
            return

    @staticmethod
    def _drain(fd: int) -> None:
        try:
            os.eventfd_read(fd)
        except BlockingIOError:
            return

    @staticmethod
    def _await(
        fd: int,
        check: Callable[[], bool],
        timeout: float,
        pidfd: int | None = None,
    ) -> bool:
        """Wait for ``check()`` in the spec's wake order; ``False`` on a timeout.

        (a) test the control word first; (b) block on the eventfd (and the peer's pidfd) with the
        remaining time; (c) drain the eventfd; (d) test again. A wake that landed before (b)
        leaves the eventfd readable, so it is never lost. A readable pidfd means the peer exited:
        it raises after one last look at the word, so a final answer is still seen.
        """
        deadline = time.monotonic() + timeout
        while True:
            if check():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            fds = [fd] if pidfd is None else [fd, pidfd]
            ready, _, _ = select.select(fds, [], [], remaining)
            if fd in ready:
                _Ring._drain(fd)
            if check():
                return True
            if pidfd is not None and pidfd in ready:
                raise RingProtocolError("the service process exited")

    # -- tensors ------------------------------------------------------------------------------

    def tensors_of(self, section: int) -> list[tuple[str, str, int, int, int, str]]:
        """The section as an arena: ``(name, dtype, address, capacity, stride, per)`` per buffer."""
        self._live()
        s = self.sections[section]
        out = []
        for (name, dtype, per), stride, (offset, values) in zip(
            rl.table_of(self.params.strides),
            self.params.strides,
            s.tensor_blocks(self.params.strides),
            strict=True,
        ):
            out.append((name, dtype, self.base + offset, values, stride, per))
        return out

    def view(self, address: int, values: int, dtype: str) -> torch.Tensor:
        self._live()
        ctype, torch_dtype = _NP[dtype]
        array = (ctype * values).from_address(address)
        return torch.frombuffer(array, dtype=torch_dtype)

    def probability_view(self, i: int) -> torch.Tensor:
        s = self.sections[i]
        return self.view(self.base + s.probs_offset, s.rows * s.max_candidates, "float32").view(
            s.rows, s.max_candidates
        )

    def close(self) -> None:
        """Unmap and close. Every tensor view taken from this ring (``view``, ``tensors_of``,
        the queries ``serve_once`` read) points into the mapping and must not be used after this;
        the ring's own accessors refuse (``RingProtocolError``)."""
        if self.closed:
            return
        self.closed = True
        self.mm.close()
        if self.pidfd is not None:
            os.close(self.pidfd)
        for fd in {self.req_fd, self.done_fd, *self.owned_fds}:
            with contextlib.suppress(OSError):
                os.close(fd)


class ServiceRing(_Ring):
    """The service's end of one worker's ring."""

    def __init__(self, name: str, params: RingParams, timeout: float = DEFAULT_TIMEOUT_SECONDS):
        label = check_name(name)
        fd = memfd_create(label)
        self.timeout = timeout
        self.fd = fd
        fds: list[int] = []
        mm: mmap.mmap | None = None
        try:
            fds = [os.eventfd(0, os.EFD_NONBLOCK), os.eventfd(0, os.EFD_NONBLOCK)]
            image = params.image()
            os.ftruncate(fd, len(image))
            mm = mmap.mmap(fd, len(image))
            mm[:] = bytes(image)
            fcntl.fcntl(fd, F_ADD_SEALS, SEALS)
        except BaseException:
            if mm is not None:
                mm.close()
            for each in (*fds, fd):
                os.close(each)
            raise
        super().__init__(mm, params, fds[0], fds[1])
        self.owned_fds = (fd,)

    def set_ready(self) -> None:
        self._set("<I", self.params.control_offset() + rl.G_SERVICE_STATE, rl.SERVICE_READY)

    def stop(self) -> None:
        """Mark the service stopped and wake the worker."""
        self._set("<I", self.params.control_offset() + rl.G_SERVICE_STATE, rl.SERVICE_STOPPED)
        self._signal(self.done_fd)

    def wait_request(self, timeout: float | None = None) -> bool:
        """Block until the worker's wake; ``False`` on a timeout. The caller then calls ``poll``."""
        return self._await(
            self.req_fd, lambda: bool(self._pending()), self.timeout if timeout is None else timeout
        )

    def poll(self) -> list[int]:
        """The sections holding a published, unanswered request, validated."""
        return self._pending()

    def _pending(self) -> list[int]:
        out: list[int] = []
        for i, s in enumerate(self.sections):
            req, done = self.req_seq(i), self.done_seq(i)
            if done > req or req - done > 1:
                raise RingProtocolError("a sequence word moved by more than one")
            if req == done:
                continue
            live = self.live_rows(i)
            if not 1 <= live <= s.rows:
                raise RingProtocolError("a half-wave's live row count does not fit its section")
            for r in range(live):
                candidates, mon_rows, n_own, flags = self.row_meta(i, r)
                if not 1 <= candidates <= s.max_candidates:
                    raise RingProtocolError("a row's candidate count does not fit its bucket")
                if not 1 <= mon_rows <= self.params.max_rows or n_own > mon_rows:
                    raise RingProtocolError("a row's token rows do not fit the ring")
                if flags & ~FLAG_PREVIEW:
                    raise RingProtocolError("a row sets a reserved flag")
            out.append(i)
        return out

    def rows(self, section: int) -> list[RowInfo]:
        """The published rows of ``section`` as the arena reader's ``RowInfo``s."""
        s = self.sections[section]
        out = []
        for r in range(self.live_rows(section)):
            candidates, mon_rows, n_own, flags = self.row_meta(section, r)
            out.append(
                RowInfo(
                    role=rl.ROLE_ORDER[s.role],
                    bucket=s.bucket,
                    slot=r,
                    seat=0,
                    request_seq=self.req_seq(section),
                    candidates=candidates,
                    offset=r * s.max_candidates,
                    ordinal=r,
                    mon_rows=mon_rows,
                    n_own=n_own,
                    preview=bool(flags & FLAG_PREVIEW),
                )
            )
        return out

    def query_source(self, layout: Layout) -> ArenaQuerySource:
        """The arena reader over this ring; its ``half`` argument is the section index."""
        return ArenaQuerySource(
            self.tensors_of, layout, self.params.max_picks, self.params.max_rows
        )

    def complete(self, section: int, probabilities: torch.Tensor) -> None:
        """Write ``[live, width]`` float32 probabilities, then publish ``done_seq``."""
        s = self.sections[section]
        live = self.live_rows(section)
        req = self.req_seq(section)
        if req == self.done_seq(section):
            raise RingProtocolError("an answer for a section with no pending request")
        if probabilities.dtype != torch.float32 or tuple(probabilities.shape) != (
            live,
            s.max_candidates,
        ):
            raise RingProtocolError("the answer is not float32 with the half-wave's shape")
        self.probability_view(section)[:live] = probabilities
        self._publish(section, rl.STATUS_OK)

    def fail(self, section: int) -> None:
        """Answer with the error status: the worker fails its attempt."""
        self._publish(section, rl.STATUS_ERROR)

    def _publish(self, section: int, status: int) -> None:
        control = self.params.section_control(section)
        self._set("<I", control + rl.C_STATUS, status)
        self._set("<Q", control + rl.C_DONE_SEQ, self.req_seq(section))
        self._signal(self.done_fd)


def require_sealed(fd: int) -> None:
    """Fail closed unless ``fd`` is a memfd sealed against shrinking, growing and more seals."""
    try:
        target = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        raise RingProtocolError("the ring descriptor is not an open descriptor") from None
    if not target.startswith("/memfd:"):
        raise RingProtocolError("the ring descriptor is not a memfd")
    seals = int(fcntl.fcntl(fd, F_GET_SEALS))
    if seals & SEALS != SEALS:
        raise RingProtocolError("the ring descriptor is not sealed against resizing")


class WorkerRing(_Ring):
    """The worker's end (the tests' fake peer): maps the service's memfd, asks for answers.

    ``fd`` stays the caller's: it is mapped and not closed here."""

    def __init__(  # noqa: PLR0913
        self,
        fd: int,
        expect: RingParams,
        req_fd: int,
        done_fd: int,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        service_pid: int | None = None,
    ) -> None:
        pidfd: int | None = None
        if service_pid is not None:
            pidfd = pidfd_open(service_pid)
        try:
            require_sealed(fd)
            if os.fstat(fd).st_size < rl.HEADER_SIZE:
                raise RingProtocolError("the ring object is too small to be a ring")
            mm = mmap.mmap(fd, 0)
            try:
                params = rl.parse_ring(mm[:], expect)
            except RingFormatError:
                mm.close()
                raise
        except BaseException:
            if pidfd is not None:
                os.close(pidfd)
            raise
        super().__init__(mm, params, req_fd, done_fd)
        self.pidfd = pidfd
        self.timeout = timeout

    def wait_ready(self) -> None:
        def settled() -> bool:
            return self.service_state != rl.SERVICE_STARTING

        if not self._await(self.done_fd, settled, self.timeout, self.pidfd):
            raise RingTimeout("the service did not become ready in time")
        if self.service_state != rl.SERVICE_READY:
            raise RingProtocolError("the service stopped")

    def submit(self, half: int, role: str, bucket: int, queries: Sequence[EncodedQuery]) -> int:
        """Write the rows, publish the request and wake the service; the section index."""
        i = self.section_index(half, role, bucket)
        s = self.sections[i]
        if self.req_seq(i) != self.done_seq(i):
            raise RingProtocolError("a section is rewritten before its answer arrived")
        if not 1 <= len(queries) <= s.rows:
            raise RingProtocolError("a half-wave needs between one row and the section's rows")
        blocks = {
            name: (self.base + offset, values, dtype, stride)
            for (name, dtype, _), stride, (offset, values) in zip(
                rl.table_of(self.params.strides),
                self.params.strides,
                s.tensor_blocks(self.params.strides),
                strict=True,
            )
        }
        for r, q in enumerate(queries):
            self._write_row(i, r, q, blocks)
        control = self.params.section_control(i)
        self._set("<I", control + rl.C_LIVE_ROWS, len(queries))
        self._set("<Q", control + rl.C_REQ_SEQ, self.req_seq(i) + 1)
        self._signal(self.req_fd)
        return i

    def _write_row(
        self, i: int, r: int, q: EncodedQuery, blocks: dict[str, tuple[int, int, str, int]]
    ) -> None:
        s = self.sections[i]
        count, mon_rows = int(q.pending.shape[0]), int(q.mon_cat.shape[0])
        if not 1 <= count <= s.max_candidates or not 1 <= mon_rows <= self.params.max_rows:
            raise RingProtocolError("a row does not fit its section")
        flags = FLAG_PREVIEW if q.kind == "preview" else 0
        self._set("<IIII", s.meta_offset + rl.ROW_META_SIZE * r, count, mon_rows, q.n_own, flags)

        def put(name: str, start: int, data: torch.Tensor) -> None:
            address, values, dtype, stride = blocks[name]
            flat = data.reshape(-1)
            if start + flat.numel() > values or (
                name.startswith("field") and flat.numel() != stride
            ):
                raise RingProtocolError("a row does not fit its section")
            self.view(address, values, dtype)[start : start + flat.numel()] = flat

        table = rl.table_of(self.params.strides)
        strides = dict(zip((n for n, _, _ in table), self.params.strides, strict=True))
        put("mon_cat", r * strides["mon_cat"], q.mon_cat)
        put("mon_num", r * strides["mon_num"], q.mon_num)
        put("field_cat", r * strides["field_cat"], q.field_cat)
        put("field_num", r * strides["field_num"], q.field_num)
        base = r * s.max_candidates
        for name in (n for n, _, per in table if per == "candidate"):
            data = getattr(q, name)
            if data is None:
                raise RingProtocolError("a row lacks a buffer its ring has")
            put(name, base * strides[name], data)

    def wait(self, section: int) -> list[torch.Tensor]:
        """The answer of a submitted half-wave: one float32 vector per row, validated."""

        def answered() -> bool:
            return self.done_seq(section) == self.req_seq(section) or (
                self.service_state == rl.SERVICE_STOPPED
            )

        if not self._await(self.done_fd, answered, self.timeout, self.pidfd):
            raise RingTimeout("the service did not answer within the wake timeout")
        if self.done_seq(section) != self.req_seq(section):
            raise RingProtocolError("the service stopped with a request pending")
        if self.status(section) != rl.STATUS_OK:
            raise RingProtocolError("the service reported an error for the half-wave")
        block = self.probability_view(section)
        out: list[torch.Tensor] = []
        for r in range(self.live_rows(section)):
            n = self.row_meta(section, r)[0]
            row = block[r].clone()
            if not bool(torch.isfinite(row).all()):
                raise RingProtocolError("a probability is not finite")
            if bool((row < 0).any() or (row > 1).any()) or bool((row[n:] != 0).any()):
                raise RingProtocolError("probabilities are out of range or past the candidates")
            out.append(row[:n])
        return out


def serve_once(
    ring: ServiceRing,
    layout: Layout,
    score: Callable[[str, int, list[EncodedQuery]], torch.Tensor],
) -> int:
    """Answer every published section with ``score(role, bucket, queries) -> [n, width]``."""
    source = ring.query_source(layout)
    served = 0
    for i in ring.poll():
        s = ring.sections[i]
        queries = source.queries(i, ring.rows(i))
        try:
            probabilities: Any = score(rl.ROLE_ORDER[s.role], s.bucket, queries)
        except Exception:
            ring.fail(i)
            raise
        ring.complete(i, probabilities)
        served += 1
    return served


__all__ = [
    "RingProtocolError",
    "RingTimeout",
    "Section",
    "ServiceRing",
    "WorkerRing",
    "ring_name",
    "serve_once",
]
