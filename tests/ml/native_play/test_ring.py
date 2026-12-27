"""The ring reader and writer with fake peers (ADR-034 I0, #1682)."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import mmap
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model.encoder import EncodedQuery, Encoder, Layout
from areneon_ml.native_play import ring as ring_module
from areneon_ml.native_play import ring_layout as rl
from areneon_ml.native_play.buckets import bucket_index, make_buckets
from areneon_ml.native_play.ring import (
    RingProtocolError,
    RingTimeout,
    ServiceRing,
    WorkerRing,
    ring_name,
    serve_once,
)

from tests.ml.model.support import TINY_ENCODER, game
from tests.ml.native_play.support import is_ring_fd, pool

WIDTHS = (16, 32, 64, 128, 384)
ROWS = 4
MAX_ROWS = 12


def make_params(halves: int = 2, layout: Layout | None = None) -> rl.RingParams:
    layout = layout or Encoder(game(), TINY_ENCODER).layout
    return rl.RingParams.for_layout(
        layout, "enc1:" + "cd" * 32, halves, tuple((w, ROWS) for w in WIDTHS), MAX_ROWS, 4
    )


class Pair:
    """A service ring and its worker, in one process (the eventfds are shared by number)."""

    def __init__(
        self,
        timeout: float = 5.0,
        service_pid: int | None = None,
        layout: Layout | None = None,
    ) -> None:
        self.layout = layout or Encoder(game(), TINY_ENCODER).layout
        self.params = make_params(layout=self.layout)
        self.name = ring_name(uuid.uuid4().hex, 0)
        self.service = ServiceRing(self.name, self.params, timeout)
        self.worker = WorkerRing(
            self.service.fd,
            self.params,
            self.service.req_fd,
            self.service.done_fd,
            timeout=timeout,
            service_pid=service_pid,
        )

    def close(self) -> None:
        self.service.stop()
        self.worker.mm.close()
        self.service.close()


@pytest.fixture
def pair() -> Iterator[Pair]:
    p = Pair()
    p.service.set_ready()
    yield p
    p.close()


def pick(role: str, count: int = 2) -> tuple[int, list[EncodedQuery]]:
    """Up to ``count`` pool queries of ``role`` sharing one bucket of ``make_buckets(WIDTHS)``."""
    buckets = make_buckets(WIDTHS, ROWS)
    by_bucket: dict[int, list[EncodedQuery]] = {}
    for q in pool():
        if q.kind == role and q.pending.shape[0] <= WIDTHS[-1]:
            by_bucket.setdefault(bucket_index(int(q.pending.shape[0]), buckets), []).append(q)
    index = min(i for i, qs in by_bucket.items() if len(qs) >= count)
    return index, by_bucket[index][:count]


def uniform(queries: list[EncodedQuery], width: int) -> torch.Tensor:
    out = torch.zeros(len(queries), width)
    for r, q in enumerate(queries):
        n = int(q.pending.shape[0])
        out[r, :n] = 1.0 / n
    return out


def same(a: EncodedQuery, b: EncodedQuery) -> bool:
    names = ("mon_cat", "mon_num", "field_cat", "field_num", "cand_cat", "cand_tok", "team_tok")
    return (
        all(torch.equal(getattr(a, n), getattr(b, n)) for n in (*names, "pending"))
        and a.kind == b.kind
        and a.n_own == b.n_own
    )


# -- round trip and the fake peers -----------------------------------------------------------


@pytest.mark.parametrize("role", ["battle", "preview"])
def test_round_trip_is_bit_equal(pair: Pair, role: str) -> None:
    bucket, queries = pick(role, 3)
    section = pair.worker.submit(1, role, bucket, queries)
    seen: list[EncodedQuery] = []

    def score(r: str, b: int, qs: list[EncodedQuery]) -> torch.Tensor:
        assert (r, b) == (role, bucket)
        seen.extend(qs)
        return uniform(qs, WIDTHS[b])

    assert serve_once(pair.service, pair.layout, score) == 1
    assert len(seen) == 3
    assert all(same(a, b) for a, b in zip(seen, queries, strict=True))
    answers = pair.worker.wait(section)
    for q, a in zip(queries, answers, strict=True):
        n = int(q.pending.shape[0])
        assert a.shape == (n,)
        assert torch.allclose(a, torch.full((n,), 1.0 / n))
    assert serve_once(pair.service, pair.layout, score) == 0  # nothing pending


def test_the_numbers_of_a_feature_set_make_the_round_trip() -> None:
    layout = replace(Encoder(game(), TINY_ENCODER).layout, cand_num=("mean", "max"))
    p = Pair(layout=layout)
    try:
        p.service.set_ready()
        bucket, plain = pick("battle", 2)
        queries = [
            replace(q, cand_num=torch.rand(int(q.pending.shape[0]), 2, 2) + i)
            for i, q in enumerate(plain)
        ]
        section = p.worker.submit(0, "battle", bucket, queries)
        seen: list[EncodedQuery] = []

        def score(r: str, b: int, qs: list[EncodedQuery]) -> torch.Tensor:
            seen.extend(qs)
            for q, want in zip(qs, queries, strict=True):
                assert q.cand_num is not None
                assert want.cand_num is not None
                assert torch.equal(q.cand_num, want.cand_num)
            return uniform(qs, WIDTHS[b])

        assert serve_once(p.service, p.layout, score) == 1
        assert len(p.worker.wait(section)) == len(seen) == 2
        with pytest.raises(RingProtocolError, match="lacks a buffer"):
            p.worker.submit(1, "battle", bucket, plain)
    finally:
        p.close()


def test_two_halves_and_two_roles_are_independent(pair: Pair) -> None:
    b0, q0 = pick("battle")
    p0, q1 = pick("preview")
    a = pair.worker.submit(0, "battle", b0, q0)
    b = pair.worker.submit(1, "preview", p0, q1)
    assert pair.service.poll() == sorted([a, b])
    serve_once(pair.service, pair.layout, lambda r, bk, qs: uniform(qs, WIDTHS[bk]))
    assert len(pair.worker.wait(a)) == 2
    assert len(pair.worker.wait(b)) == 2
    # a second round in the same section works: the sequence words advance by one
    pair.worker.submit(0, "battle", b0, q0)
    assert pair.service.req_seq(a) == 2


def test_object_is_an_anonymous_sealed_memfd() -> None:
    p = Pair()
    fd = p.service.fd
    assert os.readlink(f"/proc/self/fd/{fd}") == f"/memfd:{p.name} (deleted)"
    assert not [n for n in os.listdir("/dev/shm") if n.startswith(p.name)]  # nothing with a name
    seals = fcntl.fcntl(fd, ring_module.F_GET_SEALS)
    assert seals & ring_module.SEALS == ring_module.SEALS
    assert fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
    with pytest.raises(OSError, match="not permitted"):  # sealed: the size cannot change
        os.ftruncate(fd, 1)
    with pytest.raises(OSError, match="not permitted"):
        os.ftruncate(fd, os.fstat(fd).st_size + 1)
    p.close()
    assert not is_ring_fd(fd)


def test_a_refused_memfd_is_an_oserror() -> None:
    with pytest.raises(OSError, match="Invalid argument"):
        ring_module.memfd_create("bad", 0xFFFF0000)


def test_a_descriptor_that_is_not_a_sealed_ring_is_refused() -> None:
    p = Pair()
    try:
        loose = ring_module.memfd_create("loose")
        os.ftruncate(loose, len(p.params.image()))
        with pytest.raises(RingProtocolError, match="sealed"):
            WorkerRing(loose, p.params, p.service.req_fd, p.service.done_fd)
        os.close(loose)
        plain = ring_module.memfd_create(
            "plain", ring_module.MFD_CLOEXEC
        )  # no sealing allowed at all
        with pytest.raises(RingProtocolError, match="sealed"):
            WorkerRing(plain, p.params, p.service.req_fd, p.service.done_fd)
        os.close(plain)
        with pytest.raises(RingProtocolError, match="open descriptor"):
            WorkerRing(987654, p.params, p.service.req_fd, p.service.done_fd)
        with pytest.raises(RingProtocolError, match="not a memfd"):
            WorkerRing(p.service.req_fd, p.params, p.service.req_fd, p.service.done_fd)
        wrong = ring_module.memfd_create("wrong")
        os.ftruncate(wrong, 4096)  # sealed, but not the ring's size
        fcntl.fcntl(wrong, ring_module.F_ADD_SEALS, ring_module.SEALS)
        with pytest.raises(rl.RingFormatError):
            WorkerRing(wrong, p.params, p.service.req_fd, p.service.done_fd)
        empty = ring_module.memfd_create("empty")
        fcntl.fcntl(empty, ring_module.F_ADD_SEALS, ring_module.SEALS)
        with pytest.raises(RingProtocolError, match="too small"):
            WorkerRing(empty, p.params, p.service.req_fd, p.service.done_fd)
        os.close(wrong)
        os.close(empty)
    finally:
        p.close()


_RING_HOLDER = """
import subprocess, sys
sys.path.insert(0, sys.argv[1])
from areneon_ml.native_play.ring import ServiceRing
from tests.ml.native_play.test_ring import make_params
ring = ServiceRing(sys.argv[2], make_params())
worker = subprocess.Popen(["sleep", "60"], pass_fds=(ring.fd,))  # a worker holding the ring too
print(worker.pid, flush=True)
sys.stdin.read()
"""


def holds_ring(pid: int, label: str) -> bool:
    """Whether process ``pid`` holds a descriptor of the memfd labelled ``label``."""
    held = f"/proc/{pid}/fd"
    for fd in os.listdir(held):
        with contextlib.suppress(OSError):  # the listing's own descriptor is already gone
            if os.readlink(f"{held}/{fd}").startswith(f"/memfd:{label}"):
                return True
    return False


def test_a_killed_service_and_worker_leave_nothing_in_dev_shm() -> None:
    run = "7e57" + uuid.uuid4().hex[:12]
    name = ring_name(run, 0)
    ours = f"areneon-ring-{run}-"
    root = str(Path(__file__).resolve().parents[3])
    service = subprocess.Popen(
        [sys.executable, "-c", _RING_HOLDER, root, name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    worker = 0
    try:
        assert service.stdout is not None
        worker = int(service.stdout.readline())
        for pid in (service.pid, worker):
            assert holds_ring(pid, name)
        assert not [p for p in os.listdir("/dev/shm") if p.startswith(ours)]  # alive: no name
    finally:
        for pid in (worker, service.pid):
            if pid:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        service.wait()
    assert not [p for p in os.listdir("/dev/shm") if p.startswith(ours)]


def test_names_are_validated() -> None:
    assert ring_name("ab12", 3) == "areneon-ring-ab12-3"
    for run, index in (("AB", 0), ("", 0), ("g1", 0), ("a" * 33, 0), ("ab", -1)):
        with pytest.raises(RingProtocolError):
            ring_name(run, index)


# -- header mismatch ---------------------------------------------------------------------------


def test_header_mismatch_fails_closed() -> None:
    p = Pair()
    try:
        other = rl.RingParams(
            2, p.params.encoder_digest, p.params.halves, p.params.buckets,
            p.params.max_rows, p.params.slots, p.params.max_picks, p.params.strides,
        )  # fmt: skip
        with pytest.raises(rl.RingFormatError, match="expects"):
            WorkerRing(p.service.fd, other, p.service.req_fd, p.service.done_fd)
        p.service.mm[rl.H_LAYOUT_HASH] ^= 1  # a service with a damaged header
        with pytest.raises(rl.RingFormatError, match="hash"):
            WorkerRing(p.service.fd, p.params, p.service.req_fd, p.service.done_fd)
    finally:
        p.close()


# -- non-finite and out-of-range probabilities ---------------------------------------------------


@pytest.mark.parametrize("poison", [float("nan"), float("inf"), -0.5, 1.5])
def test_bad_probabilities_fail_the_attempt(pair: Pair, poison: float) -> None:
    bucket, queries = pick("battle")
    section = pair.worker.submit(0, "battle", bucket, queries)
    probs = uniform(queries, WIDTHS[bucket])
    probs[0, 0] = poison
    pair.service.complete(section, probs)
    with pytest.raises(RingProtocolError, match=r"finite|range"):
        pair.worker.wait(section)


def test_probability_past_the_candidates_fails(pair: Pair) -> None:
    bucket, queries = pick("battle")
    section = pair.worker.submit(0, "battle", bucket, queries)
    probs = uniform(queries, WIDTHS[bucket])
    probs[0, -1] = 0.1  # the bucket is wider than the row's candidates
    pair.service.complete(section, probs)
    with pytest.raises(RingProtocolError, match="past the candidates"):
        pair.worker.wait(section)


def test_service_error_status_and_shape_errors(pair: Pair) -> None:
    bucket, queries = pick("battle")
    section = pair.worker.submit(0, "battle", bucket, queries)
    with pytest.raises(RingProtocolError, match="shape"):
        pair.service.complete(section, torch.zeros(1, 1))
    with pytest.raises(RingProtocolError, match="shape"):
        pair.service.complete(section, uniform(queries, WIDTHS[bucket]).double())
    pair.service.fail(section)
    with pytest.raises(RingProtocolError, match="error"):
        pair.worker.wait(section)
    with pytest.raises(RingProtocolError, match="no pending"):
        pair.service.complete(section, uniform(queries, WIDTHS[bucket]))


def test_serve_once_fails_the_section_when_scoring_raises(pair: Pair) -> None:
    bucket, queries = pick("battle")
    section = pair.worker.submit(0, "battle", bucket, queries)

    def boom(r: str, b: int, qs: list[EncodedQuery]) -> torch.Tensor:
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        serve_once(pair.service, pair.layout, boom)
    with pytest.raises(RingProtocolError, match="error"):
        pair.worker.wait(section)


# -- wake timeout, the wake order and liveness -------------------------------------------------


def test_wake_timeout_fails_closed() -> None:
    p = Pair(timeout=0.2)
    try:
        bucket, queries = pick("battle")
        section = p.worker.submit(0, "battle", bucket, queries)
        started = time.monotonic()
        with pytest.raises(RingTimeout):
            p.worker.wait(section)
        assert time.monotonic() - started < 2
        with pytest.raises(RingTimeout, match="ready"):
            p.worker.wait_ready()  # the service never set ready
    finally:
        p.close()


def test_wake_before_the_wait_is_not_lost(pair: Pair) -> None:
    bucket, queries = pick("battle")
    pair.worker.submit(0, "battle", bucket, queries)  # publishes, then signals
    started = time.monotonic()
    assert pair.service.wait_request(timeout=5)
    assert time.monotonic() - started < 1


def test_word_is_re_read_after_the_drain(pair: Pair) -> None:
    """The wake was drained by someone else, the word is set: the waiter still sees it."""
    bucket, queries = pick("battle")
    pair.worker.submit(0, "battle", bucket, queries)
    os.eventfd_read(pair.service.req_fd)  # the stale wake is gone, the request is not
    assert pair.service.wait_request(timeout=1)


def test_eventfd_edges(pair: Pair) -> None:
    pair.service._drain(pair.service.req_fd)  # empty: nothing to read, no error
    os.eventfd_write(pair.service.req_fd, 0xFFFFFFFFFFFFFFFE)
    pair.service._signal(pair.service.req_fd)  # full: a wake is already pending, no error
    with pytest.raises(ring_module.RingPlatformError):
        ring_module.pidfd_open(-1)


def test_a_wake_without_a_request_is_not_progress(pair: Pair) -> None:
    os.eventfd_write(pair.service.req_fd, 1)
    started = time.monotonic()
    assert not pair.service.wait_request(timeout=0.3)
    assert 0.25 < time.monotonic() - started < 2  # the spurious wake did not extend the limit


def test_service_killed_is_detected_at_once() -> None:
    victim = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    p = Pair(timeout=30, service_pid=victim.pid)
    try:
        p.service.set_ready()
        bucket, queries = pick("battle")
        section = p.worker.submit(0, "battle", bucket, queries)
        threading.Timer(0.2, victim.kill).start()
        started = time.monotonic()
        with pytest.raises(RingProtocolError, match="exited"):
            p.worker.wait(section)
        assert time.monotonic() - started < 5  # not the 30 s wake timeout
    finally:
        victim.wait()
        p.close()


def test_final_answer_before_exit_is_still_seen() -> None:
    victim = subprocess.Popen([sys.executable, "-I", "-c", "pass"])
    victim.wait()
    with pytest.raises(RingProtocolError, match="not running"):
        Pair(service_pid=victim.pid)


def test_stopped_service_fails_the_waiter(pair: Pair) -> None:
    bucket, queries = pick("battle")
    section = pair.worker.submit(0, "battle", bucket, queries)
    pair.service.stop()
    with pytest.raises(RingProtocolError, match="stopped"):
        pair.worker.wait(section)
    with pytest.raises(RingProtocolError, match="stopped"):
        pair.worker.wait_ready()


def test_wait_ready_sees_ready_after_a_wake() -> None:
    p = Pair(timeout=5)
    try:

        def become_ready() -> None:
            p.service.set_ready()
            os.eventfd_write(p.service.done_fd, 1)

        threading.Timer(0.1, become_ready).start()
        p.worker.wait_ready()
    finally:
        p.close()


# -- protocol violations by a fake worker -------------------------------------------------------


def poke(p: Pair, section: int, field: int, fmt: str, value: int) -> None:
    struct.pack_into(fmt, p.service.mm, p.params.section_control(section) + field, value)


def test_sequence_and_row_violations_fail_closed(pair: Pair) -> None:
    bucket, queries = pick("battle")
    section = pair.worker.submit(0, "battle", bucket, queries)
    meta = pair.params.sections()[section].meta_offset

    def meta_set(row: int, index: int, value: int) -> None:
        struct.pack_into("<I", pair.service.mm, meta + 16 * row + 4 * index, value)

    saved = [pair.service.row_meta(section, 0)]
    for index, value, rule in (
        (0, 0, "candidate"),
        (0, WIDTHS[-1] + 1, "candidate"),
        (1, 0, "token"),
        (1, MAX_ROWS + 1, "token"),
        (2, 99, "token"),
        (3, 2, "flag"),
    ):
        meta_set(0, index, value)
        with pytest.raises(RingProtocolError, match=rule):
            pair.service.poll()
        meta_set(0, index, saved[0][index])
    assert pair.service.poll() == [section]
    poke(pair, section, rl.C_LIVE_ROWS, "<I", 0)
    with pytest.raises(RingProtocolError, match="live row"):
        pair.service.poll()
    poke(pair, section, rl.C_LIVE_ROWS, "<I", ROWS + 1)
    with pytest.raises(RingProtocolError, match="live row"):
        pair.service.poll()
    poke(pair, section, rl.C_REQ_SEQ, "<Q", 5)
    with pytest.raises(RingProtocolError, match="sequence"):
        pair.service.poll()
    poke(pair, section, rl.C_REQ_SEQ, "<Q", 0)
    poke(pair, section, rl.C_DONE_SEQ, "<Q", 3)
    with pytest.raises(RingProtocolError, match="sequence"):
        pair.service.poll()


def test_submit_refuses_misuse(pair: Pair) -> None:
    bucket, queries = pick("battle")
    with pytest.raises(RingProtocolError, match="between one row"):
        pair.worker.submit(0, "battle", bucket, [])
    with pytest.raises(RingProtocolError, match="between one row"):
        pair.worker.submit(0, "battle", bucket, queries * 3)
    with pytest.raises(RingProtocolError, match="not in the ring"):
        pair.worker.submit(5, "battle", bucket, queries)
    with pytest.raises(RingProtocolError, match="not in the ring"):
        pair.worker.submit(0, "league", bucket, queries)
    pair.worker.submit(0, "battle", bucket, queries)
    with pytest.raises(RingProtocolError, match="rewritten"):
        pair.worker.submit(0, "battle", bucket, queries)


def test_a_row_wider_than_its_section_is_refused(pair: Pair) -> None:
    wide = max((q for q in pool() if q.kind == "battle"), key=lambda q: q.pending.shape[0])
    assert wide.pending.shape[0] > WIDTHS[0]
    with pytest.raises(RingProtocolError, match="does not fit"):
        pair.worker.submit(0, "battle", 0, [wide])


def test_a_field_of_the_wrong_width_is_refused(pair: Pair) -> None:
    bucket, queries = pick("battle", 1)
    q = queries[0]
    bad = EncodedQuery(
        kind=q.kind, n_own=q.n_own, mon_cat=q.mon_cat, mon_num=q.mon_num,
        field_cat=q.field_cat[:-1], field_num=q.field_num, cand_cat=q.cand_cat,
        cand_tok=q.cand_tok, team_tok=q.team_tok, pending=q.pending,
    )  # fmt: skip
    with pytest.raises(RingProtocolError, match="does not fit"):
        pair.worker.submit(0, "battle", bucket, [bad])


def test_close_releases_everything() -> None:
    victim = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(5)"])
    p = Pair(service_pid=victim.pid)
    p.service.stop()
    p.worker.close()
    p.service.close()
    victim.kill()
    victim.wait()


# -- pidfd, platform, cleanup, names, close --------------------------------------------------


def test_pidfd_uses_os_when_present_and_maps_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "pidfd_open", lambda pid: 77, raising=False)
    assert ring_module.pidfd_open(1) == 77

    def gone(pid: int) -> int:
        raise ProcessLookupError

    monkeypatch.setattr(os, "pidfd_open", gone, raising=False)
    with pytest.raises(RingProtocolError, match="not running"):
        ring_module.pidfd_open(1)

    def refused(pid: int) -> int:
        raise PermissionError

    monkeypatch.setattr(os, "pidfd_open", refused, raising=False)
    with pytest.raises(ring_module.RingPlatformError, match="refused"):
        ring_module.pidfd_open(1)


@pytest.mark.parametrize(
    ("result", "error", "match"),
    [
        (-errno.ESRCH, RingProtocolError, "not running"),
        (-errno.ENOSYS, ring_module.RingPlatformError, "refused"),
        (-errno.EPERM, ring_module.RingPlatformError, "refused"),
        (-errno.EINVAL, ring_module.RingPlatformError, "refused"),
    ],
)
def test_pidfd_fallback_maps_errnos(
    monkeypatch: pytest.MonkeyPatch, result: int, error: type[Exception], match: str
) -> None:
    if hasattr(os, "pidfd_open"):
        monkeypatch.delattr(os, "pidfd_open")
    monkeypatch.setattr(ring_module, "_syscall_pidfd", lambda pid: result)
    with pytest.raises(error, match=match):
        ring_module.pidfd_open(1)


def test_pidfd_fallback_opens_a_real_descriptor(monkeypatch: pytest.MonkeyPatch) -> None:
    if hasattr(os, "pidfd_open"):
        monkeypatch.delattr(os, "pidfd_open")
    fd = ring_module.pidfd_open(os.getpid())
    os.close(fd)
    assert ring_module._syscall_pidfd(-1) == -errno.EINVAL


def test_non_x86_machines_are_refused() -> None:
    ring_module._require_tso("x86_64")
    for machine in ("aarch64", "arm64", "riscv64"):
        with pytest.raises(ring_module.RingPlatformError, match="x86-64"):
            ring_module._require_tso(machine)


@pytest.mark.parametrize("failing", ["ftruncate", "mmap", "seal"])
def test_a_failed_create_closes_everything(monkeypatch: pytest.MonkeyPatch, failing: str) -> None:
    made: list[int] = []
    real_eventfd, real_memfd = os.eventfd, ring_module.memfd_create

    def record(*args: int) -> int:
        fd = real_eventfd(*args)
        made.append(fd)
        return fd

    def record_memfd(*args: Any) -> int:
        fd = real_memfd(*args)
        made.append(fd)
        return fd

    monkeypatch.setattr(os, "eventfd", record)
    monkeypatch.setattr(ring_module, "memfd_create", record_memfd)
    boom = OSError(errno.ENOSPC, "full")
    if failing == "ftruncate":
        monkeypatch.setattr(os, "ftruncate", lambda *a: (_ for _ in ()).throw(boom))
    elif failing == "mmap":
        monkeypatch.setattr(mmap, "mmap", lambda *a, **k: (_ for _ in ()).throw(boom))
    else:
        monkeypatch.setattr(fcntl, "fcntl", lambda *a: (_ for _ in ()).throw(boom))
    name = ring_name(uuid.uuid4().hex, 0)
    with pytest.raises(OSError, match="full"):
        ServiceRing(name, make_params())
    assert len(made) == 3
    for fd in made:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fd)


@pytest.mark.parametrize(
    "name",
    ["../etc/passwd", "areneon-ring-ab-0/..", "areneon-ring-AB-0", "x", "areneon-ring-ab-", ""],
)
def test_labels_are_checked(name: str) -> None:
    with pytest.raises(RingProtocolError, match="ring name"):
        ServiceRing(name, make_params())


def test_a_closed_ring_refuses_access() -> None:
    p = Pair()
    p.service.stop()
    p.worker.close()
    p.worker.close()  # idempotent
    for call in (
        lambda: p.worker.service_state,
        lambda: p.worker.tensors_of(0),
        lambda: p.worker.view(0, 1, "int64"),
        lambda: p.worker.probability_view(0),
    ):
        with pytest.raises(RingProtocolError, match="closed"):
            call()
    p.service.close()


# -- leaks on a failed construction ------------------------------------------------------------


def test_a_failed_image_write_closes_the_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    class Mapping:
        def __setitem__(self, key: object, value: object) -> None:
            raise OSError(errno.EIO, "io")

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(mmap, "mmap", lambda *a, **k: Mapping())
    name = ring_name(uuid.uuid4().hex, 0)
    with pytest.raises(OSError, match="io"):
        ServiceRing(name, make_params())
    assert closed == [True]


@pytest.mark.parametrize("failure", ["open", "mismatch"])
def test_a_failed_worker_open_closes_the_pidfd(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    victim = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"])
    opened: list[int] = []
    real = ring_module.pidfd_open

    def record(pid: int) -> int:
        fd = real(pid)
        opened.append(fd)
        return fd

    monkeypatch.setattr(ring_module, "pidfd_open", record)
    p: Pair | None = None
    try:
        if failure == "open":
            with pytest.raises(RingProtocolError, match="memfd"):
                WorkerRing(0, make_params(), 0, 0, service_pid=victim.pid)
        else:
            p = Pair()
            other = rl.RingParams(
                2, p.params.encoder_digest, p.params.halves, p.params.buckets,
                p.params.max_rows, p.params.slots, p.params.max_picks, p.params.strides,
            )  # fmt: skip
            with pytest.raises(rl.RingFormatError):
                WorkerRing(p.service.fd, other, 0, 0, service_pid=victim.pid)
        assert len(opened) == 1
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(opened[0])
    finally:
        victim.kill()
        victim.wait()
        if p is not None:
            p.close()
