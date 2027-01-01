"""The inference service on the CPU twin with fake workers (ADR-034 I0/I2, #1682)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.checkpoint.files import CheckpointFileError, checkpoint_bytes, write_checkpoint
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import PolicyNetwork, init_network
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import ring_layout, rinv, setup, startup_cache, wave_host
from areneon_ml.native_play import service as service_module
from areneon_ml.native_play.buckets import bucket_index, make_buckets
from areneon_ml.native_play.host import RinvFailed
from areneon_ml.native_play.ring import RingProtocolError, ServiceRing, WorkerRing
from areneon_ml.native_play.service import InferenceService, ServiceError
from areneon_ml.native_play.startup_cache import CROSS_PROBE_CHECKS, weights_digest
from areneon_ml.worker.checkpoints import CheckpointError

from tests.ml.model.support import TINY_MODEL, game
from tests.ml.native_play.support import (
    is_ring_fd,
    networks,
    new_run_id,
    pool,
    tiny_config,
)

WIDTHS = (16, 32, 64, 128, 384)
ROWS = 4
CPU = torch.device("cpu")


def other_networks(seed: int = 99) -> dict[str, PolicyNetwork]:
    return {
        role: init_network(role, game(), TINY_MODEL, seed + n)
        for n, role in enumerate(("preview", "battle"))
    }


def make_service(  # noqa: PLR0913, PLR0917
    workers: int = 1,
    nets: dict[str, PolicyNetwork] | None = None,
    mix: bool = True,
    stdio_base: int | None = None,
    device: torch.device = CPU,
    calls_ahead: int = 1,
) -> InferenceService:
    nets = nets if nets is not None else networks()
    return InferenceService(
        nets,
        setup.fillers(nets, game()),
        game(),
        run_id=new_run_id(),
        workers=workers,
        device=device,
        rows=ROWS,
        widths=WIDTHS,
        timeout=5,
        mix_workers=mix,
        stdio_base=stdio_base,
        calls_ahead=calls_ahead,
    )


def oracle(service: InferenceService) -> None:
    """Make the forward row-invariant by construction (each row alone), so the gather, the
    replay plan and the scatter are tested apart from the CPU's batch-dependent rounding. The
    card's own row invariance is R-inv's and gate G-s's measurement."""
    real = service.inference.forward_rows

    def per_row(role: str, index: int, queries: Any) -> Any:
        parts = [real(role, index, [q]) for q in queries]
        return tuple(torch.cat([p[i] for p in parts]) for i in range(3))

    service.inference.forward_rows = per_row  # type: ignore[method-assign]


def wave_host_ports() -> Any:
    return wave_host.DEFAULT_PORTS


def attach(service: InferenceService, index: int = 0) -> WorkerRing:
    ring = service.rings[index]
    return WorkerRing(ring.fd, service.params, ring.req_fd, ring.done_fd, timeout=5)


def bucket_queries(role: str, count: int, skip: int = 0) -> tuple[int, list[EncodedQuery]]:
    buckets = make_buckets(WIDTHS, ROWS)
    by: dict[int, list[EncodedQuery]] = {}
    for q in pool():
        if q.kind == role and q.pending.shape[0] <= WIDTHS[-1]:
            by.setdefault(bucket_index(int(q.pending.shape[0]), buckets), []).append(q)
    index = min(i for i, qs in by.items() if len(qs) >= count + skip)
    return index, by[index][skip : skip + count]


def digest(answers: list[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for a in answers:
        h.update(rinv.tensor_bytes(a))
    return h.hexdigest()


@pytest.fixture
def service() -> Any:
    s = make_service()
    s.set_ready()
    yield s
    s.stop()


# -- weights --------------------------------------------------------------------------------


def test_reload_is_a_copy_into_the_captured_storage_and_equals_a_fresh_capture(
    service: Any,
) -> None:
    bucket, queries = bucket_queries("battle", 3)
    before = service.inference.forward_rows("battle", bucket, queries)
    pointers = {
        role: {n: t.data_ptr() for n, t in net.state_dict().items()}
        for role, net in service.inference._networks.items()
    }
    fresh_nets = other_networks()
    service.reload(fresh_nets)
    after = service.inference.forward_rows("battle", bucket, queries)
    fresh = make_service(1, fresh_nets)
    try:
        expected = fresh.inference.forward_rows("battle", bucket, queries)
    finally:
        fresh.stop()
    for got, want in zip(after, expected, strict=True):
        assert torch.equal(got, want)
    assert not torch.equal(after[0], before[0])  # the weights really changed
    assert pointers == {
        role: {n: t.data_ptr() for n, t in net.state_dict().items()}
        for role, net in service.inference._networks.items()
    }


def test_a_reload_that_changes_the_configuration_is_refused(service: Any) -> None:
    bigger = TINY_MODEL.__class__(
        encoder=TINY_MODEL.encoder, d_model=32, n_layers=1, n_heads=2, d_ff=32
    )
    nets = {r: init_network(r, game(), bigger, 3) for r in ("preview", "battle")}
    with pytest.raises(ServiceError, match="configuration"):
        service.reload(nets)
    with pytest.raises(ServiceError, match="configuration"):
        service.reload({"battle": networks()["battle"]})


# -- serving: R-inv across workers, S = 1 versus S = 3 -------------------------------------------


def drive(
    service: InferenceService,
    workers: list[WorkerRing],
    work: list[tuple[int, str, int, list[EncodedQuery]]],
) -> list[list[torch.Tensor]]:
    """Each worker submits its item (half, role, bucket, queries); one serve step; all wait."""
    sections = [w.submit(h, r, b, qs) for w, (h, r, b, qs) in zip(workers, work, strict=True)]
    served = 0
    while served < len(workers):
        served += service.serve_step(timeout=1)
    return [w.wait(s) for w, s in zip(workers, sections, strict=True)]


def test_rows_of_two_workers_in_one_replay_give_each_row_its_own_answer() -> None:
    bucket, queries = bucket_queries("battle", 4)
    a, b = queries[:2], queries[2:]
    service = make_service(2)
    oracle(service)
    try:
        service.set_ready()
        w0, w1 = attach(service, 0), attach(service, 1)
        alone = [service.inference.forward_rows("battle", bucket, [q])[2][0] for q in queries]

        together = drive(service, [w0, w1], [(0, "battle", bucket, a), (0, "battle", bucket, b)])
        replays_together = service.replays_served
        assert replays_together == 1  # both sections shared one replay
        swapped = drive(service, [w0, w1], [(0, "battle", bucket, b), (0, "battle", bucket, a)])
        for got, want in zip(together[0] + together[1], alone, strict=True):
            assert torch.equal(got, want[: got.shape[0]])
        assert [torch.equal(x, y) for x, y in zip(together[0], swapped[1], strict=True)] == [
            True,
            True,
        ]
        assert [torch.equal(x, y) for x, y in zip(together[1], swapped[0], strict=True)] == [
            True,
            True,
        ]
    finally:
        service.stop()


def test_rows_of_three_workers_in_one_replay_give_each_worker_exactly_its_own_answers() -> None:
    bucket, queries = bucket_queries("battle", 3)
    parts = [[queries[0]], [queries[1]], [queries[2]]]
    service = make_service(3)
    oracle(service)
    try:
        service.set_ready()
        workers = [attach(service, i) for i in range(3)]
        alone = [service.inference.forward_rows("battle", bucket, p)[2][0] for p in parts]
        before = service.replays_served
        for order in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
            got = drive(service, workers, [(0, "battle", bucket, parts[i]) for i in order])
            for position, which in enumerate(order):  # the section that worker was given
                assert len(got[position]) == 1
                assert torch.equal(got[position][0], alone[which][: got[position][0].shape[0]])
        assert service.replays_served - before == 3  # one shared replay per order
    finally:
        service.stop()


def test_the_calls_are_counted_by_width_and_size_only_when_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket, queries = bucket_queries("battle", 4)
    log = tmp_path / "calls.jsonl"

    def play() -> None:
        service = make_service(2)
        oracle(service)
        try:
            service.set_ready()
            pair = [attach(service, 0), attach(service, 1)]
            drive(
                service,
                pair,
                [(0, "battle", bucket, queries[:2]), (0, "battle", bucket, queries[:1])],
            )
            service.note_calls(2)
            drive(
                service,
                pair,
                [(0, "battle", bucket, queries[:3]), (0, "battle", bucket, queries[:3])],
            )
        finally:
            service.stop()

    play()
    assert not log.exists()
    monkeypatch.setenv("ARENEON_CALL_LOG", str(log))
    play()
    first, last = [json.loads(line) for line in log.read_text().splitlines()]
    assert first["before"] == 2
    width = make_buckets(WIDTHS, ROWS)[bucket].max_candidates
    graph = {"role": "battle", "width": width, "rows": ROWS}
    # calls: how many held so many decisions; sections: how many of one worker did
    assert first["graphs"] == [{**graph, "calls": {"3": 1}, "sections": {"1": 1, "2": 1}}]
    assert last == {"before": None, "graphs": [{**graph, "calls": {"3": 2}, "sections": {"3": 2}}]}
    monkeypatch.setenv("ARENEON_CALL_LOG", str(tmp_path / "absent" / "calls.jsonl"))
    play()  # a log that cannot be written is lost, never the service


def test_a_full_replay_splits_sections_without_cutting_them() -> None:
    bucket, queries = bucket_queries("battle", ROWS)
    service = make_service(2)
    oracle(service)
    try:
        service.set_ready()
        w0, w1 = attach(service, 0), attach(service, 1)
        out = drive(
            service,
            [w0, w1],
            [(0, "battle", bucket, queries[:3]), (0, "battle", bucket, queries[:3])],
        )
        assert service.replays_served == 2  # 3 + 3 rows do not fit 4 rows: two replays
        assert digest(out[0]) == digest(out[1])
    finally:
        service.stop()


def games() -> list[list[tuple[str, int, list[EncodedQuery]]]]:
    """Six fixed 'games' of three rounds each, over both roles and several buckets."""
    out = []
    for g in range(6):
        rounds = []
        for r in range(3):
            role = "battle" if (g + r) % 2 == 0 else "preview"
            bucket, qs = bucket_queries(role, 1 + (g + r) % 2, skip=(g + r) % 2)
            rounds.append((role, bucket, qs))
        out.append(rounds)
    return out


def play_games(
    workers: int,
    calls_ahead: int = 1,
    prepare: Callable[[InferenceService], object] = lambda service: None,
) -> dict[int, str]:
    """Play every game through ``workers`` rings; the digest of each game's answers."""
    service = make_service(workers, mix=False, calls_ahead=calls_ahead)
    prepare(service)
    try:
        service.set_ready()
        rings = [attach(service, i) for i in range(workers)]
        schedule = games()
        results: dict[int, list[torch.Tensor]] = {g: [] for g in range(len(schedule))}
        for start in range(0, len(schedule), workers):
            batch = list(range(start, min(start + workers, len(schedule))))
            for r in range(3):
                sections = {
                    g: rings[i].submit(
                        r % 2, schedule[g][r][0], schedule[g][r][1], schedule[g][r][2]
                    )
                    for i, g in enumerate(batch)
                }
                served = 0
                while served < len(batch):
                    served += service.serve_step(timeout=1)
                for i, g in enumerate(batch):
                    results[g] += rings[i].wait(sections[g])
        return {g: digest(v) for g, v in results.items()}
    finally:
        service.stop()


def test_one_worker_and_three_workers_play_byte_identical_games() -> None:
    one = play_games(1)
    three = play_games(3)
    assert one == three
    assert play_games(3) == three  # and a rerun is byte-identical
    assert len(set(one.values())) > 1  # the games differ from each other (a live comparison)


# -- two calls on the way -----------------------------------------------------------------------


class Device:
    """A device whose answers are there only when a call was asked for the third time, as a busy
    card; it keeps the order of the calls and the most that were on their way at once."""

    def __init__(self, service: InferenceService, patch: pytest.MonkeyPatch) -> None:
        self.events: list[str] = []
        self.out = self.most = 0
        asked: Counter[int] = Counter()
        issue, finish = service.inference.issue_rows, service.inference.finish_rows

        def issued(*args: Any) -> Any:
            call = issue(*args)
            self.events.append("issue")
            self.out += 1
            self.most = max(self.most, self.out)
            return call

        def ready(call: Any) -> bool:
            asked[id(call)] += 1
            return asked[id(call)] > 2

        def finished(call: Any) -> torch.Tensor:
            del asked[id(call)]
            self.events.append("finish")
            self.out -= 1
            return finish(call)

        patch.setattr(service.inference, "issue_rows", issued)
        patch.setattr(service.inference, "finish_rows", finished)
        patch.setattr(service.inference, "finished", ready)


@pytest.fixture
def ahead() -> Any:
    s = make_service(2, mix=False, calls_ahead=2)
    s.set_ready()
    yield s
    s.stop()


def test_games_answered_with_two_calls_on_the_way_are_the_bytes_of_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wanted = play_games(3)
    assert play_games(3, calls_ahead=2) == wanted  # every call is answered before the next
    devices: list[Device] = []
    for workers in (1, 2, 3):
        got = play_games(workers, 2, lambda s: devices.append(Device(s, monkeypatch)))
        assert got == wanted
    assert [d.most for d in devices] == [1, 2, 2]  # one worker here asks one thing at a time


def test_an_answer_read_from_the_wrong_call_is_noticed(
    ahead: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control of the test above: two calls that share their host buffers, where the second
    overwrites the first one's answers, do not pass as equal."""
    bucket, queries = bucket_queries("battle", 2)
    alone = [ahead.inference.forward_rows("battle", bucket, [q])[2] for q in queries]
    Device(ahead, monkeypatch)
    workers = [attach(ahead, 0), attach(ahead, 1)]
    work = [(0, "battle", bucket, [q]) for q in queries]
    good = drive(ahead, workers, work)
    lane = ahead.inference._new_lane(ahead.inference._slots[("battle", bucket)])
    ahead.inference._lanes.clear()
    monkeypatch.setattr(ahead.inference, "_new_lane", lambda slot: lane)
    bad = drive(ahead, workers, work)
    for got, want in zip(good, alone, strict=True):
        assert torch.equal(got[0], want[0, : got[0].shape[0]])
    assert not torch.equal(bad[0][0], good[0][0])
    assert torch.equal(bad[1][0], good[1][0])


def test_a_section_published_while_a_call_is_out_joins_the_next_call(
    ahead: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = Device(ahead, monkeypatch)
    w0, w1 = attach(ahead, 0), attach(ahead, 1)
    bucket, queries = bucket_queries("battle", 2)
    first = w0.submit(0, "battle", bucket, queries[:1])
    issue = ahead.inference.issue_rows
    later: list[int] = []

    def publish_meanwhile(*args: Any) -> Any:
        call = issue(*args)
        if not later:
            later.append(w1.submit(1, "battle", bucket, queries[1:]))
        return call

    monkeypatch.setattr(ahead.inference, "issue_rows", publish_meanwhile)
    assert ahead.serve_step(timeout=1) == 2
    assert device.events == ["issue", "issue", "finish", "finish"]
    assert len(w0.wait(first)) == len(w1.wait(later[0])) == 1


def test_a_call_that_is_ready_is_answered_before_the_next_one_is_prepared(
    ahead: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = Device(ahead, monkeypatch)
    monkeypatch.setattr(ahead.inference, "finished", lambda call: True)
    bucket, queries = bucket_queries("battle", 2)
    drive(
        ahead,
        [attach(ahead, 0), attach(ahead, 1)],
        [(0, "battle", bucket, queries[:1]), (0, "battle", bucket, queries[1:])],
    )
    assert device.events == ["issue", "finish"] * 2


def test_a_control_request_ends_the_step_with_every_call_answered(
    ahead: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = Device(ahead, monkeypatch)
    w0, w1 = attach(ahead, 0), attach(ahead, 1)
    bucket, queries = bucket_queries("battle", 2)
    first = w0.submit(0, "battle", bucket, queries[:1])
    requests, ours = os.pipe()
    issue = ahead.inference.issue_rows
    later: list[int] = []

    def ask_meanwhile(*args: Any) -> Any:
        call = issue(*args)
        later.append(w1.submit(1, "battle", bucket, queries[1:]))
        os.write(ours, b"{}\n")
        return call

    monkeypatch.setattr(ahead.inference, "issue_rows", ask_meanwhile)
    try:
        assert ahead.serve_step(timeout=1, wake=(requests,)) == 1
    finally:
        os.close(requests)
        os.close(ours)
    assert device.events == ["issue", "finish"]
    assert len(w0.wait(first)) == 1
    monkeypatch.setattr(ahead.inference, "issue_rows", issue)
    assert ahead.serve_step(timeout=1) == 1  # the section that came too late is the next step's
    assert len(w1.wait(later[0])) == 1


@pytest.mark.parametrize("error", [RuntimeError("device lost"), SystemExit(143)])
@pytest.mark.parametrize("where", ["issue_rows", "finish_rows"])
def test_an_error_or_a_stop_with_two_calls_out_fails_every_section_that_has_no_answer(
    ahead: Any, monkeypatch: pytest.MonkeyPatch, where: str, error: BaseException
) -> None:
    Device(ahead, monkeypatch)
    w0, w1 = attach(ahead, 0), attach(ahead, 1)
    bucket, queries = bucket_queries("battle", 3)
    alone = ahead.inference.forward_rows("battle", bucket, queries[:1])[2]

    def submit() -> list[tuple[WorkerRing, int]]:
        return [
            (w0, w0.submit(0, "battle", bucket, queries[:1])),
            (w0, w0.submit(1, "battle", bucket, queries[1:2])),
            (w1, w1.submit(0, "battle", bucket, queries[2:])),
        ]

    real = getattr(ahead.inference, where)
    calls: list[Any] = []

    def second_or_third_fails(*args: Any) -> Any:
        calls.append(args)
        # the third issue and the second finish: the first call is answered, the second is out
        if len(calls) == (3 if where == "issue_rows" else 2):
            raise error
        return real(*args)

    with monkeypatch.context() as patch:
        patch.setattr(ahead.inference, where, second_or_third_fails)
        sections = submit()
        with pytest.raises(type(error)):
            ahead.serve_step(timeout=1)
    (ring, section), *others = sections
    got = ring.wait(section)
    assert torch.equal(got[0], alone[0, : got[0].shape[0]])
    for ring, section in others:
        with pytest.raises(RingProtocolError, match="error"):
            ring.wait(section)
    # nothing of the lost calls is left: what is asked next gets its own answers
    sections = submit()
    assert ahead.serve_step(timeout=1) == 3
    again = sections[0][0].wait(sections[0][1])
    assert torch.equal(again[0], got[0])


def test_the_calls_on_the_way_are_one_or_two() -> None:
    with pytest.raises(ServiceError, match="1 or 2"):
        make_service(calls_ahead=3)


# -- failure ------------------------------------------------------------------------------------


def test_a_failing_forward_fails_the_sections_and_raises(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = attach(service)
    bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", bucket, queries)

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("device lost")

    monkeypatch.setattr(service.inference, "forward_rows", boom)
    with pytest.raises(RuntimeError, match="device lost"):
        service.serve_step(timeout=1)
    with pytest.raises(RingProtocolError, match="error"):
        worker.wait(section)


def test_a_quiet_step_returns_zero(service: Any) -> None:
    assert service.serve_step(timeout=0.05) == 0


def test_run_stops_when_the_workers_have_exited_and_serves_meanwhile(service: Any) -> None:
    worker = attach(service)
    bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", bucket, queries)

    class Proc:
        polls = 0
        returncode = 0

        def poll(self) -> int | None:
            Proc.polls += 1
            return None if Proc.polls < 3 else 0

        def terminate(self) -> None: ...

        def wait(self, timeout: float | None = None) -> int:
            return 0

    service.processes = [Proc()]
    service.run()
    assert len(worker.wait(section)) == 2


def test_run_without_workers_ends_after_the_idle_time(service: Any) -> None:
    service.run(until_idle=0.05)


def test_a_service_needs_a_worker_and_cleans_up_when_a_ring_cannot_be_made() -> None:
    with pytest.raises(ServiceError, match="at least one"):
        make_service(0)
    made: list[ServiceRing] = []

    def second_fails(name: str, params: Any, timeout: float) -> ServiceRing:
        if name.endswith("-1"):
            raise OSError("no memory for a ring")
        made.append(ServiceRing(name, params, timeout))
        return made[-1]

    nets = networks()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service_module, "ServiceRing", second_fails)
        with pytest.raises(OSError, match="no memory"):
            InferenceService(
                nets,
                setup.fillers(nets, game()),
                game(),
                run_id=new_run_id(),
                workers=2,
                device=CPU,
                rows=ROWS,
                widths=WIDTHS,
            )
    assert len(made) == 1
    assert made[0].closed
    assert not is_ring_fd(made[0].fd)


def test_encoder_configurations_must_agree() -> None:
    nets = dict(networks())
    odd = TINY_MODEL.encoder.__class__(**{**TINY_MODEL.encoder.__dict__, "max_moves": 3})
    model = TINY_MODEL.__class__(encoder=odd, d_model=16, n_layers=1, n_heads=2, d_ff=32)
    nets["preview"] = init_network("preview", game(), model, 5)
    with pytest.raises(ServiceError, match="encoder"):
        InferenceService(
            nets,
            setup.fillers(networks(), game()),
            game(),
            run_id="ab",
            workers=1,
            device=CPU,
            rows=ROWS,
            widths=WIDTHS,
        )


# -- spawning -----------------------------------------------------------------------------------


def test_the_ring_params_carry_the_arena_row_capacity_not_the_token_rows(service: Any) -> None:
    assert service.params.max_rows == ring_layout.MAX_ROWS


def test_the_worker_command_follows_the_spawn_contract(service: Any) -> None:
    ring = service.rings[0]
    command = service.worker_command(0, "/bin/worker", "/tmp/inference-env.json")
    assert command == [
        "/bin/worker", "--policy", "ring",
        "--ring-fd", str(ring.fd),
        "--ring-req-fd", str(ring.req_fd), "--ring-done-fd", str(ring.done_fd),
        "--service-pid", str(os.getpid()),
        "--encoder-version", service.encoder_version,
        "--environment", "/tmp/inference-env.json",
    ]  # fmt: skip
    assert is_ring_fd(int(command[command.index("--ring-fd") + 1]))
    assert service.worker_command(0, "/bin/worker", "e.json", ["--dex", "d"])[-2:] == ["--dex", "d"]
    assert service.encoder_version.startswith("enc5:")
    assert service.params.encoder_digest.hex() == service.encoder_version.split(":")[1]
    assert not [p for p in os.listdir("/dev/shm") if p.startswith("areneon-ring-")]  # no name


def pipes_at(base: int, count: int) -> list[tuple[int, int]]:
    """``count`` pipes whose service-side ends are the descriptors ``base``, ``base + 1``, ...
    (the driver's ends are returned: read end of the worker's stdout, write end of its stdin)."""
    ours = []
    for i in range(count):
        read_in, write_in = os.pipe()  # the driver writes the worker's stdin
        read_out, write_out = os.pipe()  # the driver reads the worker's stdout
        os.dup2(read_in, base + 2 * i)
        os.dup2(write_out, base + 2 * i + 1)
        os.close(read_in)
        os.close(write_out)
        ours.append((write_in, read_out))
    return ours


def is_open(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


def test_spawn_gives_each_worker_its_pipes_and_eventfds_and_closes_our_copies() -> None:
    ours = pipes_at(80, 2)
    service = make_service(2, stdio_base=80)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def popen(command: list[str], **kwargs: Any) -> Any:
        calls.append((command, kwargs))
        return object()

    try:
        service.spawn_workers("/bin/w", "/e/inference-env.json", popen=popen)
        assert [(k["stdin"], k["stdout"]) for _, k in calls] == [(80, 81), (82, 83)]
        for (_, kwargs), ring in zip(calls, service.rings, strict=True):
            assert kwargs["pass_fds"] == (ring.fd, ring.req_fd, ring.done_fd)
        assert not any(is_open(fd) for fd in range(80, 84))  # the driver sees EOF when they die
        assert (
            calls[0][0][calls[0][0].index("--ring-fd") + 1]
            != calls[1][0][calls[1][0].index("--ring-fd") + 1]
        )
    finally:
        service.processes = []
        service.stop()
        for pair in ours:
            for fd in pair:
                os.close(fd)


def test_a_failed_spawn_leaves_the_pipes_to_stop_and_a_missing_base_is_refused() -> None:
    ours = pipes_at(84, 1)
    service = make_service(1, stdio_base=84)

    def refuse(command: list[str], **kwargs: Any) -> Any:
        raise FileNotFoundError("missing")

    try:
        with pytest.raises(ServiceError, match="could not be started"):
            service.spawn_workers("/nope", "e", popen=refuse)
        assert is_open(84)
        service.stop()
        assert not is_open(84)
        assert not is_open(85)
        bare = make_service(1)
        with pytest.raises(ServiceError, match="pipe descriptors"):
            bare.spawn_workers("/nope", "e")
        bare.stop()
    finally:
        for pair in ours:
            for fd in pair:
                os.close(fd)


def test_the_driver_pipes_must_exist_before_any_eventfd_is_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[int] = []
    real = os.eventfd

    def counting(*args: int) -> int:
        made.append(1)
        return real(*args)

    monkeypatch.setattr(os, "eventfd", counting)
    with pytest.raises(ServiceError, match="pipe descriptor"):
        make_service(2, stdio_base=200)
    assert made == []  # failed closed before creating anything


def test_a_real_spawn_passes_the_arguments_and_the_stdio(tmp_path: Path) -> None:
    script = tmp_path / "worker.sh"
    script.write_text('#!/bin/sh\necho "$@"\nexit 3\n')
    script.chmod(0o700)
    ours = pipes_at(60, 1)
    service = make_service(1, stdio_base=60)
    try:
        service.spawn_workers(str(script), "env.json")
        service.processes[0].wait()
        text = os.read(ours[0][1], 4096).decode()
        assert "--policy ring --ring-fd " in text
        assert "--environment env.json" in text
        assert os.read(ours[0][1], 1) == b""  # EOF: nobody holds the write end any more
        assert service.run(until_idle=0.01) == 1  # worker 0 exited with 3
    finally:
        for fd in ours[0]:
            os.close(fd)
        service.stop()


def test_run_names_the_failed_worker(capsys: pytest.CaptureFixture[str]) -> None:
    service = make_service(2)
    done = [subprocess.Popen(["true"]), subprocess.Popen(["sh", "-c", "exit 7"])]
    for p in done:
        p.wait()
    service.processes = done
    try:
        assert service.run() == 1
    finally:
        service.stop()
    err = capsys.readouterr().err
    assert "worker 1 exited with code 7" in err
    assert "worker 0" not in err


# -- environment and main -----------------------------------------------------------------------


def test_main_runs_r_inv_writes_the_environment_and_starts_the_workers(tmp_path: Path) -> None:
    config = tiny_config(tmp_path / "cfg.json")
    script = tmp_path / "w.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o700)
    ours = pipes_at(70, 1)
    run = new_run_id()
    try:
        code = service_module.main(
            [
                "--run-id", run, "--workers", "1", "--worker-bin", str(script),
                "--environment-dir", str(tmp_path / "env"), "--device", "cpu",
                "--seeded-config", str(config), "--rows", "1",
                "--rinv-checks", "40", "--rinv-views", "30", "--stdio-base", "70",
            ]
        )  # fmt: skip
    finally:
        for fd in ours[0]:
            os.close(fd)
    assert code == 0
    document = fp.read_fingerprint(tmp_path / "env" / fp.FINGERPRINT_FILE)
    assert document["r_inv"]["result"] == "passed"
    assert {k: document[k] for k in fp.SERVICE_FIELDS} == {
        "transport": "service",
        "workers": 1,
        "gpus": 1,
        "host_register": "copy",
        "batching": "mixed",
    }
    json.dumps(document)


def test_main_hands_every_worker_the_shared_arguments(tmp_path: Path) -> None:
    config = tiny_config(tmp_path / "cfg.json")
    script = tmp_path / "w.sh"
    script.write_text('#!/bin/sh\necho "$@"\nexit 0\n')
    script.chmod(0o700)
    ours = pipes_at(72, 1)
    try:
        code = service_module.main(
            [
                "--run-id", new_run_id(), "--workers", "1", "--worker-bin", str(script),
                "--environment-dir", str(tmp_path / "env"), "--device", "cpu",
                "--seeded-config", str(config), "--rows", "1",
                "--rinv-checks", "40", "--rinv-views", "30", "--stdio-base", "72",
                "--dex", "/d/dex.json", "--root", "/r", "--slots", "5", "--regime", "open",
                "--damage-aware-config", "/c/da.json",
                "--in-flight", "all", "--halves", "go-on", "--calls-ahead", "2",
            ]
        )  # fmt: skip
        text = os.read(ours[0][1], 8192).decode().split()
    finally:
        for fd in ours[0]:
            os.close(fd)
    assert code == 0
    shared = text[text.index("--root") :]
    encoder = str(tmp_path / "env" / service_module.ENCODER_CONFIG_FILE)
    assert shared == [
        "--root", "/r", "--encoder-config", encoder, "--dex", "/d/dex.json", "--rows", "1",
        "--slots", "5", "--in-flight", "all", "--halves", "go-on",
        "--regime", "open", "--damage-aware-config", "/c/da.json",
    ]  # fmt: skip
    written = json.loads(Path(encoder).read_text(encoding="utf-8"))
    assert written["max_picks"] == networks()["battle"].config.encoder.max_picks


def test_main_without_optional_arguments_gives_the_workers_only_the_root_and_the_encoder(
    tmp_path: Path,
) -> None:
    args = service_module.parse_args(
        ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    )
    assert service_module.worker_arguments(args, tmp_path / "c.json", "/r") == [
        "--root", "/r", "--encoder-config", str(tmp_path / "c.json"),
    ]  # fmt: skip


def test_the_sheet_belief_joins_the_encoder_configuration_only_when_given(tmp_path: Path) -> None:
    sheet = {"prior": "p", "features_hash": "a" * 64}
    named = tmp_path / "sheet.json"
    named.write_text(json.dumps(sheet), encoding="utf-8")
    plain = json.loads(service_module.encoder_config_text({"max_picks": 4}, None))
    assert plain == {"max_picks": 4}
    joined = json.loads(service_module.encoder_config_text({"max_picks": 4}, str(named)))
    assert joined == {"max_picks": 4, "sheet": sheet}
    rows = json.loads(service_module.encoder_config_text({"max_picks": 4}, None, str(named)))
    assert rows == {"max_picks": 4, "features": sheet}
    args = service_module.parse_args(
        ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    )
    assert args.sheet_config is None
    assert service_module.parse_args(
        ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e",
         "--sheet-config", str(named)]
    ).sheet_config == str(named)  # fmt: skip


def test_the_open_format_export_is_handed_to_every_worker(tmp_path: Path) -> None:
    base = ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    args = service_module.parse_args(
        [*base, "--dex", "/d/dex.json", "--open-dex", "/d/open.json", "--rows", "1"]
    )
    assert service_module.worker_arguments(args, tmp_path / "c.json", "/r") == [
        "--root", "/r", "--encoder-config", str(tmp_path / "c.json"),
        "--dex", "/d/dex.json", "--open-dex", "/d/open.json", "--rows", "1",
    ]  # fmt: skip


def test_the_largest_graphs_come_first_only_when_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    base = ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    monkeypatch.delenv(service_module.LARGEST_FIRST_ENV, raising=False)
    assert service_module.parse_args(base).largest_first is False
    assert service_module.parse_args([*base, "--largest-first"]).largest_first is True
    monkeypatch.setenv(service_module.LARGEST_FIRST_ENV, "1")
    assert service_module.parse_args(base).largest_first is True


def test_how_the_two_sheet_regimes_are_played_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    args = service_module.parse_args(base)

    def told() -> list[str]:
        return service_module.worker_arguments(args, tmp_path / "c.json", "/r")[4:]

    monkeypatch.delenv(service_module.REGIMES_ENV, raising=False)
    assert told() == []
    for value, expected in (("", []), ("apart", ["--regimes", "apart"])):
        monkeypatch.setenv(service_module.REGIMES_ENV, value)
        assert told() == expected
    monkeypatch.setenv(service_module.REGIMES_ENV, "together")
    assert told() == ["--regimes", "together"]
    monkeypatch.setenv(service_module.REGIMES_ENV, "mixed")
    with pytest.raises(ServiceError, match="apart, together"):
        told()


def test_a_control_service_starts_its_workers_in_session_mode(tmp_path: Path) -> None:
    """A run-lifetime service's workers serve a request line for each generation until their
    input ends; without --control a worker serves one request."""
    base = ["--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e"]
    control = service_module.parse_args([*base, "--control", "--parent-pid", "1", "--run-dir", "r"])
    assert service_module.worker_arguments(control, tmp_path / "c.json", "/r")[-2:] == [
        "--requests",
        "session",
    ]
    plain = service_module.parse_args(base)
    assert "--requests" not in service_module.worker_arguments(plain, tmp_path / "c.json", "/r")


def test_stop_terminates_workers_still_running() -> None:
    service = make_service(1)
    sleeper = subprocess.Popen(["sleep", "30"])
    service.processes = [sleeper]
    service.stop()
    assert sleeper.returncode is not None
    assert service.rings == []


def test_stop_kills_a_worker_that_ignores_sigterm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "STOP_GRACE_SECONDS", 0.3)
    service = make_service(1)
    code = (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('up', flush=True); time.sleep(60)"
    )
    stubborn = subprocess.Popen([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE)
    assert stubborn.stdout is not None
    stubborn.stdout.readline()  # the handler is installed
    service.processes = [stubborn]
    started = time.monotonic()
    service.stop()
    assert time.monotonic() - started < 10
    assert stubborn.returncode == -signal.SIGKILL
    stubborn.stdout.close()


# -- cross-worker R-inv and the §3 fallback -------------------------------------------------------


def probe_queries() -> list[EncodedQuery]:
    return [q for q in pool() if q.pending.shape[0] <= WIDTHS[-1]][:40]


def test_the_cross_worker_check_passes_for_a_row_invariant_forward_and_fails_for_a_leaky_one() -> (
    None
):
    service = make_service(1)
    try:
        oracle(service)
        assert service.cross_worker_check(probe_queries(), 60, seed=3)
        assert service.cross_worker_check([], 60, seed=3)  # nothing to mix
        real = service.inference._forward

        def leaky(role: str, batch: Any) -> Any:
            logits, value, probabilities = real(role, batch)
            return logits + value.sum() * 1e-2, value, probabilities

        del service.inference.forward_rows  # the real forward again, now leaky
        service.inference._forward = leaky  # type: ignore[method-assign]
        assert not service.cross_worker_check(probe_queries(), 60, seed=3)
    finally:
        service.stop()


def batch_dependent(service: InferenceService) -> None:
    """A forward whose bits depend on how many rows share the replay (what a card's batched
    matmul may do), made deterministic so no test relies on the machine's BLAS rounding."""
    real = service.inference.forward_rows

    def varying(role: str, index: int, queries: Any) -> Any:
        logits, value, probabilities = real(role, index, queries)
        return logits + len(queries) * 1e-3, value, probabilities

    service.inference.forward_rows = varying  # type: ignore[method-assign]


def test_a_batch_dependent_forward_is_what_the_cross_worker_check_catches() -> None:
    service = make_service(1)
    try:
        batch_dependent(service)
        assert not service.cross_worker_check(probe_queries(), 200, seed=1)
    finally:
        service.stop()


class FakePorts:
    def __init__(self) -> None:
        self.probe_of = lambda args, nets, game: probe_queries()
        self.pool_of = lambda args, nets, game: probe_queries()


def env_args(tmp_path: Path) -> Any:
    return argparse.Namespace(
        rinv_cache=None, rinv_checks=10, seed=1, device="cpu", rinv_views=None
    )


@pytest.mark.parametrize("cross_ok", [True, False])
def test_the_environment_records_the_batching_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cross_ok: bool
) -> None:
    service = make_service(2)
    try:
        monkeypatch.setattr(
            wave_host,
            "ensure_environment",
            lambda *a, **k: fp.fingerprint("ab" * 32, fp.r_inv_entry(True, 1, "cd" * 32)),
        )
        monkeypatch.setattr(service, "cross_worker_check", lambda *a, **k: cross_ok)
        document = service.ensure_environment(env_args(tmp_path), FakePorts(), tmp_path)
        assert document["batching"] == ("mixed" if cross_ok else "per_worker")
        assert service.mix_workers is cross_ok
        assert fp.read_fingerprint(tmp_path / fp.FINGERPRINT_FILE) == document
    finally:
        service.stop()


def test_a_per_worker_r_inv_failure_still_raises(tmp_path: Path) -> None:
    service = make_service(1)
    try:
        batch_dependent(service)
        # The test's service has no graph as wide as the widest that the default ports fill.
        ports = dataclasses.replace(wave_host_ports(), graph_queries_of=None)
        args = service_module.parse_args(
            ["--run-id", "ab", "--workers", "1", "--worker-bin", "x", "--environment-dir", "e",
             "--seeded-config", str(tiny_config(tmp_path / "c.json")), "--rinv-checks", "60",
             "--rinv-views", "30", "--device", "cpu"]
        )  # fmt: skip
        with pytest.raises(RinvFailed):
            service.ensure_environment(args, ports, tmp_path)  # rows vary with the batch
    finally:
        service.stop()


def queries_of_widths(role: str, *widths: int) -> list[EncodedQuery]:
    """One query of ``role`` for each of the service's widths."""
    found: dict[int, EncodedQuery] = {}
    for q in pool():
        size = q.pending.shape[0]
        if q.kind == role and size <= WIDTHS[-1]:
            found.setdefault(min(w for w in WIDTHS if w >= size), q)
    return [found[w] for w in widths]


@pytest.mark.parametrize(
    ("wrong", "expected"),
    [(None, (True, 237)), ("battle:32", (False, 237)), ("preview:384", (False, 237))],
)
def test_the_full_cross_check_takes_the_graphs_its_queries_do_not_reach_from_the_ports(
    wrong: str | None, expected: tuple[bool, int]
) -> None:
    service = make_service(1)
    try:
        oracle(service)
        exact = service.inference.forward_rows
        replays: Counter[str] = Counter()

        def forward(role: str, index: int, asked: Any) -> Any:
            logits, value, probabilities = exact(role, index, asked)
            name = rinv.graph_name(service.inference, role, index)
            replays[name] += 1
            return logits + (len(asked) if name == wrong else 0), value, probabilities

        service.inference.forward_rows = forward  # type: ignore[method-assign,assignment]
        ports = FakePorts()
        reached = queries_of_widths("battle", 16)
        every = [*queries_of_widths("battle", 16, 32), *queries_of_widths("preview", 384)]
        ports.graph_queries_of = lambda args, nets, game: every  # type: ignore[attr-defined]
        args = argparse.Namespace(seed=1)
        assert service._full_cross_check(args, ports, reached) == expected
        assert replays["battle:16"] == 4 * service_module.CROSS_CHECKS  # as before
        if wrong is None:
            assert replays["battle:32"] == 4 * service_module.CROSS_GRAPH_CHECKS["battle"]
            assert replays["preview:384"] == 4 * service_module.CROSS_GRAPH_CHECKS["preview"]
    finally:
        service.stop()


def test_a_failing_cross_check_does_not_go_on_to_the_other_graphs() -> None:
    service = make_service(1)
    try:
        batch_dependent(service)
        ports = FakePorts()
        ports.graph_queries_of = None  # type: ignore[attr-defined]  # never asked
        found = service._full_cross_check(argparse.Namespace(seed=1), ports, probe_queries())
        assert found == (False, service_module.CROSS_CHECKS)
    finally:
        service.stop()


def cross_args(tmp_path: Path, cache_dir: Path | None) -> Any:
    return argparse.Namespace(rinv_cache=None if cache_dir is None else str(cache_dir), seed=1)


class IdentityPorts(FakePorts):
    def __init__(self, identity: str = "p") -> None:
        super().__init__()
        self.pool_identity = lambda args, nets, game: identity


def cross_service(calls: list[int]) -> InferenceService:
    service = make_service(1)
    oracle(service)
    real = service.cross_worker_check

    def counted(queries: Any, checks: int, seed: int) -> bool:
        calls.append(checks)
        return real(queries, checks, seed)

    service.cross_worker_check = counted  # type: ignore[method-assign]
    return service


def test_a_cached_cross_pass_is_resampled_not_rerun(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    events: list[dict[str, Any]] = []
    args = cross_args(tmp_path, cache_dir)
    first: list[int] = []
    service = cross_service(first)
    try:
        queries = probe_queries()
        assert service._cross_worker_gate(args, IdentityPorts(), queries, events.append) == (
            True,
            True,
        )
        assert first == [service_module.CROSS_CHECKS]
    finally:
        service.stop()
    second: list[int] = []
    service = cross_service(second)
    try:
        assert service._cross_worker_gate(args, IdentityPorts(), queries, events.append) == (
            True,
            False,
        )
        assert second == [CROSS_PROBE_CHECKS]  # a hit: the sample only
    finally:
        service.stop()
    assert [e["outcome"] for e in events] == ["miss", "hit"]
    assert events[0]["key"] == events[1]["key"]
    assert (cache_dir / "rinv-cache-events.jsonl").exists()
    third: list[int] = []
    service = cross_service(third)
    try:  # another pool identity is another key
        assert service._cross_worker_gate(args, IdentityPorts("q"), queries, events.append) == (
            True,
            True,
        )
        assert third == [service_module.CROSS_CHECKS]
    finally:
        service.stop()


def test_a_failing_cross_check_is_never_stored_and_a_failing_sample_reruns(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    args = cross_args(tmp_path, cache_dir)
    queries = probe_queries()
    service = make_service(1)
    try:
        batch_dependent(service)
        assert service._cross_worker_gate(args, IdentityPorts(), queries, None) == (False, True)
    finally:
        service.stop()
    assert not list(cache_dir.glob("cross-*"))
    good: list[int] = []
    service = cross_service(good)
    try:
        assert service._cross_worker_gate(args, IdentityPorts(), queries, None) == (True, True)
    finally:
        service.stop()
    assert list(cache_dir.glob("cross-*"))
    bad = make_service(1)  # the entry is there, the device is not invariant now
    calls: list[int] = []
    try:
        batch_dependent(bad)
        real = bad.cross_worker_check

        def counted(q: Any, checks: int, seed: int) -> bool:
            calls.append(checks)
            return real(q, checks, seed)

        bad.cross_worker_check = counted  # type: ignore[method-assign,assignment]
        assert bad._cross_worker_gate(args, IdentityPorts(), queries, None) == (False, True)
    finally:
        bad.stop()
    assert calls == [CROSS_PROBE_CHECKS, service_module.CROSS_CHECKS]


def test_without_a_cache_or_an_identity_the_full_check_runs(tmp_path: Path) -> None:
    for args, ports in (
        (cross_args(tmp_path, None), IdentityPorts()),
        (cross_args(tmp_path, tmp_path / "c"), FakePorts()),
    ):
        calls: list[int] = []
        service = cross_service(calls)
        try:
            assert service._cross_worker_gate(args, ports, probe_queries(), None) == (True, True)
        finally:
            service.stop()
        assert calls == [service_module.CROSS_CHECKS]
    assert not (tmp_path / "c").exists()


# -- reload checks ------------------------------------------------------------------------------


def test_reload_refuses_a_wrong_dtype_shape_name_or_device_before_changing_anything(
    service: Any,
) -> None:
    bucket, queries = bucket_queries("battle", 2)
    before = service.inference.forward_rows("battle", bucket, queries)[0].clone()
    for mutate, rule in (
        (lambda sd, k: sd.__setitem__(k, sd[k].double()), "dtype or shape"),
        (lambda sd, k: sd.__setitem__(k, sd[k].reshape(-1)[:-1]), "dtype or shape"),
        (lambda sd, k: sd.pop(k), "names"),
        (lambda sd, k: sd.__setitem__("extra.weight", sd[k]), "names"),
    ):
        fresh = other_networks()
        original = fresh["battle"]

        class Wrapped:
            """A network whose state_dict is altered; config as the original."""

            config = original.config

            def state_dict(self, m: Any = mutate, source: Any = original) -> Any:
                sd = dict(source.state_dict())
                m(sd, next(iter(sd)))
                return sd

        with pytest.raises(ServiceError, match=rule):
            service.reload({"preview": fresh["preview"], "battle": Wrapped()})
    assert torch.equal(service.inference.forward_rows("battle", bucket, queries)[0], before)


def test_reload_refuses_a_device_that_is_neither_cpu_nor_served(service: Any) -> None:
    fresh = other_networks()

    class Meta:
        config = fresh["battle"].config

        def state_dict(self) -> Any:
            return {k: v.to("meta") for k, v in fresh["battle"].state_dict().items()}

    with pytest.raises(ServiceError, match="CPU or the served device"):
        service.reload({"preview": fresh["preview"], "battle": Meta()})


def test_reload_is_refused_while_a_half_wave_is_pending(service: Any) -> None:
    worker = attach(service)
    bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", bucket, queries)
    with pytest.raises(ServiceError, match="answered first"):
        service.reload(other_networks())
    service.serve_step(timeout=1)
    worker.wait(section)
    service.reload(other_networks())  # fine once everything is answered


# -- reload by checkpoint id ----------------------------------------------------------------------


def store_pair(run_dir: Path, nets: dict[str, PolicyNetwork]) -> tuple[str, str]:
    """Write a pair of checkpoints into ``run_dir`` and return their (preview, battle) ids."""
    ids = [write_checkpoint(run_dir, checkpoint_bytes(nets[r], game())) for r in rl_roles()]
    return ids[0], ids[1]


def rl_roles() -> tuple[str, str]:
    return ("preview", "battle")


def served_pair(run_dir: Path, ids: tuple[str, str]) -> dict[str, PolicyNetwork]:
    return setup.load_pair(run_dir, ids[0], ids[1], game())


def every_bucket(service: InferenceService) -> dict[tuple[str, int], tuple[torch.Tensor, ...]]:
    """The answers of one forward per (role, bucket) that the committed queries reach.

    Every bucket of a role replays graphs over the same parameter storage, so a copy that is
    right for the buckets the committed queries reach is right for the role's other buckets too;
    equal answers there prove the copy, and the unchanged data pointers prove it was in place.
    """
    buckets = make_buckets(WIDTHS, ROWS)
    by: dict[tuple[str, int], list[EncodedQuery]] = {}
    for q in pool():
        if q.pending.shape[0] <= WIDTHS[-1]:
            by.setdefault((q.kind, bucket_index(int(q.pending.shape[0]), buckets)), []).append(q)
    assert {role for role, _ in by} == set(rl_roles())
    return {key: service.inference.forward_rows(*key, qs[:3]) for key, qs in sorted(by.items())}


def same_answers(
    got: dict[tuple[str, int], tuple[torch.Tensor, ...]],
    want: dict[tuple[str, int], tuple[torch.Tensor, ...]],
) -> bool:
    return got.keys() == want.keys() and all(
        all(torch.equal(a, b) for a, b in zip(got[k], want[k], strict=True)) for k in got
    )


def pointers_of(service: InferenceService) -> dict[str, dict[str, int]]:
    return {
        role: {n: t.data_ptr() for n, t in net.state_dict().items()}
        for role, net in service.inference._networks.items()
    }


def reload_round_trip(device: torch.device, tmp_path: Path) -> None:
    ids_a = store_pair(tmp_path, other_networks(11))
    ids_b = store_pair(tmp_path, other_networks())
    a, b = served_pair(tmp_path, ids_a), served_pair(tmp_path, ids_b)
    served = make_service(1, served_pair(tmp_path, ids_a), device=device)
    fresh_a, fresh_b = make_service(1, a, device=device), make_service(1, b, device=device)
    try:
        pointers = pointers_of(served)
        original, want_b = every_bucket(fresh_a), every_bucket(fresh_b)
        assert same_answers(every_bucket(served), original)
        assert not same_answers(original, want_b)  # the two pairs really differ
        digests = served.reload_ids(tmp_path, *ids_b)
        assert digests == {r: weights_digest(b[r]) for r in rl_roles()}
        assert same_answers(every_bucket(served), want_b)
        assert served.reload_ids(tmp_path, *ids_a) == {r: weights_digest(a[r]) for r in rl_roles()}
        assert same_answers(every_bucket(served), original)
        assert pointers_of(served) == pointers
    finally:
        for s in (served, fresh_a, fresh_b):
            s.stop()


def test_reload_by_id_round_trips_and_equals_a_fresh_service(tmp_path: Path) -> None:
    reload_round_trip(CPU, tmp_path)


def test_a_reload_by_a_wrong_or_missing_id_refuses_before_changing_anything(
    tmp_path: Path,
) -> None:
    ids = store_pair(tmp_path, other_networks())
    a = served_pair(tmp_path, store_pair(tmp_path, other_networks(11)))
    service = make_service(1, a)
    try:
        before, digests = every_bucket(service), {r: weights_digest(a[r]) for r in rl_roles()}
        for bad in (
            (ids[1], ids[0]),  # the roles swapped
            ("0" * 64, ids[1]),  # well formed, not stored
            (ids[0], "not-an-id"),
        ):
            with pytest.raises((CheckpointFileError, CheckpointError)):
                service.reload_ids(tmp_path, *bad)
        assert {r: weights_digest(service.inference._networks[r]) for r in rl_roles()} == digests
        assert same_answers(every_bucket(service), before)
    finally:
        service.stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_reload_by_id_on_the_captured_graphs_equals_a_fresh_capture_bit_for_bit(
    tmp_path: Path,
) -> None:
    reload_round_trip(torch.device("cuda"), tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_measure_the_peak_gpu_memory_of_one_resident_service(tmp_path: Path) -> None:
    device = torch.device("cuda")
    ids = store_pair(tmp_path, other_networks())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    service = make_service(
        1, served_pair(tmp_path, store_pair(tmp_path, other_networks(11))), device=device
    )
    try:
        built = torch.cuda.max_memory_allocated(device)
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        service.reload_ids(tmp_path, *ids)
        reloaded = torch.cuda.max_memory_allocated(device)
        assert resident > base  # the service really is resident on the GPU
        mib = 1024 * 1024
        print(  # a measurement for the operator, not a gate
            f"cuda service: resident {(resident - base) / mib:.1f} MiB, "
            f"peak while building {(built - base) / mib:.1f} MiB, "
            f"peak while reloading {(reloaded - base) / mib:.1f} MiB"
        )
    finally:
        service.stop()


# -- a reload is all or nothing --------------------------------------------------------------------


def failing_once(net: Any, times: int) -> None:
    """Make ``net.load_state_dict`` raise for its next ``times`` calls, then work again."""
    real = net.load_state_dict
    left = [times]

    def load(*args: Any, **kwargs: Any) -> Any:
        if left[0] > 0:
            left[0] -= 1
            raise RuntimeError("copy failed")
        return real(*args, **kwargs)

    net.load_state_dict = load


def test_a_copy_that_fails_midway_rolls_the_service_back(tmp_path: Path) -> None:
    ids = store_pair(tmp_path, other_networks())
    a = served_pair(tmp_path, store_pair(tmp_path, other_networks(11)))
    service = make_service(1, a)
    try:
        before = every_bucket(service)
        old = {r: weights_digest(service.inference._networks[r]) for r in rl_roles()}
        pointers = pointers_of(service)
        failing_once(service.inference._networks["battle"], 1)  # preview is copied, battle raises
        with pytest.raises(RuntimeError, match="copy failed"):
            service.reload_ids(tmp_path, *ids)
        assert {r: weights_digest(service.inference._networks[r]) for r in rl_roles()} == old
        assert same_answers(every_bucket(service), before)
        assert pointers_of(service) == pointers
        service.reload_ids(tmp_path, *ids)  # and the service still reloads afterwards
    finally:
        service.stop()


def test_a_digest_mismatch_rolls_the_service_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = store_pair(tmp_path, other_networks())
    a = served_pair(tmp_path, store_pair(tmp_path, other_networks(11)))
    service = make_service(1, a)
    try:
        before = every_bucket(service)
        old = {r: weights_digest(service.inference._networks[r]) for r in rl_roles()}
        real = startup_cache.weights_digest
        calls = itertools.count()
        # calls: expected (2), previous (2), served after the copy (2): lie on the first served
        monkeypatch.setattr(
            startup_cache,
            "weights_digest",
            lambda net: "0" * 64 if next(calls) == 4 else real(net),
        )
        with pytest.raises(ServiceError, match="digest"):
            service.reload_ids(tmp_path, *ids)
        monkeypatch.undo()
        assert {r: weights_digest(service.inference._networks[r]) for r in rl_roles()} == old
        assert same_answers(every_bucket(service), before)
    finally:
        service.stop()


def test_a_service_whose_rollback_fails_refuses_to_serve_or_reload(tmp_path: Path) -> None:
    ids = store_pair(tmp_path, other_networks())
    service = make_service()
    try:
        failing_once(service.inference._networks["battle"], 2)  # the copy and the restore fail
        with pytest.raises(RuntimeError, match="copy failed"):
            service.reload_ids(tmp_path, *ids)
        with pytest.raises(ServiceError, match="failed"):
            service.serve_step(timeout=0)
        with pytest.raises(ServiceError, match="failed"):
            service.run(until_idle=0)
        with pytest.raises(ServiceError, match="failed"):
            service.reload(other_networks())
        with pytest.raises(ServiceError, match="failed"):
            service.reload_ids(tmp_path, *ids)
    finally:
        service.stop()


def test_a_restore_that_does_not_reproduce_the_old_digests_marks_the_service_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = store_pair(tmp_path, other_networks())
    service = make_service()
    try:
        failing_once(service.inference._networks["battle"], 1)
        real = startup_cache.weights_digest
        calls = itertools.count()
        # calls: expected (2), previous (2), then the restore's check (2): lie on the first
        monkeypatch.setattr(
            startup_cache,
            "weights_digest",
            lambda net: "0" * 64 if next(calls) == 4 else real(net),
        )
        with pytest.raises(ServiceError, match="restored"):
            service.reload_ids(tmp_path, *ids)
        with pytest.raises(ServiceError, match="failed"):
            service.serve_step(timeout=0)
    finally:
        service.stop()


def test_a_reload_of_networks_built_from_other_game_tables_is_refused(service: Any) -> None:
    fresh = other_networks()
    before = every_bucket(service)
    net = fresh["battle"]
    table = next(n for n, _ in net.named_buffers() if n not in net.state_dict())
    # a different table of the same shape (never in place: the tables may be shared objects)
    net.register_buffer(table, dict(net.named_buffers())[table] + 1, persistent=False)
    with pytest.raises(ServiceError, match="game"):
        service.reload(fresh)
    assert same_answers(every_bucket(service), before)


def test_the_wake_is_drained_even_when_the_first_gather_is_not_empty(service: Any) -> None:
    worker = attach(service)
    bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", bucket, queries)  # published and signalled
    assert service.serve_step(timeout=1) == 1
    worker.wait(section)
    assert service.rings[0].wait_request(timeout=0.05) is False  # no stale wake is left behind


def test_a_request_published_while_the_service_waits_is_served(service: Any) -> None:
    worker = attach(service)
    bucket, queries = bucket_queries("battle", 2)
    box: list[int] = []
    timer = threading.Timer(0.2, lambda: box.append(worker.submit(0, "battle", bucket, queries)))
    timer.start()
    started = time.monotonic()
    assert service.serve_step(timeout=10) == 1
    assert time.monotonic() - started < 5
    timer.join()
    assert len(worker.wait(box[0])) == 2


# -- the reload gate ------------------------------------------------------------------------------


START_SEED = 7  # the networks a ``Gated`` service starts with


class Gated:
    """A started service on the row-invariant oracle, with the calls of the gate recorded."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        cache_dir: Path | None = None,
        seed: int = 3,
        measured: bool = False,
    ) -> None:
        """``measured``: the start really runs its checks (or adopts them from ``cache_dir``), as
        ``wave_host.ensure_environment`` does; else its R-inv is a stated result."""
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.dir = tmp_path
        self.events: list[dict[str, Any]] = []
        self.rinv_runs: list[int] = []
        self.cross_runs: list[int] = []
        # its own networks: a reload copies into them, so shared ones would keep the last weights
        self.service = make_service(1, other_networks(START_SEED))
        oracle(self.service)
        real_run = rinv.run_rinv

        def counted_run(*a: Any, **k: Any) -> Any:
            self.rinv_runs.append(1)
            return real_run(*a, **k)

        monkeypatch.setattr(rinv, "run_rinv", counted_run)
        ports: Any = FakePorts()
        if measured:
            ports = dataclasses.replace(
                wave_host_ports(),
                probe_of=ports.probe_of,
                pool_of=ports.pool_of,
                pool_identity=lambda *_: "test pool",
                graph_queries_of=None,
            )
        else:
            monkeypatch.setattr(
                wave_host,
                "ensure_environment",
                lambda *a, **k: fp.fingerprint(
                    self.service.inference.config_hash, fp.r_inv_entry(True, 5, "cd" * 32)
                ),
            )
        real_cross = self.service.cross_worker_check

        def counted_cross(queries: Any, checks: int, seed: int) -> bool:
            self.cross_runs.append(checks)
            return real_cross(queries, checks, seed)

        self.service.cross_worker_check = counted_cross  # type: ignore[method-assign]
        self.args = argparse.Namespace(
            rinv_cache=None if cache_dir is None else str(cache_dir),
            rinv_checks=10,
            seed=seed,
            device="cpu",
            rinv_views=None,
        )
        self.start = self.service.ensure_environment(self.args, ports, tmp_path, self.events.append)
        self.start_runs = (len(self.rinv_runs), list(self.cross_runs))
        self.rinv_runs.clear()  # the start's own full checks are not a reload's
        self.cross_runs.clear()
        self.run_dir = tmp_path / "run"
        self.pairs: dict[int, tuple[str, str]] = {}

    def pair(self, n: int) -> tuple[str, str]:
        """Checkpoint pair ``n``; pair 0 holds the weights that the service started with."""
        if n not in self.pairs:
            nets = other_networks(START_SEED if n == 0 else 10 + n)
            self.pairs[n] = store_pair(self.run_dir, nets)
        return self.pairs[n]

    def reload(self, n: int, generation: int) -> dict[str, Any]:
        self.service.reload_ids(self.run_dir, *self.pair(n))
        return self.service.reload_gate(generation, self.events.append)

    def environment(self) -> dict[str, Any]:
        return fp.read_fingerprint(self.dir / fp.FINGERPRINT_FILE)

    def gates(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == "reload_gate"]


@pytest.fixture
def gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    g = Gated(tmp_path, monkeypatch)
    yield g
    g.service.stop()


def test_the_first_reload_after_start_runs_the_full_check_then_a_probe_passes_alone(
    gated: Gated,
) -> None:
    first = gated.reload(1, generation=1)
    assert first["gate"] == "full"
    assert gated.rinv_runs == [1]
    assert gated.cross_runs == [service_module.CROSS_CHECKS]
    second = gated.reload(2, generation=2)
    assert second["gate"] == "probe"  # the probe passed: no full check
    assert gated.rinv_runs == [1]
    assert gated.cross_runs == [service_module.CROSS_CHECKS, CROSS_PROBE_CHECKS]
    assert [(e["gate"], e["passed"]) for e in gated.gates()] == [("full", True), ("probe", True)]
    assert all(isinstance(e["seconds"], float) for e in gated.gates())


@pytest.fixture
def measured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A service whose start measured both full checks itself."""
    g = Gated(tmp_path, monkeypatch, measured=True)
    assert g.start_runs == (1, [service_module.CROSS_CHECKS])
    yield g
    g.service.stop()


def assert_full(gated: Gated, report: dict[str, Any], why: str) -> None:
    """Both full checks ran, and the event says why the start's did not stand."""
    assert report["gate"] == "full"
    assert "full_checks" not in report
    assert gated.rinv_runs == [1]
    assert gated.cross_runs == [service_module.CROSS_CHECKS]
    assert gated.gates()[-1]["start_checks"] == why


def test_the_first_reload_of_the_measured_weights_does_not_repeat_the_full_checks(
    measured: Gated,
) -> None:
    first = measured.reload(0, generation=1)
    assert first["gate"] == "probe"
    assert first["full_checks"] == "start"  # the hashed report says where they ran
    assert first["probe_queries"] > 0
    assert {tuple(k.split(":")[:2]) for k in first["probe"]} == {
        (role, str(i))
        for role in rl_roles()
        for i in range(len(measured.service.inference.buckets))
    }  # the probe still reaches every graph
    assert measured.rinv_runs == []
    assert measured.cross_runs == [CROSS_PROBE_CHECKS]  # and the sample still runs
    assert measured.gates()[-1]["start_checks"] == "stand"
    now, start = measured.environment()["r_inv"], measured.start["r_inv"]
    assert now["queries"] == start["queries"]
    assert now["report_sha256"] == sha256_hex(jcs({"prev": start["report_sha256"], "gate": first}))
    second = measured.reload(1, generation=2)  # other weights, and not the first reload
    assert second["gate"] == "probe"
    assert "full_checks" not in second
    assert measured.rinv_runs == []
    assert measured.cross_runs == [CROSS_PROBE_CHECKS, CROSS_PROBE_CHECKS]


def test_the_first_reload_of_other_weights_runs_the_full_checks(measured: Gated) -> None:
    assert_full(measured, measured.reload(1, 1), "the weights are not the measured ones")


def test_the_first_reload_in_a_changed_environment_runs_the_full_checks(
    measured: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "changed since the start")
    assert_full(measured, measured.reload(0, 1), "the environment changed")


@pytest.mark.parametrize("adopted", ["both", "rinv", "cross"])
def test_a_start_that_adopted_a_stored_result_runs_the_full_checks_on_its_first_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopted: str
) -> None:
    cache_dir = tmp_path / "cache"
    before = Gated(tmp_path / "before", monkeypatch, cache_dir, measured=True)
    before.service.stop()
    assert before.start_runs == (1, [service_module.CROSS_CHECKS])  # measured, and stored
    if adopted == "rinv":
        monkeypatch.setattr(startup_cache.RinvCache, "lookup_cross", lambda *_: False)
    if adopted == "cross":
        monkeypatch.setattr(startup_cache.RinvCache, "lookup", lambda *_: None)
    g = Gated(tmp_path / "after", monkeypatch, cache_dir, measured=True)
    try:
        assert g.start_runs == (
            1 if adopted == "cross" else 0,
            [service_module.CROSS_CHECKS if adopted == "rinv" else CROSS_PROBE_CHECKS],
        )
        assert_full(g, g.reload(0, 1), "the start did not measure and pass both")
    finally:
        g.service.stop()


def test_a_start_with_a_failed_cross_worker_check_runs_the_full_r_inv_on_its_first_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(InferenceService, "cross_worker_check", lambda *_: False)
    g = Gated(tmp_path, monkeypatch, measured=True)
    try:
        assert not g.service.mix_workers
        report = g.reload(0, 1)
        assert report["gate"] == "full"
        assert g.rinv_runs == [1]
        assert g.gates()[-1]["start_checks"] == "the start did not measure and pass both"
    finally:
        g.service.stop()


def test_a_failing_probe_runs_the_full_r_inv_although_nothing_changed(measured: Gated) -> None:
    batch_dependent(measured.service)
    measured.service.reload_ids(measured.run_dir, *measured.pair(0))
    with pytest.raises(RinvFailed, match="after a reload"):
        measured.service.reload_gate(1, measured.events.append)
    assert measured.rinv_runs == [1]
    assert measured.gates()[-1]["start_checks"] == "the probe failed"


def test_a_failing_sample_runs_the_full_cross_check_although_nothing_changed(
    measured: Gated,
) -> None:
    real = measured.service.cross_worker_check
    measured.service.cross_worker_check = (  # type: ignore[method-assign]
        lambda queries, checks, seed: checks != CROSS_PROBE_CHECKS and real(queries, checks, seed)
    )
    measured.reload(0, 1)
    assert measured.cross_runs == [service_module.CROSS_CHECKS]
    assert measured.service.mix_workers


def test_every_25th_reload_runs_the_full_checks_although_nothing_changed(
    measured: Gated,
) -> None:
    measured.service.reloads = 24  # the next one is the first gate and the 25th reload
    assert_full(measured, measured.reload(0, 1), "every 25th reload")
    assert measured.reload(1, 2)["gate"] == "probe"
    assert "start_checks" not in measured.gates()[-1]  # said for the first gate only


def test_every_25th_reload_runs_the_full_check(gated: Gated) -> None:
    gated.reload(1, 1)
    gated.service.reloads = 23
    assert gated.reload(2, 2)["gate"] == "probe"  # the 24th
    assert gated.reload(1, 3)["gate"] == "full"  # the 25th
    assert gated.reload(2, 4)["gate"] == "probe"  # the 26th
    assert gated.rinv_runs == [1, 1]
    assert service_module.RELOAD_FULL_EVERY == 25


def test_a_full_reload_check_is_given_the_ports_graph_queries(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[Any] = []
    real = rinv.run_rinv

    def recorded(*args: Any) -> Any:
        given.append(args[-1])
        return real(*args)

    monkeypatch.setattr(rinv, "run_rinv", recorded)
    started = gated.service._started
    assert started is not None
    started.ports.graph_queries_of = lambda *_: queries_of_widths("battle", 32)
    report = gated.reload(1, 1)
    assert report["gate"] == "full"
    assert [[rinv.query_key(q) for q in more] for more in given] == [
        [rinv.query_key(q) for q in queries_of_widths("battle", 32)]
    ]


def test_the_cross_check_runs_once_for_each_distinct_checkpoint_pair(gated: Gated) -> None:
    gated.reload(1, 1)  # full: the full cross check
    gated.service.reloads = 1
    for n, generation in ((2, 2), (1, 3), (2, 4), (3, 5), (3, 6)):
        gated.reload(n, generation)
    # pair 2 is new (sampled), pair 1 was seen by the full gate, pair 3 is new once
    assert gated.cross_runs == [service_module.CROSS_CHECKS, CROSS_PROBE_CHECKS, CROSS_PROBE_CHECKS]


def test_a_row_dependent_service_fails_the_probe_then_the_full_gate_and_raises(
    gated: Gated,
) -> None:
    gated.reload(1, 1)
    batch_dependent(gated.service)  # the reload made the replays depend on their rows
    runs = len(gated.rinv_runs)
    gated.service.reload_ids(gated.run_dir, *gated.pair(2))
    with pytest.raises(RinvFailed, match="after a reload"):
        gated.service.reload_gate(2, gated.events.append)
    assert len(gated.rinv_runs) == runs + 1  # the probe failed, so the full gate ran
    last = gated.gates()[-1]
    assert (last["gate"], last["passed"]) == ("full", False)


def test_a_non_finite_answer_fails_the_gate(gated: Gated) -> None:
    gated.reload(1, 1)
    real = gated.service.inference.forward_rows

    def poisoned(role: str, index: int, queries: Any) -> Any:
        logits, value, probabilities = real(role, index, queries)
        return logits + float("nan"), value, probabilities

    gated.service.inference.forward_rows = poisoned  # type: ignore[method-assign]
    gated.service.reload_ids(gated.run_dir, *gated.pair(2))
    with pytest.raises(RinvFailed):
        gated.service.reload_gate(2)


def test_a_reload_with_a_non_finite_weight_is_refused_before_anything_changes(
    gated: Gated,
) -> None:
    nets = other_networks()
    with torch.no_grad():
        next(iter(nets["battle"].parameters()))[...] = float("inf")
    before = {r: weights_digest(n) for r, n in gated.service.inference._networks.items()}
    with pytest.raises(ServiceError, match="not finite"):
        gated.service.reload(nets)
    assert before == {r: weights_digest(n) for r, n in gated.service.inference._networks.items()}


def test_the_chained_report_hash_is_deterministic_and_differs_by_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes = []
    for n, generation in enumerate((1, 1, 2)):
        g = Gated(tmp_path / f"s{n}", monkeypatch)
        try:
            report = g.reload(1, generation)
            entry = g.environment()["r_inv"]
            want = sha256_hex(jcs({"prev": "cd" * 32, "gate": report}))
            assert entry["report_sha256"] == want
            report2 = g.reload(2, generation + 10)  # the next gate chains onto this one
            assert g.environment()["r_inv"]["report_sha256"] == sha256_hex(
                jcs({"prev": want, "gate": report2})
            )
            assert entry["result"] == "passed"
            assert set(entry) == set(fp.R_INV_FIELDS)
            assert entry["report_sha256"] != "cd" * 32
            hashes.append(entry["report_sha256"])
        finally:
            g.service.stop()
    assert hashes[0] == hashes[1]
    assert hashes[0] != hashes[2]


def test_the_rewritten_environment_keeps_its_fields_and_fingerprint(gated: Gated) -> None:
    gated.reload(1, 1)
    now = gated.environment()
    assert set(now) == set(gated.start)
    assert fp.same_environment(now, gated.start)
    assert now["r_inv"]["report_sha256"] != gated.start["r_inv"]["report_sha256"]
    assert now["batching"] == "mixed"


def test_a_failing_sample_runs_the_full_cross_check_and_a_failing_full_one_falls_back(
    gated: Gated,
) -> None:
    gated.reload(1, 1)
    gated.cross_runs.clear()
    real = gated.service.cross_worker_check

    def sample_fails(queries: Any, checks: int, seed: int) -> bool:
        if checks == CROSS_PROBE_CHECKS:
            gated.cross_runs.append(checks)
            return False
        return real(queries, checks, seed)  # counted

    gated.service.cross_worker_check = sample_fails  # type: ignore[method-assign]
    gated.reload(2, 2)  # the sample fails, the full check passes: still mixing
    assert gated.cross_runs == [CROSS_PROBE_CHECKS, service_module.CROSS_CHECKS]
    assert gated.service.mix_workers

    def never(queries: Any, checks: int, seed: int) -> bool:
        return False

    gated.service.cross_worker_check = never  # type: ignore[method-assign]
    gated.reload(3, 3)
    assert not gated.service.mix_workers
    assert gated.service.batching == "per_worker"
    gated.reload(1, 4)  # not mixing: no cross check at all


def test_the_gate_needs_a_started_service_and_an_ungated_reload(
    tmp_path: Path, gated: Gated
) -> None:
    other = make_service(1)
    try:
        with pytest.raises(ServiceError, match="follows"):
            other.reload_gate(1)
    finally:
        other.stop()
    with pytest.raises(ServiceError, match="follows"):
        gated.service.reload_gate(1)  # nothing was reloaded
    gated.reload(1, 1)
    with pytest.raises(ServiceError, match="follows"):
        gated.service.reload_gate(2)  # the reload was gated already


def test_a_restarted_service_takes_the_full_gate_on_its_first_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a driver resume the session is a new process with a new service: nothing of the dead
    one (its gated reloads, its chain, the checkpoint pairs it checked) is read, so the first
    reload runs the full R-inv and the full cross-worker check, as the first reload of a run."""
    cache_dir = tmp_path / "cache"
    dead = Gated(tmp_path / "dead", monkeypatch, cache_dir)
    try:
        assert dead.reload(1, 1)["gate"] == "full"
        assert dead.reload(2, 2)["gate"] == "probe"  # the long-lived service skips the full gate
        assert dead.reload(3, 3)["gate"] == "probe"
    finally:
        dead.service.stop()
    resumed = Gated(tmp_path / "resumed", monkeypatch, cache_dir)  # same checkpoints, same cache
    try:
        first = resumed.reload(3, 3)
        assert first["gate"] == "full"
        assert first["r_inv"]["queries"] > 0
        assert resumed.rinv_runs  # the full R-inv ran again, not the dead service's cached verdict
        assert resumed.cross_runs  # and so did the cross-worker check, for a pair seen before
        assert resumed.reload(4, 4)["gate"] == "probe"
    finally:
        resumed.service.stop()


def test_the_gate_events_go_to_the_cache_directory_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    g = Gated(tmp_path / "w", monkeypatch, cache_dir)
    try:
        g.reload(1, 1)
        lines = (cache_dir / startup_cache.EVIDENCE_FILE).read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        assert [e["kind"] for e in events] == ["reload_gate"]
        assert events[0]["gate"] == "full"
        assert events[0]["passed"] is True
    finally:
        g.service.stop()


def serve_rows(service: InferenceService, order: list[list[EncodedQuery]], bucket: int) -> None:
    worker = attach(service)
    for half, queries in enumerate(order):
        section = worker.submit(half % 2, "battle", bucket, queries)
        while not service.serve_step(timeout=1):
            pass
        worker.wait(section)


def test_the_rows_kept_for_the_next_gate_do_not_depend_on_the_arrival_order() -> None:
    index, queries = bucket_queries("battle", 4)
    kept: list[list[str]] = []
    for order in ([queries[:2], queries[2:]], [queries[3:], queries[:1], queries[1:3]]):
        service = make_service(1)
        try:
            service.set_ready()
            serve_rows(service, order, index)
            reservoir = service._reservoirs[("battle", index)]
            kept.append([rinv.query_key(q) for q in reservoir.rows()])
        finally:
            service.stop()
    assert kept[0] == kept[1]
    assert len(kept[0]) == 4


def test_the_rows_kept_are_the_served_ones_when_a_worker_reuses_its_section_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker owns a section again once its answer is published, so it may write over the rows
    before the service goes on. Here that happens inside ``complete``."""
    index, queries = bucket_queries("battle", 4)
    service = make_service(1)
    real = service.rings[0].complete

    def complete(section: int, probabilities: torch.Tensor) -> None:
        views = service.sources[0].queries(section, service.rings[0].rows(section))
        real(section, probabilities)
        for view in views:
            for tensor in view.tensors().values():
                tensor.zero_()

    monkeypatch.setattr(service.rings[0], "complete", complete)
    try:
        service.set_ready()
        serve_rows(service, [queries[:2], queries[2:]], index)
        kept = service._reservoirs[("battle", index)].rows()
        assert {rinv.query_key(q) for q in kept} == {rinv.query_key(q) for q in queries}
    finally:
        service.stop()


def test_the_gate_probes_the_rows_served_in_the_previous_generation(gated: Gated) -> None:
    index, queries = bucket_queries("battle", 3)
    gated.service.set_ready()
    serve_rows(gated.service, [queries], index)
    kept = sorted((q for q in queries), key=startup_cache.row_rank)
    served = {rinv.query_key(q) for q in kept[: startup_cache.GATE_PER_BUCKET]}
    report = gated.reload(1, 1)
    probed = {k.split(":")[2] for k in report["probe"] if k.startswith(f"battle:{index}:")}
    assert served <= probed  # the rows of smallest rank, as served, are probed
    assert not gated.service._reservoirs  # the next generation starts empty
    again = gated.reload(2, 2)  # nothing was served since: the previous rows stay in use
    assert {k for k in again["probe"] if k.startswith(f"battle:{index}:")} == {
        k for k in report["probe"] if k.startswith(f"battle:{index}:")
    }
    assert {role for role, _ in (tuple(k.split(":")[:2]) for k in report["probe"])} == {
        "preview",
        "battle",
    }


def test_no_half_wave_is_served_before_the_reload_is_gated(gated: Gated) -> None:
    gated.service.set_ready()
    worker = attach(gated.service)
    index, queries = bucket_queries("battle", 2)
    gated.service.reload_ids(gated.run_dir, *gated.pair(1))
    worker.submit(0, "battle", index, queries)
    with pytest.raises(ServiceError, match="gate"):
        gated.service.serve_step(timeout=0.1)
    gated.service.reload_gate(1)
    assert gated.service.serve_step(timeout=1) == 1  # the section waited, now served


def test_a_failed_gate_leaves_the_service_refusing_to_serve(gated: Gated) -> None:
    gated.reload(1, 1)
    batch_dependent(gated.service)
    gated.service.reload_ids(gated.run_dir, *gated.pair(2))
    with pytest.raises(RinvFailed):
        gated.service.reload_gate(2)
    with pytest.raises(ServiceError, match="gate"):
        gated.service.serve_step(timeout=0.1)


def test_a_refused_reload_is_not_counted_and_leaves_nothing_to_gate(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = itertools.count()
    monkeypatch.setattr(startup_cache, "weights_digest", lambda net: f"{next(calls):064x}")
    with pytest.raises(ServiceError):
        gated.service.reload_ids(gated.run_dir, *gated.pair(1))
    monkeypatch.undo()
    assert gated.service.reloads == 0
    assert gated.service._reloaded is None


def test_a_failed_service_cannot_be_gated(gated: Gated) -> None:
    gated.reload(1, 1)
    gated.service.reload_ids(gated.run_dir, *gated.pair(2))
    gated.service._failed = True
    with pytest.raises(ServiceError, match="failed"):
        gated.service.reload_gate(2)


def test_the_environment_queries_stay_the_rinv_count_and_the_probe_count_is_in_the_report(
    gated: Gated,
) -> None:
    first = gated.reload(1, 1)
    full_queries = gated.environment()["r_inv"]["queries"]
    assert full_queries == first["r_inv"]["queries"]
    second = gated.reload(2, 2)
    assert gated.environment()["r_inv"]["queries"] == full_queries  # a probe gate keeps it
    assert second["probe_queries"] == len(second["probe"]) > 0
    assert "queries" not in second.get("r_inv", {}) or second["gate"] == "full"


def test_a_per_worker_fallback_keeps_the_file_so_a_rerun_can_write_it(gated: Gated) -> None:
    gated.reload(1, 1)

    def never(queries: Any, checks: int, seed: int) -> bool:
        return False

    gated.service.cross_worker_check = never  # type: ignore[method-assign]
    report = gated.reload(2, 2)
    assert report["batching"] == "per_worker"
    assert gated.environment()["batching"] == "mixed"  # the file keeps the start's record
    rewritten = gated.environment()
    wave_host.write_environment(str(gated.dir / fp.FINGERPRINT_FILE), gated.start)
    wave_host.write_environment(str(gated.dir / fp.FINGERPRINT_FILE), rewritten)


def test_the_public_reload_is_gated_like_a_reload_by_id(gated: Gated) -> None:
    gated.service.set_ready()
    worker = attach(gated.service)
    index, queries = bucket_queries("battle", 2)
    gated.service.reload(other_networks(31))
    assert gated.service.reloads == 1
    worker.submit(0, "battle", index, queries)
    with pytest.raises(ServiceError, match="gate"):
        gated.service.serve_step(timeout=0.1)
    report = gated.service.reload_gate(1)
    assert report["gate"] == "full"
    assert set(report["checkpoints"]) == {"preview", "battle"}
    assert gated.service.serve_step(timeout=1) == 1
    gated.service.reload(other_networks(32))
    assert gated.service.reload_gate(2)["gate"] == "probe"


def test_main_records_the_cuda_sync_event_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from areneon_ml.native_play import cuda_sync  # noqa: PLC0415

    asked: list[str] = []
    event = {"kind": "cuda_sync", "device": 0, "sync": "blocking"}

    def fake(device: torch.device, loader: Any = None) -> dict[str, Any]:
        asked.append(str(device))
        return event

    monkeypatch.setattr(cuda_sync, "set_blocking_sync", fake)
    config = tiny_config(tmp_path / "cfg.json")
    script = tmp_path / "w.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o700)
    ours = pipes_at(70, 1)
    try:
        code = service_module.main(
            [
                "--run-id", new_run_id(), "--workers", "1", "--worker-bin", str(script),
                "--environment-dir", str(tmp_path / "env"), "--device", "cpu",
                "--seeded-config", str(config), "--rows", "1",
                "--rinv-checks", "40", "--rinv-views", "30", "--stdio-base", "70",
            ]
        )  # fmt: skip
    finally:
        for fd in ours[0]:
            os.close(fd)
    assert code == 0
    assert asked == ["cpu"]
    assert 'evidence {"device":0,"kind":"cuda_sync","sync":"blocking"}' in capsys.readouterr().err
    assert "cuda_sync" not in json.dumps(
        fp.read_fingerprint(tmp_path / "env" / fp.FINGERPRINT_FILE)
    )
