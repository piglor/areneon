"""The inference service on the CPU twin with fake workers (ADR-034 I0/I2, #1682)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import PolicyNetwork, init_network
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv, setup
from areneon_ml.native_play import service as service_module
from areneon_ml.native_play.buckets import bucket_index, make_buckets
from areneon_ml.native_play.ring import RingProtocolError, WorkerRing, ring_name
from areneon_ml.native_play.service import InferenceService, ServiceError

from tests.ml.model.support import TINY_MODEL, game
from tests.ml.native_play.support import networks, pool, tiny_config

WIDTHS = (16, 32, 64, 128, 384)
ROWS = 4
CPU = torch.device("cpu")


def other_networks(seed: int = 99) -> dict[str, PolicyNetwork]:
    return {
        role: init_network(role, game(), TINY_MODEL, seed + n)
        for n, role in enumerate(("preview", "battle"))
    }


def make_service(
    workers: int = 1, nets: dict[str, PolicyNetwork] | None = None, mix: bool = True
) -> InferenceService:
    nets = nets if nets is not None else networks()
    return InferenceService(
        nets,
        setup.fillers(nets, game()),
        game(),
        run_id=uuid.uuid4().hex,
        workers=workers,
        device=CPU,
        rows=ROWS,
        widths=WIDTHS,
        timeout=5,
        mix_workers=mix,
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


def attach(service: InferenceService, index: int = 0) -> WorkerRing:
    ring = service.rings[index]
    return WorkerRing(
        os.path.basename(ring.path), service.params, ring.req_fd, ring.done_fd, timeout=5
    )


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


def play_games(workers: int) -> dict[int, str]:
    """Play every game through ``workers`` rings; the digest of each game's answers."""
    service = make_service(workers, mix=False)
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

        def poll(self) -> int | None:
            Proc.polls += 1
            return None if Proc.polls < 3 else 0

        def terminate(self) -> None: ...

        def wait(self) -> int:
            return 0

    service.processes = [Proc()]
    service.run()
    assert len(worker.wait(section)) == 2


def test_run_without_workers_ends_after_the_idle_time(service: Any) -> None:
    service.run(until_idle=0.05)


def test_a_service_needs_a_worker_and_cleans_up_when_a_ring_cannot_be_made() -> None:
    with pytest.raises(ServiceError, match="at least one"):
        make_service(0)
    run = uuid.uuid4().hex
    blocker = Path(service_module.__file__)  # any existing name: make ring 1 collide
    del blocker
    first = ring_name(run, 1)
    open(os.path.join("/dev/shm", first), "x").close()
    try:
        nets = networks()
        with pytest.raises(FileExistsError):
            InferenceService(
                nets,
                setup.fillers(nets, game()),
                game(),
                run_id=run,
                workers=2,
                device=CPU,
                rows=ROWS,
                widths=WIDTHS,
            )
        assert not os.path.exists(os.path.join("/dev/shm", ring_name(run, 0)))
    finally:
        os.unlink(os.path.join("/dev/shm", first))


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


def test_the_worker_command_follows_the_spawn_contract(service: Any) -> None:
    ring = service.rings[0]
    command = service.worker_command(0, "/bin/worker", "/tmp/inference-env.json")
    assert command == [
        "/bin/worker", "--policy", "ring",
        "--ring-name", os.path.basename(ring.path),
        "--ring-req-fd", str(ring.req_fd), "--ring-done-fd", str(ring.done_fd),
        "--service-pid", str(os.getpid()),
        "--encoder-version", service.encoder_version,
        "--environment", "/tmp/inference-env.json",
    ]  # fmt: skip
    assert service.encoder_version.startswith("enc1:")
    assert service.params.encoder_digest.hex() == service.encoder_version.split(":")[1]
    assert stat.S_IMODE(os.stat(ring.path).st_mode) == 0o600


def test_spawn_gives_each_worker_its_pipes_and_eventfds() -> None:
    service = make_service(2)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def popen(command: list[str], **kwargs: Any) -> Any:
        calls.append((command, kwargs))
        return object()

    try:
        service.spawn_workers("/bin/w", "/e/inference-env.json", stdio_base=3, popen=popen)
        assert [(k["stdin"], k["stdout"]) for _, k in calls] == [(3, 4), (5, 6)]
        for (_, kwargs), ring in zip(calls, service.rings, strict=True):
            assert kwargs["pass_fds"] == (ring.req_fd, ring.done_fd)
        assert (
            calls[0][0][calls[0][0].index("--ring-name") + 1]
            != calls[1][0][calls[1][0].index("--ring-name") + 1]
        )

        def refuse(command: list[str], **kwargs: Any) -> Any:
            raise FileNotFoundError("missing")

        with pytest.raises(ServiceError, match="could not be started"):
            service.spawn_workers("/nope", "e", popen=refuse)
    finally:
        service.processes = []
        service.stop()


def test_a_real_spawn_passes_the_arguments_and_the_stdio(tmp_path: Path) -> None:
    script = tmp_path / "worker.sh"
    script.write_text('#!/bin/sh\necho "$@"\nls /proc/self/fd | tr "\\n" " " >&2\n')
    script.chmod(0o700)
    service = make_service(1)
    read_out, write_out = os.pipe()
    read_in, write_in = os.pipe()
    base_in, base_out = os.dup2(read_in, 60), os.dup2(write_out, 61)
    try:
        service.spawn_workers(str(script), "env.json", stdio_base=60)
        service.processes[0].wait()
        os.close(write_out)
        text = os.read(read_out, 4096).decode()
        assert "--policy ring --ring-name areneon-ring-" in text
        assert "--environment env.json" in text
        assert (base_in, base_out) == (60, 61)
    finally:
        for fd in (read_out, read_in, write_in, 60, 61):
            os.close(fd)
        service.stop()


# -- environment and main -----------------------------------------------------------------------


def test_main_runs_r_inv_writes_the_environment_and_starts_the_workers(tmp_path: Path) -> None:
    config = tiny_config(tmp_path / "cfg.json")
    script = tmp_path / "w.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o700)
    pipes = [os.pipe() for _ in range(1)]
    os.dup2(pipes[0][0], 70)
    os.dup2(pipes[0][1], 71)
    run = uuid.uuid4().hex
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
        for fd in (*pipes[0], 70, 71):
            os.close(fd)
    assert code == 0
    document = fp.read_fingerprint(tmp_path / "env" / fp.FINGERPRINT_FILE)
    assert document["r_inv"]["result"] == "passed"
    assert {k: document[k] for k in fp.SERVICE_FIELDS} == {
        "transport": "service",
        "workers": 1,
        "gpus": 1,
        "host_register": "copy",
    }
    assert not os.path.exists(os.path.join("/dev/shm", ring_name(run, 0)))
    json.dumps(document)


def test_stop_terminates_workers_still_running() -> None:
    service = make_service(1)
    sleeper = subprocess.Popen(["sleep", "30"])
    service.processes = [sleeper]
    service.stop()
    assert sleeper.returncode is not None
    assert service.rings == []
