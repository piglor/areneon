"""The inference service's control channel: ``service-control/1`` on a pipe pair, and the
parent binding of a run-lifetime service."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.native_play import service as service_module
from areneon_ml.native_play.ring import ring_name
from areneon_ml.native_play.service import InferenceService, ServiceError
from areneon_ml.native_play.startup_cache import weights_digest

from tests.ml.native_play.test_service import (
    Gated,
    attach,
    batch_dependent,
    bucket_queries,
    other_networks,
    pipes_at,
    store_pair,
)


@pytest.fixture
def gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    g = Gated(tmp_path, monkeypatch)
    g.service.set_ready()
    yield g
    g.service.stop()


def lines(*requests: Any) -> bytes:
    return b"".join(
        (r if isinstance(r, bytes) else json.dumps(r).encode()) + b"\n" for r in requests
    )


def reload_request(g: Gated, n: int, generation: int) -> dict[str, Any]:
    preview, battle = g.pair(n)
    return {"kind": "reload", "generation": generation, "preview": preview, "battle": battle}


def write_all(fd: int, data: bytes) -> None:
    while data:
        data = data[os.write(fd, data) :]


def converse(g: Gated, payload: bytes, *, eof: bool = True) -> tuple[int, list[dict[str, Any]]]:
    """Feed ``payload`` on a pipe (closed after it when ``eof``), serve until the channel ends,
    and return the exit code and the replies."""
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()

    def feed() -> None:  # a pipe holds 64 KiB: a larger payload is written as it is read
        with contextlib.suppress(OSError):
            write_all(req_w, payload)
            if eof:
                os.close(req_w)

    writer = threading.Thread(target=feed)
    writer.start()
    try:
        code = g.service.serve_control(g.run_dir, req_r, rep_w, until_idle=0.3)
    finally:
        for fd in (req_r, rep_w):
            os.close(fd)
        writer.join(timeout=5)
        if not eof:
            with contextlib.suppress(OSError):
                os.close(req_w)
    data = os.read(rep_r, 1 << 20)
    os.close(rep_r)
    return code, [json.loads(line) for line in data.splitlines()]


def ring_paths(service: InferenceService) -> list[str]:
    return [r.path for r in service.rings]


def test_a_reload_replies_with_the_served_digests_and_the_gate_kind(gated: Gated) -> None:
    code, replies = converse(gated, lines(reload_request(gated, 1, 1), reload_request(gated, 2, 2)))
    assert code == 0
    first, second = replies
    assert (first["kind"], first["generation"], first["gate"], first["passed"]) == (
        "reloaded",
        1,
        "full",
        True,
    )
    assert second["gate"] == "probe"
    assert second["generation"] == 2
    assert set(first["served"]) == {"preview", "battle"}
    assert all(len(d) == 64 for d in first["served"].values())
    assert first["served"] != second["served"]
    assert gated.environment()["r_inv"]["report_sha256"] != "cd" * 32  # the gate chained it


def test_a_reload_while_a_section_is_pending_is_refused(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = attach(gated.service)
    bucket, queries = bucket_queries("battle", 2)
    worker.submit(0, "battle", bucket, queries)
    # hold the loop's own serving back so the section is still pending when the request is read
    monkeypatch.setattr(gated.service, "serve_step", lambda *a, **k: 0)
    code, replies = converse(gated, lines(reload_request(gated, 1, 1)))
    assert code == 0
    assert replies[0]["kind"] == "refused"
    assert "answered first" in replies[0]["rule"]
    assert gated.service.reloads == 0


def test_bad_ids_are_refused_and_the_old_weights_keep_serving(gated: Gated) -> None:
    before = {r: weights_digest(n) for r, n in gated.service.inference._networks.items()}
    good = reload_request(gated, 1, 1)
    bad = {**good, "preview": "0" * 64}
    worker = attach(gated.service)
    section_bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", section_bucket, queries)
    code, replies = converse(gated, lines(bad, {"kind": "status"}, good))
    assert code == 0
    assert [r["kind"] for r in replies] == ["refused", "status", "reloaded"]
    assert "rule" in replies[0]
    assert replies[1]["replays"] >= 1  # the old weights answered the published section
    assert len(worker.wait(section)) == 2
    assert replies[2]["served"] != before  # and a good pair reloads afterwards


def test_a_failed_full_gate_replies_then_exits_one(gated: Gated) -> None:
    gated.reload(1, 1)
    batch_dependent(gated.service)
    code, replies = converse(gated, lines(reload_request(gated, 2, 2), {"kind": "status"}))
    assert code == 1
    assert len(replies) == 1  # nothing is read after the failed gate
    assert replies[0]["kind"] == "refused"
    assert "after a reload" in replies[0]["rule"]


def test_a_gate_that_cannot_run_refuses_and_exits_one(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*a: Any, **k: Any) -> Any:
        raise ServiceError("the service failed: its weights could not be restored")

    monkeypatch.setattr(gated.service, "reload_gate", broken)
    code, replies = converse(gated, lines(reload_request(gated, 1, 1)))
    assert code == 1
    assert replies[0]["kind"] == "refused"
    assert "failed" in replies[0]["rule"]


def test_a_service_that_could_not_restore_its_weights_exits_one(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*a: Any, **k: Any) -> Any:
        gated.service._failed = True
        raise ServiceError("the service failed: its weights could not be restored")

    monkeypatch.setattr(gated.service, "reload_ids", broken)
    code, replies = converse(gated, lines(reload_request(gated, 1, 1), {"kind": "status"}))
    assert code == 1
    assert [r["kind"] for r in replies] == ["refused"]


def test_status_reports_the_failed_sections_workers_and_replays(gated: Gated) -> None:
    worker = attach(gated.service)
    bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", bucket, queries)
    gated.service.serve_step(timeout=1)
    worker.wait(section)
    code, replies = converse(gated, lines({"kind": "status"}))
    assert code == 0
    assert replies == [
        {
            "kind": "status",
            "failed_sections": 0,
            "workers_alive": False,
            "replays": gated.service.replays_served,
        }
    ]
    assert replies[0]["replays"] >= 1


def test_failed_sections_are_counted(gated: Gated, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = attach(gated.service)
    bucket, queries = bucket_queries("battle", 2)
    worker.submit(0, "battle", bucket, queries)

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("device lost")

    monkeypatch.setattr(gated.service.inference, "forward_rows", boom)
    with pytest.raises(RuntimeError):
        gated.service.serve_step(timeout=1)
    monkeypatch.undo()
    assert gated.service.failed_sections == 1


def test_stop_and_end_of_input_both_unlink_the_rings(gated: Gated) -> None:
    paths = ring_paths(gated.service)
    assert all(os.path.exists(p) for p in paths)
    code, replies = converse(gated, lines({"kind": "stop"}, {"kind": "status"}), eof=False)
    assert (code, replies) == (0, [])  # the request after stop is never read
    assert not any(os.path.exists(p) for p in paths)
    assert gated.service.rings == []


def test_a_quiet_channel_ends_after_the_idle_time(gated: Gated) -> None:
    code, replies = converse(gated, b"", eof=False)
    assert (code, replies) == (0, [])


def test_end_of_input_stops_the_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = Gated(tmp_path, monkeypatch)
    paths = ring_paths(g.service)
    code, replies = converse(g, b"")
    assert (code, replies) == (0, [])
    assert not any(os.path.exists(p) for p in paths)
    assert g.service.rings == []


@pytest.mark.parametrize(
    "request_line",
    [
        {"kind": "dance"},
        {"kind": "status", "extra": 1},
        {"kind": "stop", "now": True},
        {"kind": "reload", "generation": 1, "preview": "a"},
        {"kind": "reload", "generation": "1", "preview": "a", "battle": "b"},
        {"kind": "reload", "generation": True, "preview": "a", "battle": "b"},
        {"kind": "reload", "generation": 1, "preview": 2, "battle": "b"},
        {"generation": 1},
        {"kind": 3},
        [1, 2],
        b"not json",
        b"\xff\xfe",
        b"",
    ],
)
def test_unknown_or_malformed_requests_are_refused_and_the_service_continues(
    gated: Gated, request_line: Any
) -> None:
    code, replies = converse(gated, lines(request_line, {"kind": "status"}))
    assert code == 0
    assert [r["kind"] for r in replies] == ["refused", "status"]
    assert isinstance(replies[0]["rule"], str)


def test_a_request_split_across_reads_and_two_in_one_read_are_handled(gated: Gated) -> None:
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    try:
        os.write(req_w, b'{"kind": "sta')

        def finish() -> None:
            time.sleep(0.2)
            os.write(req_w, b'tus"}\n{"kind": "status"}\n')
            os.close(req_w)

        t = threading.Thread(target=finish)
        t.start()
        code = gated.service.serve_control(gated.run_dir, req_r, rep_w)
        t.join()
    finally:
        os.close(req_r)
        os.close(rep_w)
    data = os.read(rep_r, 1 << 20)
    os.close(rep_r)
    assert code == 0
    assert [json.loads(x)["kind"] for x in data.splitlines()] == ["status", "status"]


def test_a_line_without_an_end_beyond_the_limit_is_refused_and_ends_the_service(
    gated: Gated,
) -> None:
    code, replies = converse(gated, b"x" * (service_module.CONTROL_MAX_LINE + 1), eof=False)
    assert code == 1
    assert replies[0]["kind"] == "refused"
    assert "limit" in replies[0]["rule"]


def test_a_request_is_answered_while_nothing_is_published_and_serving_goes_on(
    gated: Gated,
) -> None:
    worker = attach(gated.service)
    bucket, queries = bucket_queries("battle", 2)
    section = worker.submit(0, "battle", bucket, queries)
    code, replies = converse(gated, lines({"kind": "status"}))
    assert code == 0
    assert replies[0]["replays"] >= 1  # the half-wave was answered before the request
    assert len(worker.wait(section)) == 2


# -- the parent binding ---------------------------------------------------------------------

REQUIRED = [
    "--run-id", "ab", "--workers", "1", "--worker-bin", "w", "--environment-dir", "e",
    "--run-dir", "r",
]  # fmt: skip


def test_a_wrong_parent_pid_exits_with_a_rule(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "_set_pdeathsig", lambda *a: None)
    code = service_module.main([*REQUIRED, "--control", "--parent-pid", str(os.getppid() + 1)])
    assert code == 1
    assert "parent is not --parent-pid" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--control"], ["--parent-pid", "1"]])
def test_control_and_parent_pid_go_together(
    capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    assert service_module.main([*REQUIRED, *extra]) == 1
    assert "given together" in capsys.readouterr().err


def test_the_parent_signal_call_succeeds_and_can_be_cleared() -> None:
    service_module._set_pdeathsig(0)  # signal 0: the same call, nothing delivered
    service_module.bind_to_parent(os.getppid())  # the right parent passes
    service_module._set_pdeathsig(0)  # and leave this process as it was


def test_control_needs_a_run_dir(capsys: pytest.CaptureFixture[str]) -> None:
    without = REQUIRED[:-2]
    assert service_module.main([*without, "--control", "--parent-pid", "1"]) == 1
    assert "--run-dir" in capsys.readouterr().err


def test_main_in_control_mode_serves_the_channel_until_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "_set_pdeathsig", lambda *a: None)
    run_dir = tmp_path / "run"
    first, ids = store_pair(run_dir, other_networks(5)), store_pair(run_dir, other_networks(6))
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    os.write(
        req_w,
        lines(
            {"kind": "status"},
            {"kind": "reload", "generation": 1, "preview": ids[0], "battle": ids[1]},
            {"kind": "stop"},
        ),
    )
    script = tmp_path / "w.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o700)
    ours = pipes_at(74, 1)
    run = uuid.uuid4().hex
    try:
        code = service_module.main(
            [
                "--run-id", run, "--workers", "1", "--worker-bin", str(script),
                "--environment-dir", str(tmp_path / "env"), "--device", "cpu",
                "--preview", first[0], "--battle", first[1], "--rows", "1",
                "--rinv-checks", "40", "--rinv-views", "30", "--stdio-base", "74",
                "--run-dir", str(run_dir), "--control", "--parent-pid", str(os.getppid()),
            ],
            None,
            (req_r, rep_w),
        )  # fmt: skip
    finally:
        for fd in (*ours[0], req_r, req_w, rep_w):
            os.close(fd)
    replies = [json.loads(x) for x in os.read(rep_r, 1 << 20).splitlines()]
    os.close(rep_r)
    assert code == 0
    assert [r["kind"] for r in replies] == ["status", "reloaded"]
    assert replies[1]["gate"] == "full"
    assert replies[1]["passed"] is True
    assert not os.path.exists(os.path.join("/dev/shm", ring_name(run, 0)))


def test_a_process_bound_to_its_parent_dies_with_it() -> None:
    child = (
        "import os, time\n"
        "from areneon_ml.native_play import service\n"
        "service.bind_to_parent(os.getppid())\n"
        "print('bound', flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = (
        "import subprocess, sys, time\n"
        f"args = [sys.executable, '-c', {child!r}]\n"
        "p = subprocess.Popen(args, stdout=subprocess.PIPE, text=True)\n"
        "print(p.pid, p.stdout.readline().strip(), flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    pid_text, word = proc.stdout.readline().split()
    pid = int(pid_text)
    assert word == "bound"
    proc.kill()
    proc.wait()
    deadline = time.monotonic() + 10
    try:
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                return
        raise AssertionError("the bound process outlived its parent")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
