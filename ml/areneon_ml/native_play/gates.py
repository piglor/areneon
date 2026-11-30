"""Measurements behind gates G-0 and G-b (ADR-032 §8). They need a CUDA device; run them by hand.

G-0 asks two questions of the platform (WSL2 here): does pinned host memory give an H2D copy that
is asynchronous to the CPU and can overlap compute (torch ``pin_memory``, and a foreign buffer
registered with ``cudaHostRegister``), and is blocking synchronisation honoured, so the issuing
thread waiting on the GPU burns no CPU. G-b is the replay rate of the bucketed forward on an idle
card, with a stated candidate mix. Every figure is a measurement of one machine at one time.
"""

from __future__ import annotations

import ctypes
import importlib
import mmap
import os
import random
import time
from collections.abc import Sequence
from typing import Any

import torch

from areneon_ml.native_play.buckets import bucket_index
from areneon_ml.native_play.inference import BucketedInference

MB = 1024 * 1024


def _busy_kernel(stream: torch.cuda.Stream, seconds: float) -> None:  # pragma: no cover
    """Queue about ``seconds`` of matmuls on ``stream`` (calibrated, not exact)."""
    a = torch.randn(4096, 4096, device="cuda")
    with torch.cuda.stream(stream):
        for _ in range(3):  # warm-up
            a @ a
    stream.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
    with torch.cuda.stream(stream):
        start.record(stream)
        for _ in range(16):
            a @ a
        end.record(stream)
    end.synchronize()
    each = start.elapsed_time(end) / 16 / 1000
    with torch.cuda.stream(stream):
        for _ in range(max(1, int(seconds / each))):
            a @ a


def blocking_wait(variant: str) -> dict[str, Any]:  # pragma: no cover
    """CPU time against wall time while waiting on about 1 s of GPU work, in a fresh process.

    ``variant``: ``default`` (torch's default scheduling), ``device-flag`` (``cudaSetDeviceFlags``
    with ``cudaDeviceScheduleBlockingSync`` before any CUDA call), ``event-blocking`` (a
    ``torch.cuda.Event(blocking=True)``) or ``poll-sleep`` (``event.query()`` and a 1 ms sleep).
    A wait that blocks shows a CPU share far below 1.
    """
    if variant == "device-flag":
        cudart = importlib.import_module("cuda.bindings.runtime")

        status = cudart.cudaSetDeviceFlags(cudart.cudaDeviceScheduleBlockingSync)
        flag_status = str(status[0] if isinstance(status, tuple) else status)
        torch.cuda.init()  # type: ignore[no-untyped-call]
        flag_status += f", flags read back: {cudart.cudaGetDeviceFlags()[1]}"
    else:
        flag_status = "n/a"
    torch.cuda.init()  # type: ignore[no-untyped-call]
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    _busy_kernel(stream, 1.0)
    event = torch.cuda.Event(blocking=variant == "event-blocking")  # type: ignore[no-untyped-call]
    event.record(stream)
    cpu0, wall0 = time.thread_time(), time.perf_counter()
    if variant == "poll-sleep":  # not a CUDA wait at all: ask, then sleep a millisecond
        while not event.query():  # type: ignore[no-untyped-call]
            time.sleep(0.001)
    else:
        event.synchronize()
    cpu, wall = time.thread_time() - cpu0, time.perf_counter() - wall0
    return {
        "variant": variant,
        "set_flags_status": flag_status,
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "cpu_share": round(cpu / wall, 3) if wall else None,
    }


def _timed_copy(  # pragma: no cover (needs a CUDA device and timing)
    src: torch.Tensor, dst: torch.Tensor, stream: torch.cuda.Stream
) -> dict[str, float]:
    """The CPU-side return time of an async H2D copy and its completion time (seconds)."""
    with torch.cuda.stream(stream):
        done = torch.cuda.Event()  # type: ignore[no-untyped-call]
        t0 = time.perf_counter()
        dst.copy_(src, non_blocking=True)
        returned = time.perf_counter() - t0
        done.record(stream)
    done.synchronize()
    return {"return_s": returned, "complete_s": time.perf_counter() - t0}


def pinned_memory(size_mb: int = 256) -> dict[str, Any]:  # pragma: no cover
    """G-0: pinned H2D asynchrony and compute overlap (``pin_memory``, a registered buffer)."""
    n = size_mb * MB // 4
    dst = torch.empty(n, device="cuda")
    copy_stream, compute_stream = torch.cuda.Stream(), torch.cuda.Stream()  # type: ignore[no-untyped-call]
    result: dict[str, Any] = {"size_mb": size_mb}
    pageable = torch.randn(n)
    pinned = torch.randn(n).pin_memory()
    _timed_copy(pinned, dst, copy_stream)  # warm-up
    result["pageable"] = _timed_copy(pageable, dst, copy_stream)
    result["torch_pinned"] = _timed_copy(pinned, dst, copy_stream)
    result["pinned_is_pinned"] = bool(pinned.is_pinned())

    # Overlap: a fixed amount of compute and of pinned copying, alone and together on two streams.
    a = torch.randn(4096, 4096, device="cuda")

    def timed(compute: bool, copy: bool) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if compute:
            with torch.cuda.stream(compute_stream):
                for _ in range(20):
                    a @ a
        if copy:
            with torch.cuda.stream(copy_stream):
                for _ in range(10):
                    dst.copy_(pinned, non_blocking=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    timed(True, True)  # warm-up
    alone_compute, alone_copy = timed(True, False), timed(False, True)
    together = timed(True, True)
    result["overlap"] = {
        "compute_alone_s": round(alone_compute, 4),
        "copy_alone_s": round(alone_copy, 4),
        "together_s": round(together, 4),
        "saved_s": round(alone_compute + alone_copy - together, 4),
    }

    # A foreign buffer (an anonymous mmap, as the Rust side would hand over) registered in place.
    foreign: dict[str, Any] = {}
    try:
        cudart = importlib.import_module("cuda.bindings.runtime")

        buffer = mmap.mmap(-1, size_mb * MB)
        address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
        status = cudart.cudaHostRegister(address, size_mb * MB, cudart.cudaHostRegisterPortable)
        code = status[0] if isinstance(status, tuple) else status
        foreign["register_status"] = str(code)
        if int(code) == 0:
            tensor = torch.frombuffer(buffer, dtype=torch.float32)
            tensor.normal_()
            foreign["copy"] = _timed_copy(tensor, dst, copy_stream)
            foreign["roundtrip_equal"] = bool(torch.equal(dst.cpu(), tensor))
            cudart.cudaHostUnregister(address)
    except Exception as exc:
        foreign["error"] = f"{type(exc).__name__}: {exc}"[:200]
    result["cudaHostRegister"] = foreign
    return result


def median_mix(preview_share: float = 0.05) -> list[tuple[str, int]]:
    """The G-b candidate mix: ``(role, candidates)`` pairs with their weights as repetitions.

    Battle decisions use the committed choice corpus's engine-enumerated counts of the ordinary
    situations (46 to 98 candidates, median 62); Team Preview is 360 candidates (bucket 384).
    """
    battle = [46, 54, 56, 62, 62, 70, 94, 98]
    previews = max(1, round(len(battle) * preview_share / (1 - preview_share)))
    return [("battle", n) for n in battle] + [("preview", 360)] * previews


def graph_rate(
    inference: BucketedInference,
    queries: dict[tuple[str, int], Any],
    mix: Sequence[tuple[str, int]],
    seconds: float,
    seed: int,
) -> dict[str, Any]:  # pragma: no cover
    """G-b: decisions per second of full replays drawn from ``mix`` (full buckets of real rows).

    Three rates, each over the same seeded draw of buckets from the mix:

    * ``graph_only``: the captured graph alone, inputs resident (CUDA events);
    * ``pipeline``: H2D from pinned buffers, the graph, D2H of logits, value and probabilities, and
      a blocking wait per replay: the GPU side of the loop with the host's packing already done;
    * ``end_to_end_python``: the same with the packing done by the Python ``collate`` for every
      replay, which the native host replaces by Rust writing pinned buffers (a lower bound).

    ``queries`` maps (role, candidates) to an encoded query of that count.
    """
    rng = random.Random(seed)
    draws = [mix[rng.randrange(len(mix))] for _ in range(4096)]
    prepared: dict[tuple[str, int], Any] = {}
    for role, n in set(mix):
        index = bucket_index(n, inference.buckets)
        rows = inference.buckets[index].rows
        prepared[(role, n)] = inference.prepare(role, index, [queries[(role, n)]] * rows, pin=True)
    for (role, n), host in prepared.items():  # warm every bucket
        inference.replay(role, bucket_index(n, inference.buckets), host)
    result: dict[str, Any] = {}
    for name in ("pipeline", "end_to_end_python"):
        counts: dict[str, int] = {}
        decisions = replays = 0
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            role, n = draws[replays % len(draws)]
            index = bucket_index(n, inference.buckets)
            rows = inference.buckets[index].rows
            if name == "pipeline":
                inference.replay(role, index, prepared[(role, n)])
            else:
                inference.forward_rows(role, index, [queries[(role, n)]] * rows)
            decisions += rows
            replays += 1
            key = f"{role}:{inference.buckets[index].max_candidates}"
            counts[key] = counts.get(key, 0) + 1
        wall = time.perf_counter() - start
        result[name] = {
            "decisions": decisions,
            "replays": replays,
            "wall_s": round(wall, 3),
            "decisions_per_s": round(decisions / wall),
            "bucket_replays": dict(sorted(counts.items())),
        }
    milliseconds = {
        f"{role}:{inference.buckets[bucket_index(n, inference.buckets)].max_candidates}": round(
            inference.graph_milliseconds(role, bucket_index(n, inference.buckets), 50), 3
        )
        for role, n in sorted(set(mix))
    }
    weights: dict[str, int] = {}
    for role, n in draws:
        key = f"{role}:{inference.buckets[bucket_index(n, inference.buckets)].max_candidates}"
        weights[key] = weights.get(key, 0) + 1
    rows = inference.buckets[0].rows
    mean_ms = sum(milliseconds[k] * w for k, w in weights.items()) / len(draws)
    result["graph_only"] = {
        "ms_per_replay": milliseconds,
        "mix_weights": dict(sorted(weights.items())),
        "decisions_per_s": round(rows / (mean_ms / 1000)),
    }
    result["load_average"] = os.getloadavg()
    return result
