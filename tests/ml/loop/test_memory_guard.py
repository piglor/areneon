"""The operational memory guard and ``--max-concurrent-starts`` of the driver (#1394)."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from areneon_ml.loop import memory_guard as guard
from areneon_ml.loop.games_overlap import GamesOverlap
from areneon_ml.loop.native_run import DEFAULT_WRITERS, NativeRequest
from areneon_ml.loop.play import (
    MemberPair,
    NodePlayer,
    PlayError,
    PlayRequest,
    PopulationPlayRequest,
)

GIB = 1 << 30


def meminfo(tmp_path: Path, available_gib: float, swap_gib: float = 0.0) -> Path:
    path = tmp_path / "meminfo"
    path.write_text(
        f"MemTotal:       99999999 kB\nMemAvailable:   {int(available_gib * GIB) // 1024} kB\n"
        f"SwapFree:       {int(swap_gib * GIB) // 1024} kB\n",
        encoding="ascii",
    )
    return path


def metrics(run: Path, name: str, body: object) -> None:
    (run / "metrics").mkdir(parents=True, exist_ok=True)
    (run / "metrics" / name).write_text(json.dumps(body), encoding="utf-8")


def peaks(game: object, worker: object) -> dict[str, object]:
    return {"peak_rss_bytes": {"game_process": game, "policy_worker": worker}}


def test_available_is_memavailable_and_swap_is_not_counted(tmp_path: Path) -> None:
    assert guard.available_bytes(meminfo(tmp_path, 10, 6)) == 10 * GIB


def test_available_without_swap_or_without_the_file(tmp_path: Path) -> None:
    only = tmp_path / "m"
    only.write_text("MemAvailable: 1024 kB\nBogus line\nSwapFree: x kB\n")
    assert guard.available_bytes(only) == 1024 * 1024
    only.write_text("MemTotal: 5 kB\n")
    assert guard.available_bytes(only) is None
    assert guard.available_bytes(tmp_path / "missing") is None


def test_default_estimate_when_nothing_was_measured(tmp_path: Path) -> None:
    found = guard.estimate(tmp_path / "metrics", 2, 4)
    assert not found.learned
    assert found.per_process_bytes == (
        guard.DEFAULT_GAME_PROCESS_BYTES + 8 * guard.DEFAULT_POLICY_WORKER_BYTES
    )


def test_estimate_is_learned_from_the_newest_file_that_has_both_peaks(tmp_path: Path) -> None:
    metrics(
        tmp_path, "g000001.json", {"peak_rss_bytes": {"game_process": 100, "policy_worker": 10}}
    )
    metrics(tmp_path, "g000002.json", {"peak_rss_bytes": {"driver": 5}})  # no worker peaks
    metrics(tmp_path, "g000003.json", {"peak_rss_bytes": "junk"})
    metrics(tmp_path, "g000004.json", [])
    (tmp_path / "metrics" / "g000005.json").write_text("{not json")
    metrics(
        tmp_path, "g000006.json", {"peak_rss_bytes": {"game_process": True, "policy_worker": 1}}
    )
    found = guard.estimate(tmp_path / "metrics", 3, 2)
    assert found.learned
    assert found.per_process_bytes == 100 + 10 * 3 * 2
    metrics(tmp_path, "g000007.json", peaks(7, 1))
    assert guard.estimate(tmp_path / "metrics", 1, 1).per_process_bytes == 8


def test_largest_fit_leaves_the_driver_reserve() -> None:
    assert guard.largest_fit(guard.DRIVER_RESERVE_BYTES - 1, 100) == 0
    assert guard.largest_fit(guard.DRIVER_RESERVE_BYTES + 1000, 100) == 10


def test_check_passes_at_the_limit_and_refuses_above_with_the_largest_fit(tmp_path: Path) -> None:
    run = tmp_path / "run"
    per = 1 * GIB
    metrics(
        run,
        "g000001.json",
        {"peak_rss_bytes": {"game_process": per // 2, "policy_worker": per // 2}},
    )
    info = meminfo(tmp_path, 11, 6)  # 11 GiB - 4 reserve = 7 processes of 1 GiB; swap ignored

    def check(processes: int) -> None:
        guard.check(
            game_processes=processes,
            policy_workers=1,
            members=1,
            metrics_dir=run / "metrics",
            meminfo=info,
        )

    check(7)
    with pytest.raises(guard.MemoryGuardError) as err:
        check(9)
    text = str(err.value)
    assert "largest --game-processes that fits is 7" in text
    assert "measured in the last generation" in text
    assert "--no-memory-guard" in text


def test_check_names_the_default_and_zero_fit(tmp_path: Path) -> None:
    with pytest.raises(guard.MemoryGuardError, match=r"default.*fits is 0"):
        guard.check(
            game_processes=1,
            policy_workers=1,
            members=1,
            metrics_dir=tmp_path / "metrics",
            meminfo=meminfo(tmp_path, 1),
        )


def test_check_is_silent_without_meminfo(tmp_path: Path) -> None:
    guard.check(
        game_processes=999,
        policy_workers=1,
        members=1,
        metrics_dir=tmp_path,
        meminfo=tmp_path / "missing",
    )


def player(tmp_path: Path, script: str, **extra: object) -> NodePlayer:
    scripts = tmp_path / "packages/showdown-bridge/scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "play-generation.ts").write_text(script)
    return NodePlayer(
        repo=tmp_path,
        node=sys.executable,
        node_flags=(),  # Python stands in for Node
        worker_python="/venv/python",
        run_dir=tmp_path / "run",
        config_path=tmp_path / "run" / "run-config.json",
        engine_data=tmp_path / "data.json",
        encoder_version="enc1:x",
        **extra,  # type: ignore[arg-type]
    )


def argv_script(out: Path) -> str:
    return f"import sys, json; open({str(out)!r}, 'w').write(json.dumps(sys.argv[1:]))"


def test_max_concurrent_starts_is_passed_only_when_given(tmp_path: Path) -> None:
    out = tmp_path / "argv.json"
    request = PlayRequest(1, "policy:x", "p" * 64, "b" * 64, tmp_path / "w")
    player(tmp_path, argv_script(out)).play(request)
    assert "--max-concurrent-starts" not in json.loads(out.read_text())
    player(tmp_path, argv_script(out), max_concurrent_starts=5).play(request)
    argv = json.loads(out.read_text())
    assert argv[argv.index("--max-concurrent-starts") + 1] == "5"


def test_population_play_passes_it_and_guards_with_the_member_count(tmp_path: Path) -> None:
    out = tmp_path / "argv.json"
    members = tuple(MemberPair(f"m{k}", f"policy:{k}", "p" * 64, "b" * 64) for k in range(4))
    request = PopulationPlayRequest(1, members, tmp_path / "w")
    info = meminfo(tmp_path, 9)
    # default estimate with 4 members, 1 worker: 0.6 + 4 x 0.43 = 2.32 GB; 5 GB / 2.32 = 2 fit
    ok = player(tmp_path, argv_script(out), game_processes=2, max_concurrent_starts=3, meminfo=info)
    ok.play_population(request)
    argv = json.loads(out.read_text())
    assert argv[argv.index("--max-concurrent-starts") + 1] == "3"
    out.unlink()
    with pytest.raises(PlayError, match="largest --game-processes that fits is 2"):
        player(tmp_path, argv_script(out), game_processes=9, meminfo=info).play_population(request)
    assert not out.exists()  # refused before anything started
    player(
        tmp_path, argv_script(out), game_processes=9, meminfo=info, memory_guard=False
    ).play_population(request)
    assert out.exists()


def test_single_lineage_play_is_refused_by_the_guard(tmp_path: Path) -> None:
    out = tmp_path / "argv.json"
    request = PlayRequest(1, "policy:x", "p" * 64, "b" * 64, tmp_path / "w")
    with pytest.raises(PlayError, match="memory guard"):
        player(tmp_path, argv_script(out), game_processes=4, meminfo=meminfo(tmp_path, 3)).play(
            request
        )
    assert not out.exists()


def test_the_smoke_numbers_s6_passes_and_s9_is_refused_at_idle(tmp_path: Path) -> None:
    """A 4-member population at idle, 19 GB available and 6 GB swap (S=9 was OOM-killed)."""
    info = meminfo(tmp_path, 19, 6)

    def check(processes: int) -> None:
        guard.check(
            game_processes=processes,
            policy_workers=1,
            members=4,
            metrics_dir=tmp_path / "metrics",
            meminfo=info,
        )

    check(6)
    with pytest.raises(guard.MemoryGuardError, match="fits is 6"):
        check(9)


def test_a_single_lineage_run_at_s6_passes_at_idle(tmp_path: Path) -> None:
    info = meminfo(tmp_path, 19, 6)
    for workers in (1, 2):
        guard.check(
            game_processes=6,
            policy_workers=workers,
            members=1,
            metrics_dir=tmp_path / "metrics",
            meminfo=info,
        )


def test_learned_peaks_count_only_the_members_a_process_plays(tmp_path: Path) -> None:
    metrics(tmp_path, "g000001.json", peaks(GIB, GIB))
    wide = guard.estimate(tmp_path / "metrics", 1, 4, 1)  # one process: all 4 members
    split = guard.estimate(tmp_path / "metrics", 1, 4, 9)  # min(4, 1 + ceil(4 / 9)) = 2
    assert wide.per_process_bytes == 5 * GIB
    assert split.per_process_bytes == 3 * GIB
    # without a measurement every member counts whatever S is
    assert guard.estimate(tmp_path / "none", 1, 4, 9) == guard.estimate(tmp_path / "none", 1, 4, 1)


# --- #1502: a CUDA policy worker holds a CUDA context in host RAM too --------------------------

#: Peak resident set (VmHWM) of one CUDA policy worker at the real network size (the model of
#: ``config/training/public-gpu16.json``: d_model 256, 6 layers, 8 heads, d_ff 1024; two seeded
#: checkpoints of 30 and 32 MB), through the worker CLI with ``env -i`` and the ``ml/gpu-env``
#: Python, on the RTX 5070 Ti with torch 2.14.1+cu130 (#1502): 1,452 to 1,474 MiB over seven runs
#: of 15 to 132 queries (batches of 1 to 8), against 449 MiB for the CPU worker on the same
#: checkpoints. The reviewer of #418 measured 1.52 GB (tiny network) against 0.31 GB.
MEASURED_CUDA_WORKER_BYTES = 1474 * (1 << 20)


def counts(**changes: object) -> dict[str, object]:
    return {
        "device": "cuda",
        "workers": 2,
        "device_batches": 40,
        "cpu_batches": 0,
        "allocation_fallbacks": 0,
        "forced": False,
        **changes,
    }


def test_the_cuda_default_is_a_reviewed_constant_above_the_measured_peak() -> None:
    assert guard.DEFAULT_GPU_POLICY_WORKER_BYTES >= MEASURED_CUDA_WORKER_BYTES
    # 12 percent of headroom at most: the constant is a measurement, not a guess
    assert guard.DEFAULT_GPU_POLICY_WORKER_BYTES <= MEASURED_CUDA_WORKER_BYTES * 112 // 100
    assert guard.DEFAULT_GPU_POLICY_WORKER_BYTES > 3 * guard.DEFAULT_POLICY_WORKER_BYTES


def test_the_default_estimate_of_a_run_with_cuda_workers(tmp_path: Path) -> None:
    found = guard.estimate(tmp_path / "metrics", 2, 1, gpu_workers=True)
    assert not found.learned
    assert found.per_process_bytes == (
        guard.DEFAULT_GAME_PROCESS_BYTES + 2 * guard.DEFAULT_GPU_POLICY_WORKER_BYTES
    )
    cpu = guard.estimate(tmp_path / "metrics", 2, 1)
    assert cpu.per_process_bytes == (
        guard.DEFAULT_GAME_PROCESS_BYTES + 2 * guard.DEFAULT_POLICY_WORKER_BYTES
    )


def test_twelve_cuda_workers_are_refused_where_twelve_cpu_workers_pass(tmp_path: Path) -> None:
    """The review's example: ``--game-processes 6 --policy-workers 2`` is twelve workers."""
    info = meminfo(tmp_path, 19, 6)

    def check(gpu_workers: bool) -> None:
        guard.check(
            game_processes=6,
            policy_workers=2,
            members=1,
            metrics_dir=tmp_path / "metrics",
            meminfo=info,
            gpu_workers=gpu_workers,
        )

    check(False)
    with pytest.raises(guard.MemoryGuardError) as err:
        check(True)
    text = str(err.value)
    assert "2 CUDA policy workers" in text
    assert "default" in text
    assert "fits is 3" in text  # (19 - 4) GiB / (0.6 + 2 x 1.6) GiB


def test_a_few_cuda_workers_fit(tmp_path: Path) -> None:
    guard.check(
        game_processes=2,
        policy_workers=1,
        members=1,
        metrics_dir=tmp_path / "metrics",
        meminfo=meminfo(tmp_path, 19, 6),
        gpu_workers=True,
    )


def test_cuda_workers_learn_only_from_generations_that_ran_on_the_device(tmp_path: Path) -> None:
    run = tmp_path / "run"
    metrics(run, "g000001.json", peaks(GIB, GIB // 2))  # a CPU run's generation: no device counts
    cpu_path = {**peaks(GIB, GIB // 2), "inference_device": counts(device_batches=0, forced=True)}
    metrics(run, "g000002.json", cpu_path)  # rolled back: the peak is a CPU worker's
    every_fell_back = {**peaks(GIB, GIB // 2), "inference_device": counts(device_batches=0)}
    metrics(run, "g000003.json", every_fell_back)  # every worker fell back before a pass
    unreported = {**peaks(GIB, GIB // 2), "inference_device": counts(workers=0, device_batches=0)}
    metrics(run, "g000004.json", unreported)
    unseen = guard.estimate(run / "metrics", 1, 1, gpu_workers=True)
    assert not unseen.learned
    assert unseen.per_process_bytes == (
        guard.DEFAULT_GAME_PROCESS_BYTES + guard.DEFAULT_GPU_POLICY_WORKER_BYTES
    )
    # a CPU estimate still reads the newest file that has both peaks, whatever ran
    assert guard.estimate(run / "metrics", 1, 1).per_process_bytes == GIB + GIB // 2
    on_device = {**peaks(GIB, 3 * GIB // 2), "inference_device": counts(device_batches=40)}
    metrics(run, "g000005.json", on_device)
    learned = guard.estimate(run / "metrics", 1, 1, gpu_workers=True)
    assert learned.learned
    assert learned.per_process_bytes == GIB + 3 * GIB // 2


def test_a_cuda_run_is_guarded_with_the_cuda_estimate_and_its_rollback_with_the_cpu_one(
    tmp_path: Path,
) -> None:
    out = tmp_path / "argv.json"
    request = PlayRequest(1, "policy:x", "p" * 64, "b" * 64, tmp_path / "w")
    info = meminfo(tmp_path, 19, 6)
    with pytest.raises(PlayError, match=r"2 CUDA policy workers.*fits is 3"):
        player(
            tmp_path,
            argv_script(out),
            gpu_inference=True,
            inference_worker_python="/gpu/python",
            game_processes=6,
            policy_workers=2,
            meminfo=info,
        ).play(request)
    assert not out.exists()  # refused before anything started
    # rolled back to the CPU path (``--inference-cpu``): no CUDA worker starts, so the CPU estimate
    player(
        tmp_path,
        argv_script(out),
        gpu_inference=True,
        inference_cpu=True,
        game_processes=6,
        policy_workers=2,
        meminfo=info,
    ).play(request)
    assert out.exists()
    out.unlink()
    # rolled back but still started from the CUDA Python: the workers import CUDA torch (0.79 GiB
    # measured), so the guard keeps the CUDA estimate, which is above that
    with pytest.raises(PlayError, match="CUDA policy workers"):
        player(
            tmp_path,
            argv_script(out),
            gpu_inference=True,
            inference_cpu=True,
            inference_worker_python="/gpu/python",
            game_processes=6,
            policy_workers=2,
            meminfo=info,
        ).play(request)
    assert not out.exists()
    # and a run without the GPU is guarded exactly as before
    player(tmp_path, argv_script(out), game_processes=6, policy_workers=2, meminfo=info).play(
        request
    )
    assert out.exists()


def test_what_a_native_play_starts_is_counted_as_an_estimate(tmp_path: Path) -> None:
    per_process = guard.estimate(tmp_path, 1, 1).per_process_bytes
    native = guard.NativePlay(3, 2, 2)
    beside = sum(native.parts.values())
    assert beside == 7 * guard.GIB + guard.GIB + guard.GIB // 2
    room = guard.DRIVER_RESERVE_BYTES + beside + 2 * per_process
    meminfo = tmp_path / "meminfo"

    def guarded(available: int, native: guard.NativePlay | None) -> None:
        meminfo.write_text(f"MemAvailable: {available >> 10} kB\n")
        guard.check(
            game_processes=2,
            policy_workers=1,
            members=1,
            metrics_dir=tmp_path,
            meminfo=meminfo,
            native=native,
        )

    guarded(room + 1024, native)
    for nothing in (None, guard.NativePlay()):
        guarded(room - beside + 1024, nothing)
    with pytest.raises(guard.MemoryGuardError) as refused:
        guarded(room - (1 << 20), native)
    said = str(refused.value)
    assert "an estimated 7168 MB for the inference service and its 3 game workers" in said
    assert "1024 MB for 2 opponent sheet threads" in said
    assert "512 MB for 2 audit processes" in said
    assert "largest --game-processes that fits is 1" in said


def test_a_second_round_at_once_counts_what_is_not_the_runs() -> None:
    one = guard.NativePlay(
        3, 4, 4, 2, 64, check_processes=3, rows_threads=3, writer_threads=4, unit_policy_workers=2
    )
    two = replace(one, rounds=2)
    more = {name: size for name, size in two.parts.items() if name not in one.parts}
    assert list(more) == ["the round that is played at the same time"]
    # The service, its game workers, the sheet threads and the early load workers are the run's:
    # they count once.
    once = ("service", "sheet", "early")
    shared = [size for name, size in one.parts.items() if any(word in name for word in once)]
    assert len(shared) == 3
    own = sum(one.parts.values()) - sum(shared)
    assert sum(more.values()) == own + 2 * guard.DEFAULT_POLICY_WORKER_BYTES
    assert {name: size for name, size in two.parts.items() if name not in more} == one.parts


def test_the_play_counts_what_its_session_does_not_hold_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[guard.NativePlay | None] = []
    monkeypatch.setattr(guard, "check", lambda **given: seen.append(given["native"]))
    player = NodePlayer(
        repo=tmp_path,
        node="node",
        worker_python="",
        run_dir=tmp_path,
        config_path=tmp_path,
        engine_data=tmp_path,
        encoder_version="",
    )
    native = NativeRequest(
        tmp_path, tmp_path, "policy:x", wave=True, workers=3, writers=4, sheet=True
    )
    player._guard(1, native)
    player._guard(1, replace(native, sheet=False))
    player._guard(1, replace(native, check_processes=3))
    player._guard(1, replace(native, check_processes=3, rows_threads=3))
    player._guard(1, replace(native, sheet=False, writer_threads=True))
    player._guard(1, replace(native, overlap=GamesOverlap(all_games=True, calls_ahead=2)))
    player._guard(1, replace(native, overlap=GamesOverlap(halves_go_on=True)))  # takes nothing
    player._guard(1, NativeRequest(tmp_path, tmp_path, "policy:x"))
    player._guard(1, replace(native, units=2))
    player._guard(1)
    early = replace(player, next_round_early=True, policy_workers=3)
    early._guard(1, native)
    player.slot.session = cast("Any", object())
    player._guard(1, native)  # the audit's processes start anew in every generation
    player._guard(1, replace(native, units=2))  # and so do the units' policy workers
    # Rounds that overlap are looked at before the first one only.
    early._guard(1, native)
    # Writer threads are new ones in every generation unless the session keeps them.
    written = replace(native, sheet=False, writer_threads=True)
    player._guard(1, written)
    player._guard(1, replace(written, keep_writer_threads=True))
    player.slot.session = None
    player._guard(1, replace(written, keep_writer_threads=True))
    assert seen == [
        guard.NativePlay(3, 4, 4),
        guard.NativePlay(3, 0, 4),
        guard.NativePlay(3, 4, 4, check_processes=3),
        guard.NativePlay(3, 4, 4, check_processes=3, rows_threads=3),
        guard.NativePlay(3, 0, 4, writer_threads=4),
        guard.NativePlay(3, 4, 4, all_games=True, calls_ahead=True),
        guard.NativePlay(3, 4, 4),
        guard.NativePlay(),
        guard.NativePlay(3, 4, 4, units=2, unit_policy_workers=1),
        None,
        guard.NativePlay(3, 4, 4, unit_policy_workers=3, rounds=2),
        guard.NativePlay(None, 0, 4, units_up=True),
        guard.NativePlay(None, 0, 4, units=2, unit_policy_workers=1, units_up=True),
        guard.NativePlay(None, 0, 4, writer_threads=4, units_up=True),
        guard.NativePlay(None, 0, 4, units_up=True),
        guard.NativePlay(3, 0, 4, writer_threads=4),
    ]


def test_more_games_and_calls_at_once_take_memory_of_the_service() -> None:
    def size(**more: bool) -> int:
        (found,) = guard.NativePlay(6, **more).parts.values()
        return found

    assert size(all_games=True) - size() == 6 * guard.ALL_GAMES_BYTES
    assert size(calls_ahead=True) - size() == guard.CALLS_AHEAD_BYTES
    assert guard.NativePlay(all_games=True, calls_ahead=True).parts == {}  # the service is up


def test_every_play_unit_is_counted_with_its_own_process() -> None:
    one = guard.NativePlay(3, 2, 2, 4, 4096).parts
    two = guard.NativePlay(3, 2, 2, 4, 4096, units=2, unit_policy_workers=4).parts
    early = "4 early load workers and what they hold"
    assert two[early] == one[early]
    unit = guard.DEFAULT_GAME_PROCESS_BYTES + 4 * guard.DEFAULT_POLICY_WORKER_BYTES
    assert sum(two.values()) - two[early] == 2 * (sum(one.values()) - one[early] + unit)
    assert "2 times the inference service and its 3 game workers" in two
    # Later in the session: the units' processes are there, their policy workers start again.
    up = guard.NativePlay(None, 0, 2, units=2, unit_policy_workers=4, units_up=True)
    assert list(up.parts) == ["2 times 2 audit processes", "2 times 4 policy workers"]
    assert up.parts["2 times 4 policy workers"] == 8 * guard.DEFAULT_POLICY_WORKER_BYTES


def test_the_parts_of_the_checks_are_counted_beside_the_one_worker_of_any_run() -> None:
    assert guard.NativePlay(check_processes=1).parts == {}
    three = guard.NativePlay(check_processes=3).parts
    assert three == {
        "the 3 parts of the checks after the games": 3 * guard.REPLAY_THREAD_BYTES
        + 2 * guard.DEFAULT_POLICY_WORKER_BYTES
    }


def test_the_threads_of_the_damage_row_check_are_counted_when_there_are_any() -> None:
    one = guard.NativePlay(rows_threads=1).parts
    assert one == {"1 threads that check the damage rows": guard.ROWS_THREAD_BYTES}
    rows = guard.NativePlay(check_processes=3, rows_threads=3).parts
    assert rows == {
        **guard.NativePlay(check_processes=3).parts,
        "3 threads that check the damage rows": 3 * guard.ROWS_THREAD_BYTES,
    }


def test_the_threads_that_write_the_games_are_counted_when_there_are_any() -> None:
    six = guard.NativePlay(writer_threads=6).parts
    assert six == {"6 threads that write native games": 6 * guard.WRITER_THREAD_BYTES}


def test_the_early_load_and_the_parts_of_the_checks_are_counted_at_once() -> None:
    """With ``--load-beside-checks`` both run after the games: the sum holds the two together."""
    early = guard.NativePlay(early_load_workers=4, early_load_mb=4096).parts
    checks = guard.NativePlay(check_processes=3).parts
    both = guard.NativePlay(early_load_workers=4, early_load_mb=4096, check_processes=3).parts
    assert both == {**early, **checks}
    assert len(both) == 2


def test_the_early_load_workers_and_their_limit_are_counted(tmp_path: Path) -> None:
    native = guard.NativePlay(early_load_workers=4, early_load_mb=4096)
    assert native.parts == {"4 early load workers and what they hold": (4 * 768 + 4096) << 20}
    request = NativeRequest(tmp_path, tmp_path, "policy:x")
    runner = player(tmp_path, "", early_load_workers=4, early_load_mb=4096)
    assert runner._native_starts(request) == native


def test_the_default_number_of_writers_is_the_play_scripts() -> None:
    script = Path(__file__).parents[3] / "packages/team-dataset/src/native-run.ts"
    assert f"state.writers ?? {DEFAULT_WRITERS};" in script.read_text(encoding="utf-8")


def gib(*values: float) -> list[int]:
    return [int(value * GIB) for value in values]


def test_a_round_takes_the_deepest_fall_from_any_earlier_high() -> None:
    """Memory that another program gives back in the middle does not hide what the round took."""
    readings = iter(gib(40, 38, 50, 20, 30, 45, 44))
    used = guard.RoundMemory(lambda: next(readings))
    used.begins("a", gib(40)[0])
    for _ in range(7):
        used.look()
    used.begins("a", gib(44)[0])
    assert used.measured("a", 44 * GIB) == 30 * GIB  # from 50 to 20, not from 40 to 20


def test_the_first_round_counts_only_until_a_later_one_is_measured() -> None:
    lows = iter(gib(26, 36, 30, 34))
    used = guard.RoundMemory(lambda: next(lows))
    assert used.measured("a", 44 * GIB) is None
    taken = []
    for _ in range(4):
        used.begins("a", 44 * GIB)
        taken.append(used.measured("a", 44 * GIB))
        used.look()
    used.begins("a", 44 * GIB)
    taken.append(used.measured("a", 44 * GIB))
    # 18 (it started the session too), then the largest of the later ones: 8, 14, 14
    assert taken == [None, *gib(18, 8, 14, 14)]


def test_a_round_of_another_shape_starts_to_measure_again() -> None:
    used = guard.RoundMemory(lambda: 20 * GIB)
    used.begins("a", 40 * GIB)
    used.look()
    used.begins("b", 40 * GIB)
    assert used.measured("b", 40 * GIB) is None
    used.look()
    used.begins("b", 40 * GIB)
    assert used.measured("b", 40 * GIB) == 20 * GIB
    assert used.measured("a", 44 * GIB) is None


def test_a_round_nobody_looked_at_measures_nothing() -> None:
    used = guard.RoundMemory(lambda: None)
    used.begins("a", 40 * GIB)
    used.look()
    used.begins("a", 40 * GIB)
    assert used.measured("a", 44 * GIB) is None


def test_the_look_out_runs_beside_the_rounds_and_ends() -> None:
    looked = threading.Event()

    def free() -> int:
        looked.set()
        return GIB

    used = guard.RoundMemory(free, every_s=0.001)
    used.watch()
    used.watch()  # one is enough
    assert looked.wait(10)
    used.end()
    used.end()
    assert not [t for t in threading.enumerate() if t.name == guard.RoundMemory.NAME]


#: Free main memory in MB on a machine with 48 processors and 64 GB when a round began, its lowest
#: point, for three rounds one after the other: 24 load workers, 12 writer threads.
G4_ROUNDS = ((56289, 21979), (41269, 14191), (37695, 12828))


def test_rounds_that_fitted_are_not_refused_once_they_are_measured(tmp_path: Path) -> None:
    """The estimates count again what the session and the learner hold already in a later round."""
    native = guard.NativePlay(None, 0, 12, 24, 4096, check_processes=6, rows_threads=8)
    native = replace(native, writer_threads=12)
    readings = iter([*(low << 20 for _, low in G4_ROUNDS), 34564 << 20])
    used = guard.RoundMemory(lambda: next(readings))

    def begins(free_mb: int) -> None:
        info = tmp_path / "meminfo"
        info.write_text(f"MemAvailable: {free_mb << 10} kB\n")
        guard.check(
            game_processes=1,
            policy_workers=1,
            members=1,
            metrics_dir=tmp_path,
            meminfo=info,
            native=native,
            measured=used.measured("a", free_mb << 20),
        )
        used.begins("a", free_mb << 20)
        used.look()

    for free_mb, _ in G4_ROUNDS:
        begins(free_mb)
    begins(34564)  # was refused: the estimates came to 37,431 MB
    with pytest.raises(guard.MemoryGuardError) as refused:
        begins(27078 + 4096 - 1)
    said = str(refused.value)
    assert "the rounds before took up to 27078 MB" in said
    assert "31173 MB available" in said
    assert "--no-memory-guard" in said


def test_a_session_is_guarded_with_what_its_rounds_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int | None] = []
    real = guard.check

    def check(**given: Any) -> None:
        seen.append(given["measured"])
        real(**given)

    monkeypatch.setattr(guard, "check", check)
    info = meminfo(tmp_path, 60)
    player = NodePlayer(
        repo=tmp_path,
        node="node",
        worker_python="",
        run_dir=tmp_path,
        config_path=tmp_path,
        engine_data=tmp_path,
        encoder_version="",
        meminfo=info,
        session=True,
    )
    native = NativeRequest(tmp_path, tmp_path, "policy:x", wave=True, workers=3, writers=4)
    replace(player, session=False)._guard(1, native)  # each round starts everything anew
    assert player.slot.memory is None
    try:
        player._guard(1, native)
        assert player.slot.memory is not None
        player.slot.session = cast("Any", SimpleNamespace(close=lambda: None))
        meminfo(tmp_path, 40)
        player.slot.memory.look()
        meminfo(tmp_path, 55)
        player._guard(1, replace(native, state_path=tmp_path / "next"))
        player._guard(1, replace(native, writers=5))  # starts other things: estimates again
        assert seen == [None, None, 20 * GIB, None]
    finally:
        player.close()
    assert player.slot.memory is None


def test_an_early_load_worker_is_counted_with_what_it_was_seen_to_take() -> None:
    """24 of them with their results were seen to hold up to 22 GB."""
    (held,) = guard.NativePlay(early_load_workers=24, early_load_mb=4096).parts.values()
    assert held >= 22 * GIB


def test_the_first_round_of_a_large_machine_fits_and_what_it_took_is_covered(
    tmp_path: Path,
) -> None:
    """48 processors, 6 game workers, 12 writers, 24 load workers: the round took 33,480 MB."""
    native = guard.NativePlay(6, 0, 12, 24, 4096, check_processes=6, rows_threads=8)
    native = replace(native, writer_threads=12)
    counted = sum(native.parts.values()) + guard.estimate(tmp_path, 1, 1).per_process_bytes
    assert 33480 << 20 <= counted <= (56020 << 20) - guard.DRIVER_RESERVE_BYTES


#: Free main memory in MB when the first round began, its deepest fall, free when the second began
#: and the second's fall, in eight runs on a machine with 48 processors. The first round started
#: the play session.
FIRST_ROUNDS = (
    (58176, 22456, 44147, 13132),
    (56289, 34310, 41269, 27078),
    (56020, 33481, 38446, 25783),
    (58240, 22344, 44022, 14208),
    (58145, 23940, 44117, 15155),
    (58033, 21311, 44748, 13436),
    (58190, 21213, 44300, 13641),
    (58152, 23297, 44774, 14722),
)


@pytest.mark.parametrize(("begin", "fall", "then", "second"), FIRST_ROUNDS)
def test_what_the_first_round_left_in_memory_is_not_counted_again(
    begin: int, fall: int, then: int, second: int
) -> None:
    used = guard.RoundMemory(lambda: (begin - fall) << 20)
    used.begins("a", begin << 20)
    used.look()
    needed = used.measured("a", then << 20)
    assert needed is not None
    needed += guard.DRIVER_RESERVE_BYTES
    assert second << 20 <= needed <= (then - 8000) << 20  # enough for it, and with room to spare


def test_a_first_round_that_came_lower_than_the_second_may_go_still_starts_it() -> None:
    """60 GiB free, down to 12, then 37: 23 stay held, so 25 and the margin are needed, not 48."""
    used = guard.RoundMemory(lambda: 12 * GIB)
    used.begins("a", 60 * GIB)
    used.look()
    assert used.measured("a", 37 * GIB) == 25 * GIB + guard.LATER_ROUNDS_BYTES
    assert used.measured("a", 60 * GIB) == 48 * GIB  # never more than the round took
    # Another program took the rest: what it holds is not the session's, so half the fall stays.
    assert used.measured("a", 12 * GIB) == 24 * GIB
