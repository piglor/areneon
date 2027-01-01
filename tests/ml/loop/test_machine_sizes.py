"""Sizes worked out from the machine (``loop.machine_sizes``): the rule, what the machine may really
use, and a run that keeps what was worked out when it started."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.machine_sizes import (
    NAMES,
    RECORD,
    Found,
    Needs,
    Settled,
    SizesError,
    _memory_mb,
    allowed_memory_mb,
    allowed_processors,
    bind_sizes,
    settle,
    work_out,
)
from areneon_ml.loop.memory_guard import DRIVER_RESERVE_BYTES, NativePlay

PLENTY = 1_000_000
L4 = Found(12, PLENTY, "NVIDIA L4")
G4 = Found(48, PLENTY, "NVIDIA RTX PRO 6000")
NEEDS = Needs(writer_threads=True, damage_rows=True)


def sizes(processors: int, memory_mb: int | None = PLENTY, needs: Needs = NEEDS) -> dict[str, int]:
    return work_out(Found(processors, memory_mb, None), NAMES, needs)


@pytest.mark.parametrize(
    ("processors", "expected"),
    [
        (1, (1, 1, 1, 1, 1, 1)),
        (4, (1, 2, 2, 2, 1, 1)),
        (8, (2, 4, 4, 4, 2, 2)),
        (12, (3, 6, 6, 6, 3, 4)),
        (24, (6, 12, 12, 12, 6, 4)),
        (48, (6, 24, 12, 24, 6, 4)),
        (128, (6, 24, 12, 24, 6, 4)),
    ],
)
def test_the_rule_for_some_machines(processors: int, expected: tuple[int, ...]) -> None:
    assert tuple(sizes(processors)[name] for name in NAMES) == expected


def test_more_processors_never_mean_a_smaller_size_and_each_worker_has_a_thread() -> None:
    before = sizes(1)
    for processors in range(1, 129):
        now = sizes(processors)
        assert all(now[name] >= before[name] >= 1 for name in NAMES)
        assert now["native_threads"] >= now["native_workers"]
        before = now


def test_little_memory_takes_the_loaders_first_and_leaves_one_of_each() -> None:
    full = sizes(48)
    shrunk = [sizes(48, mb) for mb in range(64_000, 1_000, -500)]
    first = next(found for found in shrunk if found != full)
    assert {name for name in NAMES if first[name] != full[name]} == {"early_load_workers"}
    # The engine's threads take no memory of their own.
    assert shrunk[-1] == {**dict.fromkeys(NAMES, 1), "native_threads": 24}
    assert sizes(48, None) == full  # unknown memory limits nothing


@pytest.mark.parametrize("memory_mb", [24_000, 32_000, 40_000])
def test_what_is_worked_out_fits_the_memory(memory_mb: int) -> None:
    found = sizes(48, memory_mb)
    play = NativePlay(
        service_workers=found["native_workers"],
        audit_processes=found["writers"],
        early_load_workers=found["early_load_workers"],
        early_load_mb=NEEDS.early_load_mb,
        check_processes=found["check_processes"],
        rows_threads=found["rows_check_threads"],
        writer_threads=found["writers"],
    )
    assert sum(play.parts.values()) >> 20 < memory_mb


def test_more_games_and_calls_at_once_count_when_the_memory_is_short() -> None:
    def loaders(needs: Needs) -> int:
        return work_out(Found(48, 48_000, None), NAMES, needs)["early_load_workers"]

    more = replace(NEEDS, all_games=True, calls_ahead=True)
    assert loaders(more) < loaders(NEEDS)
    assert work_out(Found(48, None, None), NAMES, more) == sizes(48)


def test_two_rounds_at_once_share_the_processors_and_both_take_memory() -> None:
    both = replace(NEEDS, rounds=2)
    found = work_out(Found(48, None, None), NAMES, both)
    assert found == {
        "native_workers": 6,
        "native_threads": 12,
        "writers": 12,
        "early_load_workers": 12,
        "check_processes": 6,
        "rows_check_threads": 4,
    }
    assert work_out(Found(1, None, None), NAMES, both) == dict.fromkeys(NAMES, 1)
    wanted = ("early_load_workers",)
    given = {name: size for name, size in found.items() if name not in wanted}
    one, two = (
        work_out(Found(24, 45_000, None), wanted, replace(NEEDS, rounds=rounds, given=given))
        for rounds in (1, 2)
    )
    assert two["early_load_workers"] < one["early_load_workers"]


def test_a_run_keeps_the_threads_an_older_rule_wrote_down(tmp_path: Path) -> None:
    found = Found(48, PLENTY, None)
    older = Settled({"native_threads": 12}, {"native_threads": 12}, found, None)
    bind_sizes(tmp_path, older, 0)
    on = settle(tmp_path, ("native_threads",), NEEDS, found, again=False)
    assert (on.sizes, on.fresh) == ({"native_threads": 12}, {})
    again = settle(tmp_path, ("native_threads",), NEEDS, found, again=True)
    assert again.sizes == {"native_threads": 24}


def test_a_number_that_was_given_is_kept_and_counted() -> None:
    wanted = ("early_load_workers",)
    free = work_out(Found(48, 40_000, None), wanted, replace(NEEDS, given={"writers": 1}))
    less = work_out(Found(48, 40_000, None), wanted, replace(NEEDS, given={"writers": 12}))
    assert set(free) == set(less) == set(wanted)
    assert less["early_load_workers"] < free["early_load_workers"]


def group(root: Path, name: str, **files: str) -> None:
    place = root / name
    place.mkdir(parents=True, exist_ok=True)
    for file, text in files.items():
        (place / file.replace("_", ".", 1)).write_text(text)


def test_a_container_may_use_fewer_processors_than_the_machine_has(tmp_path: Path) -> None:
    own = tmp_path / "self"
    own.write_text("0::/outer/inner\n")
    groups = tmp_path / "groups"
    assert allowed_processors(own, groups, affinity=16) == 16
    group(groups, "outer/inner", cpu_max="max 100000\n")
    assert allowed_processors(own, groups, affinity=16) == 16
    group(groups, "outer", cpu_max="650000 100000\n")  # a limit above it holds as well
    assert allowed_processors(own, groups, affinity=16) == 6
    assert allowed_processors(own, groups, affinity=4) == 4
    group(groups, "outer/inner", cpu_max="50000 100000\n")
    assert allowed_processors(own, groups, affinity=16) == 1


def test_the_older_kind_of_limit_is_read_too(tmp_path: Path) -> None:
    own = tmp_path / "self"
    own.write_text("4:cpu,cpuacct:/box\n")
    place = tmp_path / "groups" / "cpu" / "box"
    place.mkdir(parents=True)
    (place / "cpu.cfs_quota_us").write_text("-1\n")
    (place / "cpu.cfs_period_us").write_text("100000\n")
    assert allowed_processors(own, tmp_path / "groups", affinity=16) == 16
    (place / "cpu.cfs_quota_us").write_text("800000\n")
    assert allowed_processors(own, tmp_path / "groups", affinity=16) == 8


def test_a_container_may_use_less_memory_than_the_machine_has_free(tmp_path: Path) -> None:
    own, meminfo, groups = tmp_path / "self", tmp_path / "meminfo", tmp_path / "groups"
    own.write_text("0::/box\n")
    assert allowed_memory_mb(own, groups, meminfo) is None
    meminfo.write_text("MemTotal: 1 kB\nMemAvailable: 8388608 kB\n")
    assert allowed_memory_mb(own, groups, meminfo) == 8192
    mib = 1 << 20
    stat = f"anon 1\ninactive_file {1024 * mib}\n"
    group(groups, "box", memory_max=f"{6144 * mib}\n", memory_current=f"{3072 * mib}\n")
    (groups / "box" / "memory.stat").write_text(stat)
    assert allowed_memory_mb(own, groups, meminfo) == 6144 - 3072 + 1024
    (groups / "box" / "memory.max").write_text("max\n")
    assert allowed_memory_mb(own, groups, meminfo) == 8192


def test_the_older_kind_of_container_limit_counts_as_well(tmp_path: Path) -> None:
    own, meminfo, groups = tmp_path / "self", tmp_path / "meminfo", tmp_path / "groups"
    own.write_text("5:memory:/box\n0::/\n")
    meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {180 << 20} kB\n")
    gib = 1 << 30
    place = groups / "memory" / "box"
    place.mkdir(parents=True)
    (place / "memory.limit_in_bytes").write_text(f"{16 * gib}\n")
    (place / "memory.usage_in_bytes").write_text(f"{2 * gib}\n")
    (place / "memory.stat").write_text(f"inactive_file 5\ntotal_inactive_file {gib}\n")
    assert allowed_memory_mb(own, groups, meminfo) == 15 * 1024
    (place / "memory.limit_in_bytes").write_text("9223372036854771712\n")  # no limit
    assert allowed_memory_mb(own, groups, meminfo) == 180 * 1024


def test_play_workers_on_a_gpu_and_unnamed_row_threads_take_their_memory() -> None:
    wanted = ("early_load_workers",)
    given = {"check_processes": 6, "rows_check_threads": 6}

    def loaders(needs: Needs) -> int:
        return work_out(Found(48, 44_000, None), wanted, needs)["early_load_workers"]

    named = replace(NEEDS, damage_rows=True, policy_workers=4, given=given)
    unnamed = replace(named, given={**given, "rows_check_threads": 0})
    assert loaders(unnamed) == loaders(named)
    assert loaders(replace(named, gpu_policy_workers=True)) < loaders(named)


def record(directory: Path) -> list[dict[str, Any]]:
    entries = json.loads((directory / RECORD).read_text())["worked_out"]
    assert isinstance(entries, list)
    return entries


def test_a_run_keeps_its_sizes_on_another_machine_unless_told_otherwise(tmp_path: Path) -> None:
    names = ("writers", "early_load_workers")
    first = settle(tmp_path, names, NEEDS, L4, again=False)
    assert first.sizes == {"writers": 6, "early_load_workers": 6}
    assert first.said is not None
    assert "12 processors" in first.said
    assert not (tmp_path / RECORD).exists()  # only a run that starts writes it
    bind_sizes(tmp_path, first, 0)
    one = record(tmp_path)
    assert [entry["from_generation"] for entry in one] == [1]
    assert one[0]["machine"] == {
        "processors": 12,
        "available_memory_mb": PLENTY,
        "gpu_name": "NVIDIA L4",
    }

    same = settle(tmp_path, names, NEEDS, L4, again=False)
    assert (same.sizes, same.said) == (first.sizes, None)
    moved = settle(tmp_path, names, NEEDS, G4, again=False)
    assert moved.sizes == first.sizes
    assert moved.said is not None
    assert "12 processors" in moved.said
    assert "48 processors" in moved.said
    assert "--work-out-sizes-again" in moved.said
    bind_sizes(tmp_path, moved, 7)
    assert record(tmp_path) == one

    again = settle(tmp_path, names, NEEDS, G4, again=True)
    assert again.sizes == {"writers": 12, "early_load_workers": 24}
    bind_sizes(tmp_path, again, 7)
    assert record(tmp_path)[:1] == one
    assert record(tmp_path)[1]["from_generation"] == 8
    assert settle(tmp_path, names, NEEDS, L4, again=False).sizes == again.sizes


def test_a_size_asked_for_later_is_worked_out_where_it_is_asked(tmp_path: Path) -> None:
    bind_sizes(tmp_path, settle(tmp_path, ("writers",), NEEDS, L4, again=False), 0)
    both = settle(tmp_path, ("writers", "check_processes"), NEEDS, G4, again=False)
    assert both.sizes == {"writers": 6, "check_processes": 6}
    bind_sizes(tmp_path, both, 3)
    assert [entry["sizes"] for entry in record(tmp_path)] == [
        {"writers": 6},
        {"check_processes": 6},
    ]


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        '{"format": "machine-sizes/2", "worked_out": []}',
        '{"format": "machine-sizes/1", "worked_out": [{"sizes": {"writers": 1}}]}',
        '{"format": "machine-sizes/1", "worked_out": [{"from_generation": 1, "machine": '
        '{"processors": 1, "available_memory_mb": 1, "gpu_name": null}, '
        '"sizes": {"writers": 0}}]}',
    ],
)
def test_a_record_that_is_not_one_stops_the_start(tmp_path: Path, text: str) -> None:
    (tmp_path / RECORD).write_text(text)
    with pytest.raises(SizesError, match=r"native/sizes\.json"):
        settle(tmp_path, ("writers",), NEEDS, L4, again=False)


def test_the_sizes_leave_room_for_what_later_rounds_keep() -> None:
    """Two runs on a machine with 48 processors and 62,300 MB free at the start. In their third
    round they came down to 12,828 and 26,906 MB free."""
    threads = {**sizes(48), "rows_check_threads": 4}
    processes = {**threads, "early_load_workers": 8}
    writer_threads = Needs(writer_threads=True, damage_rows=True)
    for found, needs, lowest in (
        (threads, writer_threads, 12828),
        (processes, Needs(damage_rows=True), 26906),
    ):
        counted = _memory_mb(found, needs)
        assert counted >= 62300 - lowest + (DRIVER_RESERVE_BYTES >> 20)
    assert _memory_mb(threads, writer_threads) < 62300  # it ran, so it is not refused
