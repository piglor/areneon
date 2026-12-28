"""The run-metrics record (ADR-010 erratum A1, item 3): outside every hash, after the commit."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import ContractError
from areneon_ml.learner.early import REASONS, EarlyReport
from areneon_ml.loop import driver, layout
from areneon_ml.loop.driver import Loop
from areneon_ml.loop.metrics import (
    Counts,
    MetricsError,
    Peaks,
    build_metrics,
    driver_peak_rss_bytes,
    metrics_path,
    per_hour,
    read_run_metrics,
    write_metrics,
)

from tests.ml.learner.support import edited_config, tiny_config
from tests.ml.loop.support import Killed, killer, make_loop, manifests


def ticking(step: float = 1.5) -> Any:
    counter = itertools.count()
    return lambda: next(counter) * step


def timed_loop(run_dir: Path, on_stage: Any = None) -> Loop:
    loop = make_loop(run_dir, on_stage=on_stage)
    loop.clock = ticking()
    return loop


def test_every_committed_generation_of_a_clean_run_has_a_record(tmp_path: Path) -> None:
    timed_loop(tmp_path).run(2)
    config = tiny_config()
    assert sorted(p.name for p in (tmp_path / "metrics").iterdir()) == [
        "g000000.json",
        "g000001.json",
        "g000002.json",
    ]
    for g in range(3):
        raw = layout.read_json(metrics_path(tmp_path, g))
        record = read_run_metrics(raw, config, g)
        assert record["peak_accelerator_memory_bytes"] is None
        assert (record["device"], record["threads"]) == ("cpu", 1)
    first = layout.read_json(metrics_path(tmp_path, 1))
    report = layout.read_json(layout.generation_dir(tmp_path, 1) / "train-report.json")
    assert first["counts"] == {
        "games": 2,
        "decisions": sum(r["steps"] for r in report.values()),
        "optimiser_steps": sum(r["optimiser_steps"] for r in report.values()),
    }
    # The fake clock advances 1.5 s per reading, so a phase read twice lasts 1500 ms.
    assert first["phase_ms"] == {
        "play": 1500,
        "write": 3000,
        "load": 1500,
        "train": 1500,
        "seal": 1500,
    }
    assert first["per_hour"]["games"] == 2 * 3_600_000 // 1500
    zero = layout.read_json(metrics_path(tmp_path, 0))
    assert zero["phase_ms"]["play"] == zero["phase_ms"]["train"] == 0
    assert zero["counts"] == {"games": 0, "decisions": 0, "optimiser_steps": 0}
    assert zero["per_hour"] == {"games": 0, "decisions": 0, "optimiser_steps": 0}


def test_the_metrics_are_outside_every_hash(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    timed = tmp_path / "timed"
    make_loop(plain).run(2)
    timed_loop(timed).run(2)
    assert manifests(plain) == manifests(timed)
    for g in range(3):
        files = layout.read_json(layout.generation_dir(timed, g) / "manifest.json")["files"]
        assert not any("metrics" in name for name in files)
        assert "metrics" not in {p.name for p in layout.generation_dir(timed, g).iterdir()}
    # Two runs with other clocks differ only in the metrics.
    other = tmp_path / "other"
    loop = make_loop(other)
    loop.clock = ticking(0.25)
    loop.run(2)
    assert manifests(other) == manifests(timed)
    assert metrics_path(other, 1).read_bytes() != metrics_path(timed, 1).read_bytes()


def test_a_run_killed_after_the_commit_reports_the_missing_file(tmp_path: Path) -> None:
    with pytest.raises(Killed):
        timed_loop(tmp_path, killer(1, "committed")).run(2)
    assert metrics_path(tmp_path, 0).is_file()
    assert layout.generation_dir(tmp_path, 1).is_dir()
    assert not metrics_path(tmp_path, 1).exists()
    timed_loop(tmp_path).run(2)
    # The resume does not write the lost generation's timings; later generations have theirs.
    assert not metrics_path(tmp_path, 1).exists()
    assert metrics_path(tmp_path, 2).is_file()


def test_a_run_killed_before_the_commit_writes_no_record_for_it(tmp_path: Path) -> None:
    with pytest.raises(Killed):
        timed_loop(tmp_path, killer(1, "written")).run(2)
    assert not metrics_path(tmp_path, 1).exists()


@pytest.mark.parametrize("answers", [True, False])
def test_the_cuda_peak_is_read_around_the_train_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: bool
) -> None:
    calls: list[str] = []

    def info(device: object) -> tuple[int, int]:
        if not answers:
            raise RuntimeError("the driver does not answer")
        return 40, 100

    def reset(device: object) -> None:
        calls.append("reset")

    def peak(device: object) -> int:
        calls.append("peak")
        return 7

    def reserved(device: object) -> int:
        calls.append("reserved")
        return 9

    def release() -> None:
        calls.append("empty_cache")

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", peak)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", reserved)
    monkeypatch.setattr(torch.cuda, "empty_cache", release)
    monkeypatch.setattr(torch.cuda, "mem_get_info", info)
    seen: list[Peaks] = []
    real = build_metrics

    def keep(*args: Any) -> dict[str, Any]:
        seen.append(args[-1])
        return real(*args)

    monkeypatch.setattr(driver, "build_metrics", keep)
    loops: list[Loop] = []

    def to_cuda(generation: int, stage: str) -> None:
        # After the learner exists and before it trains: only the driver's reads see "cuda".
        if (generation, stage) == (1, "played"):
            loops[0].device = torch.device("cuda")

    loops.append(make_loop(tmp_path, on_stage=to_cuda))
    loops[0].run(1)
    # The cache is given back after the peaks are read, once per trained generation (#1069).
    assert calls == ["reset", "peak", "reserved", "empty_cache"]
    # Everything on the device counts, not the learner's share of it alone. A driver that cannot
    # say leaves the field out: the generation is committed and the cache given back all the same.
    assert seen[-1].device == ({"in_use": 60, "total": 100} if answers else None)
    assert layout.generation_dir(tmp_path, 1).is_dir()


def test_build_metrics_on_a_cuda_config_keeps_the_peak() -> None:
    config = edited_config(lambda raw: raw["learner"].update(device="cuda", threads=2))
    record = build_metrics(config, 3, {"train": 2000}, Counts(0, 10, 4), Peaks(5_000))
    assert record["peak_accelerator_memory_bytes"] == 5_000
    assert (record["device"], record["threads"]) == ("cuda", 2)
    assert record["per_hour"]["decisions"] == 18_000
    assert read_run_metrics(record, config, 3) == record
    untrained = build_metrics(config, 0, {}, Counts(), Peaks())
    assert untrained["peak_accelerator_memory_bytes"] == 0
    assert read_run_metrics(untrained, config, 0) == untrained


def test_per_hour_truncates_and_is_zero_without_time() -> None:
    assert per_hour(1, 3) == 1_200_000
    assert per_hour(7, 41_250) == 610
    assert per_hour(5, 0) == 0


def test_writes_are_atomic_and_leave_no_partial(tmp_path: Path) -> None:
    record = build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
    path = write_metrics(tmp_path, record)
    assert path == metrics_path(tmp_path, 1)
    assert sorted(p.name for p in path.parent.iterdir()) == ["g000001.json"]
    again = write_metrics(tmp_path, record)  # the directory exists now
    assert again.read_bytes() == path.read_bytes()


def _record() -> dict[str, Any]:
    return build_metrics(tiny_config(), 1, {"play": 1000, "train": 500}, Counts(2, 30, 6), Peaks())


def _change(path: tuple[str, ...], value: Any) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(json.dumps(_record()))
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return record


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (_change(("run_config_hash",), "0" * 64), "config's hash"),
        (_change(("generation",), 2), "another generation"),
        (_change(("per_hour", "games"), 1), "per_hour"),
        (_change(("device",), "cuda"), "device and threads"),
        (_change(("threads",), 2), "device and threads"),
        (_change(("peak_accelerator_memory_bytes",), 5), "null exactly on a CPU"),
        (_change(("phase_ms", "play"), 1.5), "run-metrics"),
        ({"schema_version": 1}, "run-metrics"),
    ],
)
def test_the_reader_refuses(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(MetricsError, match=message):
        read_run_metrics(raw, tiny_config(), 1)


def test_the_optional_keys_are_written_only_when_measured() -> None:
    config = edited_config(lambda raw: raw["learner"].update(device="cuda", threads=2))
    plain = build_metrics(config, 3, {"train": 2000}, Counts(0, 10, 4), Peaks(5_000))
    assert "peak_accelerator_reserved_bytes" not in plain
    assert "peak_rss_bytes" not in plain
    full = build_metrics(
        config,
        3,
        {"train": 2000},
        Counts(0, 10, 4),
        Peaks(5_000, 8_000, {"game_process": 3, "driver": 2}),
    )
    assert full["peak_accelerator_reserved_bytes"] == 8_000
    assert list(full["peak_rss_bytes"]) == ["driver", "game_process"]
    assert read_run_metrics(full, config, 3) == full
    # A CPU learner has no accelerator figure, whatever it is given; the resident set stays.
    cpu = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(None, 8_000, {"driver": 1}))
    assert "peak_accelerator_reserved_bytes" not in cpu
    assert cpu["peak_rss_bytes"] == {"driver": 1}
    assert read_run_metrics(cpu, tiny_config(), 1) == cpu


def test_the_reader_refuses_reserved_memory_that_cannot_be() -> None:
    config = edited_config(lambda raw: raw["learner"].update(device="cuda", threads=2))
    record = build_metrics(config, 3, {}, Counts(), Peaks(5_000, 8_000))
    with pytest.raises(MetricsError, match="reserved less"):
        read_run_metrics({**record, "peak_accelerator_reserved_bytes": 4_999}, config, 3)
    cpu = build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
    with pytest.raises(MetricsError, match="CUDA learner only"):
        read_run_metrics({**cpu, "peak_accelerator_reserved_bytes": 1}, tiny_config(), 1)
    with pytest.raises(MetricsError, match="run-metrics"):
        read_run_metrics({**cpu, "peak_rss_bytes": {"driver": -1}}, tiny_config(), 1)
    with pytest.raises(MetricsError, match="run-metrics"):
        read_run_metrics({**cpu, "peak_rss_bytes": {"other": 1}}, tiny_config(), 1)


def test_the_devices_memory_is_recorded_for_a_cuda_learner() -> None:
    config = edited_config(lambda raw: raw["learner"].update(device="cuda", threads=2))
    found = {"in_use": 9_000, "total": 16_000}
    record = build_metrics(config, 3, {}, Counts(), Peaks(5_000, 8_000, device=found))
    assert record["device_memory_at_end"] == found
    assert read_run_metrics(record, config, 3) == record
    lower = {**record, "device_memory_at_end": {"in_use": 4_999, "total": 16_000}}
    assert read_run_metrics(lower, config, 3) == lower  # the allocator gave some back before
    with pytest.raises(MetricsError, match="cannot hold more than it has"):
        read_run_metrics({**record, "device_memory_at_end": {"in_use": 9, "total": 8}}, config, 3)
    cpu = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(device=found))
    assert "device_memory_at_end" not in cpu
    with pytest.raises(MetricsError, match="device memory is recorded for a CUDA learner only"):
        read_run_metrics({**cpu, "device_memory_at_end": found}, tiny_config(), 1)


PASSES = {
    "store": "held",
    "passes": 4,
    "candidates": 40,
    "padded_candidates": 90,
    "width_median": 9,
    "width_max": 20,
    "mean_median": 7,
    "mean_max": 8,
}


def test_what_the_learners_passes_held_is_recorded_when_given() -> None:
    record = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(passes={"battle": PASSES}))
    assert record["learner_passes"] == {"battle": PASSES}
    assert read_run_metrics(record, tiny_config(), 1) == record
    nothing: tuple[dict[str, Any] | None, ...] = (None, {})  # generation 0 trains nothing
    for passes in nothing:
        plain = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(passes=passes))
        assert plain == build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
        assert "learner_passes" not in plain
    smaller = {"battle": {**PASSES, "padded_candidates": 39}}
    with pytest.raises(MetricsError, match="padding cannot"):
        read_run_metrics({**record, "learner_passes": smaller}, tiny_config(), 1)


def test_what_became_of_the_early_results_is_recorded_and_adds_up() -> None:
    report = EarlyReport(9, 6, {"missing": 2, "worker": 1}, {}, 700, 4_000, 4, 80)
    early = report.record()
    assert set(early["loaded"]) == set(REASONS)
    record = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(early_load=early))
    assert record["early_load"] == early
    assert read_run_metrics(record, tiny_config(), 1) == record
    lost = {**record, "early_load": {**early, "used": 5}}
    with pytest.raises(MetricsError, match="used early or loaded"):
        read_run_metrics(lost, tiny_config(), 1)


def test_the_line_of_the_early_results_names_every_reason() -> None:
    assert EarlyReport(9, 9).words() == "early load: 9 of 9 Episodes were ready"
    report = EarlyReport(9, 6, {"missing": 2, "refused": 1}, {"EncodingError": 1})
    assert report.words() == (
        "early load: 6 of 9 Episodes were ready; read as before: 2 missing, 1 refused"
        " (refused by 1 EncodingError)"
    )


def test_the_driver_records_the_learners_passes(tmp_path: Path) -> None:
    timed_loop(tmp_path).run(1)
    metrics = [layout.read_json(p) for p in sorted((tmp_path / "metrics").glob("g*.json"))]
    assert "learner_passes" not in metrics[0]
    assert metrics[1]["learner_passes"]["battle"]["store"] == "off"
    read_run_metrics(metrics[1], tiny_config(), 1)


def test_the_driver_records_the_resident_sets_the_simulator_side_reports(tmp_path: Path) -> None:
    loop = timed_loop(tmp_path)
    loop.rss_source = lambda: 123
    loop.player.resource_usage = {"game_process": 7, "policy_worker": 5}  # type: ignore[attr-defined]
    loop.run(2)
    config = tiny_config()
    # Generation 0 plays nothing; later ones carry what the play phase reported.
    assert layout.read_json(metrics_path(tmp_path, 0))["peak_rss_bytes"] == {"driver": 123}
    second = read_run_metrics(layout.read_json(metrics_path(tmp_path, 2)), config, 2)
    assert second["peak_rss_bytes"] == {"driver": 123, "game_process": 7, "policy_worker": 5}


def test_the_driver_peak_is_this_process_in_bytes() -> None:
    assert driver_peak_rss_bytes() > 10_000_000


def test_the_micro_batch_is_recorded_only_when_set() -> None:
    plain = build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
    assert "learner_micro_batch" not in plain
    chunked = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(learner_micro_batch=64))
    assert chunked["learner_micro_batch"] == 64
    assert read_run_metrics(chunked, tiny_config(), 1) == chunked


AUDIT = {"mode": "full", "checked": 480, "mismatched": 0, "ms": 1_250}


def test_the_tensor_audit_cost_is_recorded_apart_and_absent_keeps_the_bytes() -> None:
    """ADR-032 section 5.4: the audit's cost is an optional key, outside every hash."""
    plain = build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
    assert "tensor_audit" not in plain
    audited = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(tensor_audit=AUDIT))
    assert audited["tensor_audit"] == AUDIT
    assert {k: v for k, v in audited.items() if k != "tensor_audit"} == plain
    assert read_run_metrics(audited, tiny_config(), 1) == audited


BLOCKS = {"decisions": 480, "recomputed": 480, "ms": 6_100}


def test_the_sheet_blocks_are_recorded_apart_and_absent_keeps_the_bytes() -> None:
    plain = build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
    assert "sheet_blocks" not in plain
    found = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(sheet_blocks=BLOCKS))
    assert found["sheet_blocks"] == BLOCKS
    assert {k: v for k, v in found.items() if k != "sheet_blocks"} == plain
    assert read_run_metrics(found, tiny_config(), 1) == found
    left_out = BLOCKS | {"scenarios": {"skipped": 900, "replayed": 20}}
    counted = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(sheet_blocks=left_out))
    assert read_run_metrics(counted, tiny_config(), 1)["sheet_blocks"] == left_out
    more = build_metrics(
        tiny_config(), 1, {}, Counts(), Peaks(sheet_blocks=BLOCKS | {"recomputed": 481})
    )
    with pytest.raises(MetricsError, match="recomputed"):
        read_run_metrics(more, tiny_config(), 1)


COST = {
    "blocks": 960,
    "play_ms": 8_200,
    "writer_ms": 6_100,
    "load_ms": 410,
    "total_ms": 14_710,
    "episodes": 16,
    "rebuilt_episodes": 1,
}


def test_the_sheet_cost_is_recorded_apart_and_absent_keeps_the_bytes() -> None:
    plain = build_metrics(tiny_config(), 1, {}, Counts(), Peaks())
    assert "sheet_cost" not in plain
    found = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(sheet_cost=COST))
    assert found["sheet_cost"] == COST
    assert {k: v for k, v in found.items() if k != "sheet_cost"} == plain
    assert read_run_metrics(found, tiny_config(), 1) == found
    for edit, message in (({"total_ms": 14_711}, "sum"), ({"rebuilt_episodes": 17}, "rebuilt")):
        bad = build_metrics(tiny_config(), 1, {}, Counts(), Peaks(sheet_cost=COST | edit))
        with pytest.raises(MetricsError, match=message):
            read_run_metrics(bad, tiny_config(), 1)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mismatched": 481}, "mismatches"),
        ({"mode": "some"}, "mode"),
        ({"ms": 1.5}, "ms"),
        ({"extra": 1}, "tensor_audit"),
    ],
)
def test_a_tensor_audit_that_breaks_the_contract_is_refused(
    change: dict[str, Any], message: str
) -> None:
    def attempt() -> None:
        peaks = Peaks(tensor_audit=AUDIT | change)
        record = build_metrics(tiny_config(), 1, {}, Counts(), peaks)
        read_run_metrics(record, tiny_config(), 1)

    with pytest.raises((MetricsError, ContractError), match=message):
        attempt()
