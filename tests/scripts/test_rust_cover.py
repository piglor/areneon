"""The sharded Rust coverage gate: the shards partition the test targets, and the merge enforces the
floors."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import rust_cover

TESTS = ["a", "b", "rows_wave", "sheet_rows", "z"]


@pytest.fixture(autouse=True)
def three_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests read a fixed plan, whatever the heavy targets of the day are."""
    monkeypatch.setattr(rust_cover, "HEAVY", ("rows_wave", "sheet_rows"))
    monkeypatch.setattr(rust_cover, "SHARDS", 3)


def test_the_shards_partition_the_test_targets_and_the_last_takes_the_rest() -> None:
    assert rust_cover.selectors(1, TESTS) == ["--test", "rows_wave"]
    assert rust_cover.selectors(2, TESTS) == ["--test", "sheet_rows"]
    assert rust_cover.selectors(3, TESTS) == [
        "--lib",
        "--bins",
        "--test",
        "a",
        "--test",
        "b",
        "--test",
        "z",
    ]
    assert rust_cover.partition_problem(TESTS) is None
    with pytest.raises(ValueError, match="not one of"):
        rust_cover.selectors(4, TESTS)
    assert rust_cover.partition_problem(["a"]) is not None  # the heavy targets are gone


def test_a_target_in_two_shards_or_none_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_cover, "HEAVY", ("rows_wave", "rows_wave"))
    monkeypatch.setattr(rust_cover, "SHARDS", 3)
    assert "shards" in (rust_cover.partition_problem(TESTS) or "")
    monkeypatch.setattr(rust_cover, "selectors", lambda shard, tests: ["--lib"])
    assert "no shard" in (rust_cover.partition_problem(TESTS) or "")


def test_the_targets_are_the_workspace_members_integration_tests() -> None:
    metadata = {
        "workspace_members": ["m"],
        "packages": [
            {
                "id": "m",
                "targets": [{"name": "t1", "kind": ["test"]}, {"name": "l", "kind": ["lib"]}],
            },
            {"id": "other", "targets": [{"name": "t2", "kind": ["test"]}]},
        ],
    }
    assert rust_cover.test_targets(metadata) == ["t1"]


def lcov(*files: tuple[str, dict[int, int]]) -> str:
    out = []
    for name, lines in files:
        out.append(f"SF:{name}")
        out += [f"DA:{line},{hits}" for line, hits in lines.items()]
        out.append("end_of_record")
    return "\n".join(out) + "\n"


def test_a_line_is_covered_when_any_shard_ran_it() -> None:
    one = lcov(("/w/crates/x/src/a.rs", {1: 1, 2: 0, 3: 0}))
    two = lcov(("/w/crates/x/src/a.rs", {1: 0, 2: 4, 3: 0}), ("/w/crates/x/src/b.rs", {1: 2}))
    summary = rust_cover.summary_of(rust_cover.merge([one, two]))
    by_name = {e["filename"]: e["summary"]["lines"] for e in summary["data"][0]["files"]}
    assert by_name["/w/crates/x/src/a.rs"]["covered"] == 2
    assert by_name["/w/crates/x/src/b.rs"]["percent"] == 100.0
    assert rust_cover.total_percent(summary) == pytest.approx(100.0 * 3 / 4)


def test_the_floors_hold_in_total_and_per_file() -> None:
    covered = {i: 1 for i in range(1, 10)}
    good = rust_cover.summary_of(rust_cover.merge([lcov(("/w/crates/x/a.rs", {**covered, 10: 1}))]))
    assert rust_cover.verdict(good, 90.0) == []
    poor = lcov(
        ("/w/crates/x/a.rs", {**covered, 10: 0, 11: 0}),
        ("/w/crates/y/b.rs", {i: 1 for i in range(1, 100)}),
    )
    bad = rust_cover.verdict(rust_cover.summary_of(rust_cover.merge([poor])), 90.0)
    assert len(bad) == 1
    assert "x/a.rs" in bad[0]
    low_total = rust_cover.summary_of(rust_cover.merge([lcov(("/w/other/c.rs", {1: 0, 2: 1}))]))
    assert any(p.startswith("total") for p in rust_cover.verdict(low_total, 90.0))
    assert rust_cover.total_percent({"data": [{"files": []}]}) == 100.0


def test_the_merge_command_reads_the_shards_files_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def shards(*bodies: str) -> list[str]:
        paths = []
        for n, body in enumerate(bodies, 1):
            path = tmp_path / f"lcov-shard-{n}.info"
            path.write_text(body, encoding="utf-8")
            paths.append(str(path))
        return paths

    good = lcov(("/w/crates/x/a.rs", {1: 1, 2: 1}))
    assert rust_cover.main(["merge", *shards(good, "", "")]) == 0
    assert "100.00% of lines" in capsys.readouterr().out
    bad = lcov(("/w/crates/x/b.rs", {1: 0, 2: 1}))
    assert rust_cover.main(["merge", *shards(bad, "", "")]) == 1
    assert "coverage:" in capsys.readouterr().err
    # A shard's file missing, or one too many, fails before any coverage is read.
    assert rust_cover.main(["merge", *shards(good, "")]) == 1
    assert "not exactly" in capsys.readouterr().err
    assert rust_cover.main(["merge", "--shards", "2", *shards(good, "")]) == 0


def test_the_shard_files_are_exactly_one_per_shard() -> None:
    names = ["lcov-shard-1.info", "lcov-shard-2.info"]
    assert rust_cover.shard_files_problem(names, 2) is None
    assert rust_cover.shard_files_problem(names[:1], 2) is not None
    assert rust_cover.shard_files_problem([*names, names[0]], 2) is not None
    assert rust_cover.shard_files_problem(["lcov-shard-1.info", "other.info"], 2) is not None


def test_the_check_command_proves_the_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_cover, "workspace_tests", lambda: TESTS)
    assert rust_cover.main(["check"]) == 0
    monkeypatch.setattr(rust_cover, "workspace_tests", lambda: ["a"])
    assert rust_cover.main(["check"]) == 1
    assert rust_cover.main(["shard", "1"]) == 1


def test_a_shard_starts_from_no_profiles_and_stops_if_any_survive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(rust_cover, "workspace_tests", lambda: TESTS)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: calls.append(cmd))
    target = tmp_path / "target"
    target.mkdir()
    assert rust_cover.run_shard(3, target) == 0
    # The clean comes first, then the run without a report, then the report.
    assert calls[-3][:4] == ["cargo", "llvm-cov", "clean", "--workspace"]
    # A failing test binary must not hide the ones after it.
    assert calls[-2][:6] == [
        "cargo",
        "llvm-cov",
        "--locked",
        "--workspace",
        "--no-report",
        "--no-fail-fast",
    ]
    assert calls[-1][:4] == ["cargo", "llvm-cov", "report", "--lcov"]
    # A profile that survives the clean ends the shard before anything runs.
    (target / "llvm-cov-target").mkdir()
    (target / "llvm-cov-target" / "x-1.profraw").write_text("", encoding="utf-8")
    calls.clear()
    assert rust_cover.run_shard(3, target) == 1
    assert [c[2] for c in calls] == ["clean"]
    assert rust_cover.leftover_profiles(tmp_path / "none") == []
    (target / "merged.profdata").write_text("", encoding="utf-8")
    assert len(rust_cover.leftover_profiles(target)) == 2


def test_the_workspace_targets_come_from_cargo_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class Done:
        stdout = json.dumps(
            {
                "workspace_members": ["m"],
                "packages": [{"id": "m", "targets": [{"name": "t", "kind": ["test"]}]}],
            }
        )

    seen: dict[str, Any] = {}

    def fake(cmd: list[str], **kwargs: Any) -> Done:
        seen["cmd"] = cmd
        return Done()

    monkeypatch.setattr(subprocess, "run", fake)
    assert rust_cover.workspace_tests() == ["t"]
    assert seen["cmd"][:2] == ["cargo", "metadata"]
