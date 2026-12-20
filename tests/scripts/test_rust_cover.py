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


def test_the_merge_command_reads_files_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ok = tmp_path / "a.info"
    ok.write_text(lcov(("/w/crates/x/a.rs", {1: 1, 2: 1})), encoding="utf-8")
    assert rust_cover.main(["merge", str(ok)]) == 0
    assert "100.00% of lines" in capsys.readouterr().out
    no = tmp_path / "b.info"
    no.write_text(lcov(("/w/crates/x/b.rs", {1: 0, 2: 1})), encoding="utf-8")
    assert rust_cover.main(["merge", str(no)]) == 1
    assert "coverage:" in capsys.readouterr().err


def test_the_check_and_shard_commands_use_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_cover, "workspace_tests", lambda: TESTS)
    assert rust_cover.main(["check"]) == 0
    monkeypatch.setattr(rust_cover, "workspace_tests", lambda: ["a"])
    assert rust_cover.main(["check"]) == 1
    assert rust_cover.main(["shard", "1"]) == 1
    calls: list[list[str]] = []
    monkeypatch.setattr(rust_cover, "workspace_tests", lambda: TESTS)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: calls.append(cmd))
    assert rust_cover.main(["shard", "3"]) == 0
    assert calls[0][:5] == ["cargo", "llvm-cov", "--locked", "--workspace", "--no-report"]
    assert calls[1][:4] == ["cargo", "llvm-cov", "report", "--lcov"]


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
