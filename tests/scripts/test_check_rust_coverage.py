"""The per-file Rust coverage floor (scripts/check_rust_coverage.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.check_rust_coverage import below_floor, main


def summary(*files: tuple[str, int, float]) -> dict[str, Any]:
    return {
        "data": [
            {
                "files": [
                    {"filename": name, "summary": {"lines": {"count": count, "percent": percent}}}
                    for name, count, percent in files
                ]
            }
        ]
    }


def test_a_file_under_the_floor_is_named_and_files_at_it_pass() -> None:
    document = summary(
        ("/r/crates/a/src/x.rs", 10, 100.0),
        ("/r/crates/a/src/y.rs", 10, 89.99),
        ("/r/crates/a/src/z.rs", 10, 90.0),
        ("/r/crates/a/src/empty.rs", 0, 0.0),
        ("/r/vendor/other/src/w.rs", 10, 1.0),
    )
    assert below_floor(document, 90.0) == ["a/src/y.rs: 89.99% < 90.0%"]
    assert below_floor(document, 50.0) == []


def test_the_command_exits_one_on_a_low_file_and_zero_otherwise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    low = tmp_path / "low.json"
    low.write_text(json.dumps(summary(("/r/crates/a/src/y.rs", 10, 10.0))), encoding="utf-8")
    assert main([str(low)]) == 1
    assert "a/src/y.rs" in capsys.readouterr().err
    good = tmp_path / "good.json"
    good.write_text(json.dumps(summary(("/r/crates/a/src/y.rs", 10, 95.0))), encoding="utf-8")
    assert main([str(good), "--min", "90"]) == 0
    assert "1 files, each at least 90.0%" in capsys.readouterr().out
