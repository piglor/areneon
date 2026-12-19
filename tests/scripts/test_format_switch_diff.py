"""The dry run of a regulation switch, and its gate on the lines that still spell the live format.

``MAX_LITERAL_LINES`` is the residual: the lines of source, test, script and workflow files outside
the records that still spell the live format id. They are kept for a reason (a used record's
own path, a frozen sample generator, a hashed crate, a test of a record's file name); the
number may only go down, and a new line that needs the format reads the active regulation instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from areneon_ml.regulation import (
    ACTIVE_FORMAT,
    ACTIVE_OPEN_FORMAT,
    ActiveRegulation,
    ActiveRegulationError,
    active_regulation,
)

from scripts import check_format_switch as sw

MAX_LITERAL_LINES = 118
ACTIVE: ActiveRegulation = {
    "format_id": "gen9x",
    "open_format_id": "gen9xbo3",
    "regulation": "X-1",
}


def test_the_residual_literal_lines_are_within_the_gate() -> None:
    files = sw.tracked_files()
    sites = sw.literal_sites(files, active_regulation())
    assert len(sites) <= MAX_LITERAL_LINES, (
        "a new line spells the live format id: read the active regulation"
    )
    assert len(sites) > 0.9 * MAX_LITERAL_LINES, "the residual fell: lower MAX_LITERAL_LINES to it"


def test_the_gate_catches_a_planted_literal(tmp_path: Path) -> None:
    (tmp_path / "a.ts").write_text(f'const F = "{ACTIVE_FORMAT}";\n// {ACTIVE_OPEN_FORMAT}\n')
    (tmp_path / "b.ts").write_text("const F = 1;\n")
    (tmp_path / "bin.ts").write_bytes(b"\xff\xfe")
    (tmp_path / "notes.md").write_text(f"{ACTIVE_FORMAT}\n")
    files = ["a.ts", "b.ts", "bin.ts", "notes.md", f"fixtures/showdown/{ACTIVE_FORMAT}/x.json"]
    sites = sw.literal_sites(files, active_regulation(), tmp_path)
    assert [(p, n) for p, n, _ in sites] == [("a.ts", 1), ("a.ts", 2)]


def test_a_longer_id_is_not_the_live_format() -> None:
    pattern = sw.literal_pattern(ACTIVE)
    assert pattern.search("x gen9x y")
    assert pattern.search("gen9xbo3")
    assert not pattern.search("gen9xbo5")
    assert not pattern.search("agen9x")


def test_records_and_prose_are_not_code() -> None:
    assert sw.is_record("fixtures/showdown/f/a.json")
    assert sw.is_record("config/x.json")
    assert sw.is_record("README.md")
    assert not sw.is_record("packages/a/src/b.ts")


def test_the_next_record_is_checked_like_the_real_one() -> None:
    nxt = sw.next_regulation(ACTIVE, "gen9y")
    assert nxt == {"format_id": "gen9y", "open_format_id": "gen9ybo3", "regulation": "X-1"}
    with pytest.raises(ActiveRegulationError):
        sw.next_regulation(ACTIVE, "Not A Format")


def test_keyed_paths_name_what_the_next_format_needs() -> None:
    nxt = sw.next_regulation(ACTIVE, "gen9y")
    files = [
        "fixtures/showdown/gen9x/a.json",
        "fixtures/showdown/gen9y/a.json",
        "fixtures/showdown/gen9xbo3/open.json",
        "config/mechanics/gen9x.json",
        "src/free.ts",
    ]
    found = sw.keyed_paths(files, ACTIVE, nxt)
    assert found == [
        ("fixtures/showdown/gen9x/a.json", "fixtures/showdown/gen9y/a.json", True),
        ("fixtures/showdown/gen9xbo3/open.json", "fixtures/showdown/gen9ybo3/open.json", False),
        ("config/mechanics/gen9x.json", "config/mechanics/gen9y.json", False),
    ]


def test_the_report_counts_lines_and_lists_the_missing_paths() -> None:
    sites = [("a.ts", 1, "x"), ("a.ts", 2, "y"), ("b.ts", 3, "z")]
    paths = [("p/gen9x", "p/gen9y", False), ("q/gen9x", "q/gen9y", True)]
    text = sw.report(sites, paths, show_paths=True)
    assert "3 line(s)" in text
    assert "   2  a.ts" in text
    assert "2 tracked path(s)" in text
    assert "1 have no counterpart" in text
    assert "needs p/gen9y" in text
    assert "needs q/gen9y" not in text
    assert "needs" not in sw.report(sites, paths, show_paths=False)


def test_the_command_fails_over_the_gate_and_passes_within_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert sw.main(["--max", str(MAX_LITERAL_LINES), "--next", "gen9championsvgc2026regme"]) == 0
    assert "still spell the live format id" in capsys.readouterr().out
    assert sw.main(["--max", "0", "--paths"]) == 1
    captured = capsys.readouterr()
    assert "needs " in captured.out
    assert "a new literal must read the active regulation" in captured.err
