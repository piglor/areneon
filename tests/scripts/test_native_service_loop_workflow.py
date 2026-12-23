"""Every case of the service loop's proof runs in exactly one part of its workflow."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/native-service-loop.yml"
SUITE = "packages/team-dataset/test/native-service-loop.python.test.ts"
#: A case's name: an ``it("...")``, or the first item of a row of ``it.each`` on its own line.
CASE = re.compile(r'^(?:  it\(|    \[)"([^"]+)"', re.MULTILINE)


def workflow() -> dict[Any, Any]:
    loaded: dict[Any, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return loaded


def test_each_case_is_in_exactly_one_part() -> None:
    names = CASE.findall((ROOT / SUITE).read_text(encoding="utf-8"))
    assert len(names) == 8
    parts = [row["cases"] for row in workflow()["jobs"]["prove"]["strategy"]["matrix"]["include"]]
    for name in names:
        assert [bool(re.search(cases, name)) for cases in parts].count(True) == 1, name
    for cases in parts:  # and no pattern names a case that is gone
        for pattern in cases.split("|"):
            assert any(re.search(pattern, name) for name in names), pattern


def test_the_paths_that_start_it_exist() -> None:
    # PyYAML reads the key `on` as True.
    paths = workflow()[True]["pull_request"]["paths"]
    assert SUITE in paths
    for path in paths:
        assert any(ROOT.glob(path.removesuffix("/**"))), path
