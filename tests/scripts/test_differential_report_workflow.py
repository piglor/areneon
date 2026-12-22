"""The differential report workflow: manual, bounded, read-only, and red on a difference."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github/workflows/differential-report.yml"
CHECK = ROOT / "scripts/check-differential-report.sh"
SHA = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
CORPORA = ("random", "search-fidelity", "unavailable")
EXPRESSION = re.compile(r"\$\{\{")


def load() -> dict[Any, Any]:
    doc = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def steps(doc: dict[Any, Any]) -> list[dict[str, Any]]:
    return [step for job in doc["jobs"].values() for step in job.get("steps", [])]


def test_it_is_manual_and_read_only() -> None:
    doc = load()
    on = doc.get("on") or doc[True]  # YAML 1.1 reads the key `on` as a boolean
    assert list(on) == ["workflow_dispatch"]
    assert doc["permissions"] == {"contents": "read"}
    text = PATH.read_text(encoding="utf-8")
    for forbidden in ("git commit", "git push", "gh pr", "git apply"):
        assert forbidden not in text


def test_every_action_is_pinned_to_a_commit_and_no_step_saves_a_cache() -> None:
    for step in steps(load()):
        used = str(step.get("uses") or "")
        if used:
            assert SHA.match(used.split(" ", maxsplit=1)[0]), used
            assert not used.startswith(("actions/cache@", "actions/cache/save@"))


def test_every_job_is_time_limited_and_checks_out_the_whole_history_without_credentials() -> None:
    for name, job in load()["jobs"].items():
        assert isinstance(job.get("timeout-minutes"), int), name
        checkouts = [
            s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@")
        ]
        assert len(checkouts) == 1, name
        assert checkouts[0]["with"]["fetch-depth"] == 0, name
        assert checkouts[0]["with"]["persist-credentials"] is False, name


def test_the_showdown_cache_is_keyed_by_the_pin_and_has_no_fallback() -> None:
    for name, job in load()["jobs"].items():
        caches = [s for s in job["steps"] if s.get("id") == "showdown"]
        assert len(caches) == 1, name
        assert "restore-keys" not in caches[0]["with"], name
        assert "steps.showdown-pin.outputs.sha" in caches[0]["with"]["key"], name


def test_no_expression_stands_inside_a_shell_block() -> None:
    for step in steps(load()):
        assert not EXPRESSION.search(str(step.get("run") or "")), step.get("name")


def test_one_part_per_committed_corpus_then_one_merge_that_ends_in_the_verdict() -> None:
    doc = load()
    assert tuple(doc["jobs"]["part"]["strategy"]["matrix"]["part"]) == CORPORA
    assert doc["jobs"]["merge"]["needs"] == "part"
    runs = [str(s.get("run") or "") for s in doc["jobs"]["part"]["steps"]]
    assert any("--part" in r and "--parts" in r for r in runs)
    merge = doc["jobs"]["merge"]["steps"]
    assert any("--merge" in str(s.get("run") or "") for s in merge)
    uploads = [i for i, s in enumerate(merge) if "upload-artifact" in str(s.get("uses"))]
    assert [merge[i]["with"]["name"] for i in uploads] == ["differential-report"]
    # the verdict is the last step, after the upload: the report is kept as evidence either way
    assert "check-differential-report.sh" in str(merge[-1]["run"])
    assert uploads[0] < len(merge) - 1


def test_the_corpora_are_the_ones_the_script_runs() -> None:
    source = (ROOT / "packages/team-dataset/src/differential-mechanics.ts").read_text(
        encoding="utf-8"
    )
    assert tuple(re.findall(r'\{ id: "([a-z-]+)", dir:', source)) == CORPORA


def verdict(tmp_path: Path, content: str | None) -> subprocess.CompletedProcess[str]:
    report = tmp_path / "self-report.json"
    if content is not None:
        report.write_text(content, encoding="utf-8")
    env = {**os.environ, "GITHUB_SHA": "abc", "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}
    return subprocess.run(
        ["bash", str(CHECK), str(report)], capture_output=True, text=True, env=env, check=False
    )


def test_a_report_without_a_difference_passes(tmp_path: Path) -> None:
    done = verdict(tmp_path, json.dumps({"differences": []}))
    assert done.returncode == 0, done.stdout
    assert "0 differences" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_a_report_with_a_difference_fails(tmp_path: Path) -> None:
    done = verdict(tmp_path, json.dumps({"differences": [{"entity": "x"}]}))
    assert done.returncode == 1
    assert "::error::the differential report lists 1 differences" in done.stdout


@pytest.mark.parametrize(
    "content", [None, "not json", "{}", '{"differences": 3}', '{"differences": null}']
)
def test_a_report_whose_count_cannot_be_read_fails(tmp_path: Path, content: str | None) -> None:
    done = verdict(tmp_path, content)
    assert done.returncode == 1
    assert "::error::the differential report's difference count cannot be read" in done.stdout
