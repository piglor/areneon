"""The differential report workflow: manual, one job per corpus, nothing written back."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github/workflows/differential-report.yml"
SHA = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
CORPORA = ("random", "search-fidelity", "unavailable")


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


def test_one_part_per_committed_corpus_then_one_merge() -> None:
    doc = load()
    assert tuple(doc["jobs"]["part"]["strategy"]["matrix"]["part"]) == CORPORA
    assert doc["jobs"]["merge"]["needs"] == "part"
    runs = [str(s.get("run") or "") for s in doc["jobs"]["part"]["steps"]]
    assert any("--part" in r and "--parts" in r for r in runs)
    merged = [str(s.get("run") or "") for s in doc["jobs"]["merge"]["steps"]]
    assert any("--merge" in r for r in merged)
    uploads = [s for s in doc["jobs"]["merge"]["steps"] if "upload-artifact" in str(s.get("uses"))]
    assert [u["with"]["name"] for u in uploads] == ["differential-report"]


def test_the_corpora_are_the_ones_the_script_runs() -> None:
    source = (ROOT / "packages/team-dataset/src/differential-mechanics.ts").read_text(
        encoding="utf-8"
    )
    assert tuple(re.findall(r'\{ id: "([a-z-]+)", dir:', source)) == CORPORA
