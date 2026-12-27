"""The evaluation teams workflow: read-only, bounded, and it hands out no team."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github/workflows/evaluation-teams.yml"
SHA = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def load() -> dict[Any, Any]:
    doc = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def test_it_runs_by_hand_and_on_a_change_of_its_own_files_only() -> None:
    doc = load()
    on = doc.get("on") or doc[True]  # YAML 1.1 reads the key `on` as a boolean
    assert sorted(on) == ["pull_request", "workflow_dispatch"]
    paths = on["pull_request"]["paths"]
    assert all((ROOT / path).is_file() for path in paths)
    code = [f"packages/team-dataset/{d}/evaluation-teams.ts" for d in ("src", "scripts")]
    own = {str(PATH.relative_to(ROOT)), *code}
    # Every teams file it generates from, or reads the hashes of, and nothing else.
    steps = " ".join(str(step.get("run")) for step in doc["jobs"]["generate"]["steps"])
    assert sorted(paths) == sorted(own | set(re.findall(r"config/evaluation/[\w.-]+\.json", steps)))


def test_it_reads_only_and_uploads_nothing() -> None:
    doc = load()
    assert doc["permissions"] == {"contents": "read"}
    text = PATH.read_text(encoding="utf-8")
    for forbidden in (
        "upload-artifact",
        "release create",
        "release upload",
        "git push",
        "cache/save",
    ):
        assert forbidden not in text
    for job in doc["jobs"].values():
        assert job["timeout-minutes"] <= 60
        for step in job["steps"]:
            used = str(step.get("uses") or "").split(" ", maxsplit=1)[0]
            assert used == "" or used.startswith("./.github/actions/") or SHA.match(used), used


def test_the_training_dataset_is_the_one_the_other_workflows_pin() -> None:
    pinned = load()["env"]
    other = yaml.safe_load(
        (ROOT / ".github/workflows/sheet-quality.yml").read_text(encoding="utf-8")
    )["env"]
    assert pinned == other
