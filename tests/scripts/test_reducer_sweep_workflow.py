"""The reducer sweep's workflow: read-only, pinned, and run for what can make the reducer refuse."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
SWEEP: dict[Any, Any] = yaml.safe_load(
    (ROOT / ".github/workflows/reducer-sweep.yml").read_text(encoding="utf-8")
)
STEPS: list[dict[str, Any]] = SWEEP["jobs"]["sweep"]["steps"]


def test_it_cannot_write_and_every_action_is_pinned() -> None:
    assert SWEEP["permissions"] == {"contents": "read"}
    for step in STEPS:
        uses = str(step.get("uses", ""))
        pinned = re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", uses)
        assert not uses or uses.startswith("./.github/actions/") or pinned, uses
        if uses.startswith("actions/checkout@"):
            assert step["with"] == {"persist-credentials": False}
        assert "${{" not in str(step.get("run", ""))


def test_every_path_it_watches_exists() -> None:
    # YAML 1.1 reads the key `on` as the boolean True.
    paths = SWEEP[True]["pull_request"]["paths"]
    assert "config/regulation/**" in paths
    for path in paths:
        assert list(ROOT.glob(path)), path


def test_a_few_thousand_battles_are_played_and_a_refusal_fails_the_job() -> None:
    job = SWEEP["jobs"]["sweep"]
    assert int(job["env"]["BATTLES"]) * len(job["strategy"]["matrix"]["mix"]) == 3000
    assert job["strategy"]["fail-fast"] is False
    # The report goes through a pipe, so its exit status has to survive it.
    assert STEPS[-1]["run"].startswith("set -o pipefail\n")
