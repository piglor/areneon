"""The native observation sweep workflow (ADR-033 section 3, #1591): hardened and budgeted."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from scripts import native_observation_sweep as sweep

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
SHA = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def load(name: str) -> dict[Any, Any]:
    doc = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def triggers(doc: dict[Any, Any]) -> dict[str, Any]:
    # YAML 1.1 reads the key `on` as the boolean True.
    return doc.get("on") or doc[True]  # type: ignore[no-any-return]


def steps(doc: dict[Any, Any]) -> list[dict[str, Any]]:
    return [step for job in doc["jobs"].values() for step in job.get("steps", [])]


@pytest.fixture(scope="module")
def native() -> dict[Any, Any]:
    return load("native-sweep.yml")


def test_it_runs_from_ci_from_a_nightly_schedule_and_by_hand(native: dict[Any, Any]) -> None:
    on = triggers(native)
    assert set(on) == {"workflow_call", "schedule", "workflow_dispatch"}
    assert on["workflow_call"]["inputs"]["mode"]["required"] is True
    assert on["workflow_dispatch"]["inputs"]["mode"]["options"] == ["light", "heavy"]
    (entry,) = on["schedule"]
    minute, hour, day, month, weekday = entry["cron"].split()
    assert (day, month, weekday) == ("*", "*", "*")
    assert minute.isdigit()
    assert hour.isdigit()


def test_it_is_hardened_like_the_other_workflows(native: dict[Any, Any]) -> None:
    assert native["permissions"] == {"contents": "read"}
    assert "permissions" not in native["jobs"]["sweep"]
    text = (WORKFLOWS / "native-sweep.yml").read_text(encoding="utf-8")
    for forbidden in ("pull_request_target", "inputs.ref", "secrets."):
        assert forbidden not in text
    for step in steps(native):
        uses = str(step.get("uses", ""))
        assert not uses or uses.startswith("./.github/actions/") or SHA.match(uses), uses
        if uses.startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False
            assert "ref" not in step["with"]
        assert not uses.startswith("actions/cache/save@")


def test_the_budgets_are_enforced_by_the_script_and_the_job_timeout_is_only_the_backstop(
    native: dict[Any, Any],
) -> None:
    timeout = native["jobs"]["sweep"]["timeout-minutes"]
    heavy, light = (int(n) for n in re.findall(r"&& (\d+) \|\| (\d+)", timeout)[0])
    assert heavy * 60 > sweep.MODES["heavy"].budget_seconds
    assert light * 60 > sweep.MODES["light"].budget_seconds
    run = next(
        s["run"]
        for s in steps(native)
        if 'native_observation_sweep.py "$MODE"' in str(s.get("run", ""))
    )
    assert '--started "$SWEEP_STARTED"' in run
    assert '--commit "$HEAD_SHA"' in run
    assert (
        native["jobs"]["sweep"]["env"]["HEAD_SHA"]
        == "${{ github.event.pull_request.head.sha || github.sha }}"
    )
    assert native["jobs"]["sweep"]["env"]["MODE"] == "${{ inputs.mode || 'heavy' }}"


def test_every_sweep_job_runs_the_negative_control_and_uploads_a_failing_seed(
    native: dict[Any, Any],
) -> None:
    runs = [str(s.get("run", "")) for s in steps(native)]
    assert any(
        "--plant-failure" in r and 'test "$code" -eq 1' in r and "regressions/*.json" in r
        for r in runs
    )
    uploads = [
        s for s in steps(native) if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    regressions = next(
        s for s in uploads if str(s["with"]["name"]).startswith("native-sweep-regressions")
    )
    assert regressions["if"] == "failure()"
    assert regressions["with"]["path"] == ".tmp/native-sweep/artifact"
    assert (
        "${{ env.MODE }}" in regressions["with"]["name"]
    )  # light and heavy run in one ci run: one name each


def test_ci_calls_it_in_both_modes_and_requires_both_when_scope_asks(
    native: dict[Any, Any],
) -> None:
    ci = load("ci.yml")
    jobs = ci["jobs"]
    for mode, flag in (("light", "light"), ("heavy", "heavy")):
        job = jobs[f"native-sweep-{mode}"]
        assert job["uses"] == "./.github/workflows/native-sweep.yml"
        assert job["with"] == {"mode": mode}
        assert job["needs"] == "sweep-scope"
        assert job["if"] == f"needs.sweep-scope.outputs.{flag} == 'true'"
    needs = set(jobs["ci"]["needs"])
    assert {"sweep-scope", "native-sweep-light", "native-sweep-heavy"} <= needs
    script = next(
        s["run"] for s in jobs["ci"]["steps"] if "all required jobs passed" in s.get("name", "")
    )
    assert 'want native-sweep-light "$SWEEP_LIGHT"' in script
    assert 'want native-sweep-heavy "$SWEEP_HEAVY"' in script
    env = next(
        s["env"] for s in jobs["ci"]["steps"] if "all required jobs passed" in s.get("name", "")
    )
    assert env["SWEEP_LIGHT"] == "${{ needs.sweep-scope.outputs.light }}"
    assert env["SWEEP_HEAVY"] == "${{ needs.sweep-scope.outputs.heavy }}"
    assert set(ci["permissions"]) == {"contents"}


def test_the_scope_script_the_base_decides_and_the_scripts_exist() -> None:
    job = load("ci.yml")["jobs"]["sweep-scope"]
    run = next(s["run"] for s in job["steps"] if s.get("id") == "scope")
    assert 'git show "$BASE_SHA:scripts/native_sweep_scope.py"' in run
    assert "python3 -I scripts/native_sweep_scope.py" in run
    for name in ("native_sweep_scope.py", "native_observation_sweep.py"):
        assert (ROOT / "scripts" / name).is_file()
    assert (ROOT / sweep.FRESH_SCRIPT).is_file()
