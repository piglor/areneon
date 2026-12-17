"""The migration workflow: every parity check runs, nothing is written back, nothing is committed.

`migration.yml` is a manual run of the migration parity suite (docs/runbooks/migration.md) on
GitHub's runners: `compare` runs `make migrate-check` split into groups of checks (the long
battle-state spec oracle alone), `recapture` runs the runbook's recapture steps and hands back a
patch, and `size-check` runs the battle-level differential at its full size. Three things are
held here: the groups together are exactly the suite (a check added to `migrate_check.py` and
not to the matrix fails here), the workflow has no write permission and saves no cache, and the
recapture job commits and pushes nothing.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from scripts import migrate_check
from tests.scripts.test_workflow_cache_scope import composite_keys, steps_of, uses_of

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github/workflows/migration.yml"
ORACLE = "battle-state-spec-oracle"
SAVING = ("actions/cache@", "actions/cache/save@")


def doc() -> dict[str, Any]:
    loaded = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def triggers() -> dict[str, Any]:
    loaded: dict[Any, Any] = doc()
    on: dict[str, Any] = loaded[True]  # YAML reads the key `on` as True
    return on


def groups() -> list[dict[str, str]]:
    include = doc()["jobs"]["compare"]["strategy"]["matrix"]["include"]
    assert isinstance(include, list)
    return include


def listed_checks() -> list[str]:
    out = subprocess.run(
        ["python3", "-m", "scripts.migrate_check", "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.split(":", 1)[0] for line in out.splitlines() if line]


def test_the_workflow_is_manual() -> None:
    assert set(triggers()) == {"workflow_dispatch"}


def test_the_workflow_cannot_write() -> None:
    assert doc()["permissions"] == {"contents": "read"}
    assert all("permissions" not in job for job in doc()["jobs"].values())


def test_no_step_saves_a_cache_or_runs_a_local_action() -> None:
    for step in steps_of(doc()):
        target = uses_of(step)
        assert not target.startswith(SAVING), target
        assert not target.startswith(("./", "../")), target
        options = step.get("with") or {}
        for key in ("cache", "enable-cache", "cache-dependency-path"):
            assert key not in options, (target, key)
        if target.startswith("actions/setup-node@"):
            assert options.get("package-manager-cache") is False


def test_every_action_is_pinned_by_sha() -> None:
    for step in steps_of(doc()):
        target = str(step.get("uses") or "")
        if target:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", target), target


def test_the_restored_keys_are_the_keys_ci_saves() -> None:
    pnpm = [k.replace("steps.store.", "steps.pnpm-store.") for k in composite_keys("pnpm-install")]
    showdown = [k.replace("steps.pin.", "steps.showdown-pin.") for k in composite_keys("showdown")]
    for name, job in doc()["jobs"].items():
        restored = [
            str(s["with"]["key"])
            for s in job["steps"]
            if uses_of(s).startswith("actions/cache/restore@")
        ]
        assert restored == pnpm + showdown, name


def test_an_input_never_reaches_a_script_inline() -> None:
    for step in steps_of(doc()):
        assert "${{ inputs." not in str(step.get("run") or "")
        assert "${{ matrix." not in str(step.get("run") or "")


def test_the_groups_are_exactly_the_checks_migrate_check_lists() -> None:
    wanted = listed_checks()
    assert wanted == [c.id for c in migrate_check.CHECKS]
    used = [check for group in groups() for check in group["only"].split()]
    assert sorted(used) == sorted(wanted)  # every check once, none unknown


def test_the_spec_oracle_runs_in_its_own_group() -> None:
    owners = [g for g in groups() if ORACLE in g["only"].split()]
    assert len(owners) == 1
    assert owners[0]["only"].split() == [ORACLE]


def test_each_group_keeps_the_runbook_order_of_its_checks() -> None:
    order = listed_checks()
    for group in groups():
        ids = group["only"].split()
        assert ids == sorted(ids, key=order.index), group["name"]


def test_a_group_job_runs_the_suite_through_make_with_only_flags() -> None:
    run = next(
        s["run"] for s in doc()["jobs"]["compare"]["steps"] if "migrate-check" in str(s.get("run"))
    )
    assert "make migrate-check" in run
    assert "--only" in run
    assert "--recapture" not in run


def test_compare_uploads_its_summary_when_a_check_is_red() -> None:
    uploads = [
        s
        for s in doc()["jobs"]["compare"]["steps"]
        if uses_of(s).startswith("actions/upload-artifact@")
    ]
    assert [u["if"] for u in uploads] == ["always()"]


def test_size_check_runs_the_battle_differential_at_2000_battles() -> None:
    runs = " ".join(str(s.get("run") or "") for s in doc()["jobs"]["size-check"]["steps"])
    assert "differential-battle.ts --battles 2000" in runs


def recapture_runs() -> str:
    jobs = doc()["jobs"]
    return "\n".join(
        str(s.get("run") or "")
        for name in ("recapture", "differential-part", "recapture-finish")
        for s in jobs[name]["steps"]
    )


def test_the_recapture_runs_the_runbooks_steps() -> None:
    runs = recapture_runs()
    assert re.search(r"MIGRATE_ARGS=.*--recapture", runs)
    for needle in (
        "generate.ts generate",
        "capture-search-fidelity-corpus.ts --extend --dataset",
        "report-cli.ts --json",
        "differential-report.ts --part",
        "differential-report.ts --merge",
        "export-role-sets-prior.ts",
        "capture-samples.ts",
    ):
        assert needle in runs, needle


def test_the_differential_report_parts_are_the_committed_corpora() -> None:
    matrix = doc()["jobs"]["differential-part"]["strategy"]["matrix"]
    assert matrix["part"] == ["random", "search-fidelity", "unavailable"]
    text = (ROOT / "packages/team-dataset/src/differential-mechanics.ts").read_text(
        encoding="utf-8"
    )
    for part in matrix["part"]:
        assert f'id: "{part}"' in text


def test_the_recapture_commits_and_pushes_nothing() -> None:
    runs = recapture_runs()
    assert not re.search(r"git (commit|push|tag|merge|reset|checkout|stash)", runs)
    assert "gh " not in runs
    assert "persist-credentials: false" in PATH.read_text(encoding="utf-8")
    for step in steps_of(doc()):
        if uses_of(step).startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False


def test_the_recapture_uploads_the_patch_the_file_list_and_the_summaries() -> None:
    steps = doc()["jobs"]["recapture-finish"]["steps"]
    uploads = [s for s in steps if uses_of(s).startswith("actions/upload-artifact@")]
    assert len(uploads) == 1
    assert uploads[0]["if"] == "always()"
    assert uploads[0]["with"]["path"] == "out"
    written = " ".join(str(s.get("run") or "") for s in steps)
    for name in ("recapture.patch", "changed-files.txt", "recapture-summary.json"):
        assert f"out/{name}" in written


@pytest.mark.parametrize("job", ["compare", "recapture", "differential-part", "size-check"])
def test_every_job_has_a_timeout(job: str) -> None:
    assert 0 < doc()["jobs"][job]["timeout-minutes"] <= 360


def test_the_scripts_the_workflow_runs_exist() -> None:
    text = PATH.read_text(encoding="utf-8")
    for script in set(re.findall(r"node (packages/[\w./-]+\.ts)", text)):
        assert (ROOT / script).is_file(), script


def test_every_run_script_is_valid_bash() -> None:
    for step in steps_of(doc()):
        script = step.get("run")
        if script:
            done = subprocess.run(
                ["bash", "-n"], input=str(script), text=True, capture_output=True, check=False
            )
            assert done.returncode == 0, (script, done.stderr)


def test_every_checkout_has_the_history_the_rules_channel_check_reads() -> None:
    checkouts = [s for s in steps_of(doc()) if uses_of(s).startswith("actions/checkout@")]
    assert checkouts
    for step in checkouts:
        assert step["with"]["fetch-depth"] == 0


def test_only_the_pinned_showdown_is_fetched() -> None:
    text = PATH.read_text(encoding="utf-8")
    code = re.sub(r"^\s*#.*$", "", text, flags=re.M)
    assert not re.search(r"^\s*submodules:", code, flags=re.M)
    assert "--recurse-submodules" not in code
    updates = re.findall(r"git submodule update[^\n]*", code)
    assert updates
    for line in updates:
        assert line.endswith("vendor/pokemon-showdown")
