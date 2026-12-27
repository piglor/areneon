"""The jobs of ci.yml that a pull request may skip are gated by the scope (#1530).

`scripts/ci_scope.py` decides, from the changed paths of an ordinary pull request, which of
the jobs that used to run on every run are needed. Four things hold, and this file pins each:

1. every job of ci.yml is always on or gated by one declared flag of the `scope` job;
2. only an ordinary pull request skips: pushes, manual runs, merge queue runs and Trunk's
   test pull requests get every flag;
3. the required `ci` job passes when a job is skipped by its flag and fails on any failure,
   cancellation or lost job;
4. every top-level path of the repository is mapped, and a path that is not mapped runs
   everything.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from scripts import check_cuda_separation, ci_scope, native_sweep_scope, rust_cover

ROOT = ci_scope.ROOT
CI = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
JOBS: dict[str, dict[str, Any]] = CI["jobs"]

# job -> the scope output that gates it. The test suites keep their own (ts, py); the rest are the
# #1530 flags.
GATED = {
    "python-test": "py",
    "python-coverage": "py",
    "ts-test": "ts",
    "ts-coverage": "ts",
    "python-static": "py_static",
    "ts-static": "ts_static",
    "ninjask": "ninjask",
    "rust": "rust",
    "database": "database",
    "importer-image": "importer",
    "licences": "licences",
}
# Jobs that read the whole tree or decide scope: they run on every run (dco has its own event
# condition).
ALWAYS_ON = {"scope", "sweep-scope", "team-guard", "gitleaks", "osv", "dco", "ci", "dynamic-ci"}
# Jobs with their own event condition. dco is the old exception. dynamic-ci only records Trunk
# Dynamic CI verdicts for pull requests (Learning mode): no job needs it, so it cannot skip a
# merge queue run.
EVENT_CONDITION = {"dco", "dynamic-ci"}
# Jobs that read the whole tree and skip only when the scope calls the push run superseded.
SUPERSEDED_SKIP = {"team-guard", "gitleaks", "osv"}
SWEEPS = {"native-sweep-light": "light", "native-sweep-heavy": "heavy"}
# The shards of a gated job: gated by the same flag; `ci` reads them through their merging job.
SHARDS = {"rust-test": "rust"}


def test_every_job_is_always_on_or_gated_by_a_declared_flag() -> None:
    declared = set(JOBS["scope"]["outputs"])
    assert set(ci_scope.JOBS) <= declared
    classified = set(GATED) | ALWAYS_ON | set(SWEEPS) | set(SHARDS)
    assert set(JOBS) == classified, "a new job must be classified here"
    for job, flag in {**GATED, **SHARDS}.items():
        assert flag in declared, job
        assert JOBS[job]["if"] == f"needs.scope.outputs.{flag} == 'true'", job
        assert "scope" in _needs(JOBS[job]), job
    for job in ALWAYS_ON - EVENT_CONDITION - SUPERSEDED_SKIP - {"ci"}:
        assert "if" not in JOBS[job], job
    # The jobs no flag gates skip only on a superseded push run (#1702).
    for job in SUPERSEDED_SKIP:
        assert JOBS[job]["if"] == "needs.scope.outputs.superseded != 'true'", job
        assert "scope" in _needs(JOBS[job]), job
    for job, flag in SWEEPS.items():
        assert JOBS[job]["if"] == f"needs.sweep-scope.outputs.{flag} == 'true'"


def test_the_rust_matrix_has_one_cover_row_per_coverage_shard() -> None:
    rows = JOBS["rust-test"]["strategy"]["matrix"]["include"]
    cover = [row for row in rows if row["cover"]]
    assert sorted(row["shard"] for row in cover) == list(range(1, rust_cover.SHARDS + 1))
    # The TypeScript reference of the row gate is made where the row gate runs: the last shard.
    assert [row["shard"] for row in cover if row["ref"]] == [rust_cover.SHARDS]
    assert [row for row in rows if not row["cover"] and row["ref"]] == []
    assert len({row["name"] for row in rows}) == len(rows)


def _needs(job: dict[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def test_no_job_filters_on_the_event_or_the_branch_itself() -> None:
    # The only place that tells a pull request from the rest is scripts/ci_scope.py (whose outputs
    # are all "true" outside an ordinary pull request): a job with its own event condition could
    # skip a merge queue run. dco and dynamic-ci (which gates nothing) are the exceptions.
    for name, job in JOBS.items():
        condition = str(job.get("if", ""))
        if name not in EVENT_CONDITION | {"ci"}:
            assert "github." not in condition, name


def test_the_scope_job_writes_every_flag_even_when_the_base_script_predates_one() -> None:
    steps = {step.get("id"): step for step in JOBS["scope"]["steps"]}
    run = steps["scope"]["run"]
    flag_loop = run.split("for flag in", 1)[1].split(";", 1)[0].split()
    assert set(flag_loop) == set(ci_scope.JOBS)
    assert 'grep -q "^${flag}=" "$GITHUB_OUTPUT" || echo "${flag}=true"' in run


@pytest.mark.parametrize(
    ("event", "head_ref"),
    [
        ("push", "main"),
        ("workflow_dispatch", "main"),
        ("merge_group", "gh-readonly-queue/main/pr-1"),
        ("pull_request", "trunk-merge/pr-1/abc"),
        ("", ""),
    ],
)
def test_every_event_but_an_ordinary_pull_request_runs_every_job(event: str, head_ref: str) -> None:
    result = ci_scope.decide(event, head_ref, ["README.md"], ci_scope.workspace())
    assert {job: result[job] for job in ci_scope.JOBS} == dict.fromkeys(ci_scope.JOBS, "true")
    assert result["ts"] == result["py"] == result["full"] == "true"


def test_a_pull_request_that_cannot_be_classified_runs_every_job() -> None:
    unknown: list[list[str] | None] = [None, []]
    for changed in unknown:
        result = ci_scope.decide("pull_request", "x", changed, ci_scope.workspace())
        assert all(result[job] == "true" for job in ci_scope.JOBS)
    result = ci_scope.decide("pull_request", "x", ["newdir/a.txt"], ci_scope.workspace())
    assert all(result[job] == "true" for job in ci_scope.JOBS)


def flags(*changed: str) -> set[str]:
    result = ci_scope.decide("pull_request", "feature", list(changed), ci_scope.workspace())
    return {job for job in ci_scope.JOBS if result[job] == "true"}


ALL = set(ci_scope.JOBS)


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (["README.md"], set()),
        (["CONTRIBUTING.md"], set()),
        ([".github/CODEOWNERS"], ALL),
        (["docs/architecture/x.md"], set()),
        (["crates/areneon-loop/src/lib.rs"], {"rust", "ninjask"}),
        (["Cargo.lock"], {"rust", "ninjask"}),
        (["tests/ml/native/sampler_oracle.py"], {"py_static", "rust", "ninjask"}),
        (
            ["packages/rules-importer/Dockerfile"],
            {"ts_static", "ninjask", "database", "importer", "licences"},
        ),
        (["db/compose.yaml"], {"database", "importer", "ninjask", "licences"}),
        (["ml/areneon_ml/x.py"], {"py_static", "rust", "ninjask"}),
        (["packages/bot-client/src/a.ts"], {"ts_static", "ninjask"}),
        (["packages/replay-view/web/a.cjs"], {"ts_static", "ninjask"}),
        (
            ["packages/showdown-bridge/src/a.ts"],
            {"ts_static", "rust", "ninjask", "database", "importer"},
        ),
        (["packages/rules-store/src/a.ts"], {"ts_static", "ninjask", "database", "importer"}),
        (
            ["packages/schema/python/areneon_contracts/a.py"],
            {"ts_static", "py_static", "rust", "ninjask", "database", "importer"},
        ),
        (["config/x.json"], {"ts_static", "rust", "ninjask"}),
        (
            ["fixtures/rules-releases/a.json"],
            {"ts_static", "rust", "ninjask", "database", "importer"},
        ),
        (["evaluation/register-heads/a.json"], {"ts_static", "ninjask"}),
        (["db/migrations/a.sql"], {"database", "importer", "ninjask", "licences"}),
        (["eslint.config.js"], {"ts_static", "ninjask"}),
        (["ml/pyproject.toml"], {"py_static", "rust", "ninjask", "licences"}),
        (["packages/bot-client/package.json"], ALL),
        (["packages/bot-client/src/a.ts", "crates/x/src/lib.rs"], {"ts_static", "rust", "ninjask"}),
        ([".github/workflows/ci.yml"], ALL),
        ([".github/workflows/other.yml"], ALL),
        (["Makefile"], ALL),
        (["vendor/ninjask"], ALL),
        (["vendor/pokemon-showdown"], ALL),
        (["rust-toolchain.toml"], ALL),
        ([".nvmrc"], ALL),
        (["uv.lock"], ALL),
        (["pnpm-lock.yaml"], ALL),
        (["scripts/ci_scope.py"], ALL),
    ],
)
def test_what_a_change_needs(changed: list[str], expected: set[str]) -> None:
    assert flags(*changed) == expected


def tracked() -> list[str]:
    run = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return run.stdout.splitlines()


def test_every_top_level_path_is_mapped_and_an_unmapped_one_runs_everything() -> None:
    inert = ci_scope.INERT_FILES | {"LICENSE", "NOTICE"}
    mapped = (
        set(ci_scope.ROOT_FILE_JOBS)
        | set(ci_scope.DIR_JOBS)
        | set(ci_scope.ALL_DIRS)
        | {"packages"}
        | inert
    )
    tops = {path.split("/")[0] for path in tracked()}
    assert tops <= mapped, f"map these in scripts/ci_scope.py: {sorted(tops - mapped)}"
    graph = ci_scope.workspace()
    assert ci_scope.path_jobs("a-new-directory/file.txt", graph) == ALL
    assert ci_scope.path_jobs("a-new-root-file", graph) == ALL
    assert ci_scope.path_jobs("packages/a-new-package/src/a.ts", graph) == ALL


def test_every_workspace_package_is_classified_for_the_light_sweep() -> None:
    graph = ci_scope.workspace()
    read = ci_scope.dependencies(ci_scope.NATIVE_SEEDS, graph)
    # Safety: only packages the native sweep never reads may skip it. A package left out
    # (the private team store, which no code outside it may name) counts as read, so a
    # change to it runs the sweep.
    assert set(native_sweep_scope.UNREAD_PACKAGES) <= set(graph) - read
    assert len(set(graph) - read - set(native_sweep_scope.UNREAD_PACKAGES)) <= 1


def test_the_native_packages_cover_what_the_native_jobs_name() -> None:
    graph = ci_scope.workspace()
    read = ci_scope.dependencies(ci_scope.NATIVE_SEEDS, graph)
    text = ""
    for base in ("crates",):
        for path in (ROOT / base).rglob("*"):
            if path.is_file() and path.suffix in {".rs", ".py", ".toml", ".sh"}:
                text += path.read_text(errors="replace")
    for path in (ROOT / "scripts").glob("native_*.py"):
        text += path.read_text(errors="replace")
    for job in ("ninjask", "rust"):
        text += yaml.dump(JOBS[job])
    named = set(re.findall(r"packages/([a-z][a-z-]*)", text)) & set(graph)
    assert named <= read, sorted(named - read)
    database = ci_scope.dependencies(ci_scope.DATABASE_SEEDS, graph)
    assert {"rules-store", "rules-importer"} <= database


def run_ci(
    scope: dict[str, str], overrides: dict[str, str] | None = None, heavy: str = "false"
) -> int:
    """Run the `ci` script as the runner would: a job's result follows its flag."""
    script = next(
        step["run"]
        for step in JOBS["ci"]["steps"]
        if "all required jobs passed" in step.get("name", "")
    )
    results = dict.fromkeys(JOBS["ci"]["needs"], "success")
    for job, flag in GATED.items():
        if scope.get(flag) == "false":
            results[job] = "skipped"
    results["native-sweep-heavy"] = "success" if heavy == "true" else "skipped"
    superseded = scope.get("superseded") == "true"
    if superseded:
        results.update(dict.fromkeys([*SUPERSEDED_SKIP, *SWEEPS], "skipped"))
    results.update(overrides or {})
    env = {
        "PATH": os.environ["PATH"],
        "RESULTS": json.dumps({k: {"result": v} for k, v in results.items()}),
    }
    for key, expr in JOBS["ci"]["steps"][0]["env"].items():
        if key == "RESULTS":
            continue
        if "needs.scope.outputs." in expr:
            env[key] = scope[expr.split("needs.scope.outputs.")[1].split(" ")[0]]
        elif ".outputs.light" in expr:
            env[key] = "false" if superseded else "true"
        else:
            env[key] = heavy
    proc = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    return proc.returncode


ON = {**{flag: "true" for flag in [*ci_scope.JOBS, "ts", "py"]}, "superseded": "false"}
SUPERSEDED = {**dict.fromkeys([*ci_scope.JOBS, "ts", "py"], "false"), "superseded": "true"}


def test_ci_passes_a_superseded_push_that_skipped_everything() -> None:
    assert run_ci(SUPERSEDED) == 0


@pytest.mark.parametrize("job", sorted([*SUPERSEDED_SKIP, *GATED, *SWEEPS]))
def test_ci_fails_a_superseded_push_where_a_job_ran(job: str) -> None:
    assert run_ci(SUPERSEDED, {job: "success"}) != 0, job


def test_a_superseded_run_is_not_a_license_to_skip_when_the_flag_is_false() -> None:
    # not superseded: the always-on jobs must have passed
    assert run_ci(ON, {"osv": "skipped"}) != 0


def test_ci_passes_when_every_job_ran_and_passed() -> None:
    assert run_ci(ON) == 0
    assert run_ci(ON, heavy="true") == 0


@pytest.mark.parametrize("job", sorted(GATED))
def test_ci_accepts_a_skip_only_where_the_flag_says_false(job: str) -> None:
    flag = GATED[job]
    # the flag says run, the job was skipped: lost
    assert run_ci(ON, {job: "skipped"}) != 0, job
    off = {**ON, flag: "false"}
    # the flag says skip, and the job (with the jobs of its flag) is skipped: fine
    assert run_ci(off) == 0, job
    # the flag says skip, and the job ran anyway: also wrong
    assert run_ci(off, {job: "success"}) != 0, job


@pytest.mark.parametrize("state", ["failure", "cancelled", "skipped"])
@pytest.mark.parametrize("job", ["team-guard", "gitleaks", "osv", "scope", "sweep-scope"])
def test_ci_fails_when_an_always_on_job_did_not_pass(job: str, state: str) -> None:
    assert run_ci(ON, {job: state}) != 0


@pytest.mark.parametrize("state", ["failure", "cancelled"])
@pytest.mark.parametrize("job", sorted(GATED))
def test_ci_fails_when_a_job_that_ran_failed_or_was_cancelled(job: str, state: str) -> None:
    assert run_ci(ON, {job: state}) != 0
    # even when the scope said to skip it: a result that is not skipped is not trusted
    assert run_ci({**ON, GATED[job]: "false"}, {job: state}) != 0


def test_ci_fails_on_a_scope_output_that_is_neither_true_nor_false() -> None:
    for flag in ci_scope.JOBS:
        assert run_ci({**ON, flag: ""}) != 0, flag


def test_ci_accepts_a_pull_request_that_skips_everything_it_may() -> None:
    assert run_ci(dict.fromkeys(ON, "false")) == 0


RECIPE_NAMES = (
    "Dockerfile",
    "Dockerfile.importer",
    "importer.dockerfile",
    "Containerfile",
    "Containerfile.gpu",
    "x.containerfile",
    "compose.yaml",
    "compose.yml",
    "compose.override.yaml",
    "compose.prod.yml",
    "docker-compose.yml",
    "docker-compose.override.yml",
    "COMPOSE.YAML",
    "README.md",
    "composer.json",
    "decompose.yaml.txt",
    "values.yaml",
)


@pytest.mark.parametrize("name", RECIPE_NAMES)
def test_every_recipe_the_licences_guard_reads_runs_licences(name: str) -> None:
    if check_cuda_separation._is_image_recipe(name):
        assert ci_scope.is_image_recipe(name), name
        assert "licences" in ci_scope.path_jobs(f"ml/gpu-env/{name}", ci_scope.workspace()), name


@pytest.mark.parametrize(
    "path",
    [
        "ml/gpu-env/uv.lock",
        "ml/gpu-env/pyproject.toml",
        "ml/pyproject.toml",
        "packages/schema/python/pyproject.toml",
        "pyproject.toml",
        "uv.lock",
    ],
)
def test_the_locks_are_checked_when_a_lock_or_what_it_is_made_from_changes(path: str) -> None:
    assert "py_static" in ci_scope.path_jobs(path, ci_scope.workspace())
    checks = [step.get("run", "") for step in JOBS["python-static"]["steps"]]
    assert sum("lock --check --project ml/gpu-env" in run for run in checks) == 1
