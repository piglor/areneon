from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts import ci_scope

GRAPH = {
    "schema": set(),
    "bridge": {"schema"},
    "data": {"bridge", "schema"},
    "leaf": set(),
}


def pr(changed: list[str] | None, head_ref: str = "feature") -> dict[str, str]:
    return ci_scope.decide("pull_request", head_ref, changed, GRAPH)


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "merge_group", ""])
def test_everything_but_a_pull_request_runs_everything(event: str) -> None:
    result = ci_scope.decide(event, "main", ["README.md"], GRAPH)
    assert result["full"] == "true"
    assert result["ts"] == result["py"] == "true"


def test_merge_queue_pull_request_runs_everything() -> None:
    assert pr(["packages/leaf/src/a.ts"], "trunk-merge/pr-1/abc")["full"] == "true"


@pytest.mark.parametrize("changed", [None, []])
def test_unavailable_or_empty_changed_list_runs_everything(changed: list[str] | None) -> None:
    assert pr(changed)["full"] == "true"


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/ci.yml",
        "pnpm-lock.yaml",
        "uv.lock",
        "pyproject.toml",
        "vitest.config.ts",
        "packages/schema/contracts/v1/x.json",
        "vendor/pokemon-showdown",
        "fixtures/a.json",
        "ml/areneon_ml/x.py",
        "scripts/check.py",
        "docs/x.md",
        "config/x.json",
        "rules/x.json",
        "packages/leaf/package.json",
        "something/unknown.txt",
        "packages/nonexistent/src/a.ts",
    ],
)
def test_shared_or_unknown_paths_run_everything(path: str) -> None:
    result = pr(["packages/leaf/src/a.ts", path])
    assert result["full"] == "true", path


def test_affected_only_runs_the_package_and_its_dependents() -> None:
    result = pr(["packages/bridge/src/a.ts"])
    assert result["full"] == "false"
    assert result["ts_args"] == "packages/bridge/ packages/data/"
    assert result["ts_cov"] == (
        "packages/bridge/src/** packages/bridge/testing/** packages/bridge/web/**/*.cjs"
    )
    assert result["ts"] == "true"


def test_leaf_change_without_python_reads_skips_python() -> None:
    result = pr(["packages/leaf/test/a.test.ts"])
    assert (result["ts"], result["py"]) == ("true", "false")
    assert result["ts_args"] == "packages/leaf/"


def test_python_runs_when_a_read_package_or_a_test_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ci_scope, "PYTHON_READS", frozenset({"bridge"}))
    assert pr(["packages/bridge/src/a.ts"])["py"] == "true"
    assert pr(["packages/schema/src/a.ts"])["full"] == "true"
    # does not read it, yet a change of bridge's dependents is covered by affected = {bridge, data}.
    assert pr(["packages/data/src/a.ts"])["py"] == "false"
    result = pr(["tests/scripts/test_x.py"])
    assert (result["ts"], result["py"], result["full"]) == ("false", "true", "false")
    assert result["ts_args"] == ""


def test_inert_changes_run_nothing() -> None:
    result = pr(["README.md", ".github/ISSUE_TEMPLATE/bug.md"])
    assert (result["full"], result["ts"], result["py"]) == ("false", "false", "false")
    assert result["reason"] == "no test affected by this change"


def test_a_code_owners_change_runs_everything() -> None:
    # ninjask-pin.test.ts reads CODEOWNERS (the vendored engine stays owned): not inert.
    assert pr([".github/CODEOWNERS"])["full"] == "true"


def test_real_workspace_graph_has_the_known_edges() -> None:
    graph = ci_scope.workspace()
    assert "showdown-bridge" in graph["team-dataset"]
    affected = ci_scope.dependents({"showdown-bridge"}, graph)
    assert {"team-dataset", "bot-client", "local-server"} <= affected
    assert "public-state" not in affected


def test_python_reads_matches_the_packages_the_python_tests_name() -> None:
    graph = ci_scope.workspace()
    named: set[str] = set()
    for base in ("tests", "scripts", "ml"):
        for path in (ci_scope.ROOT / base).rglob("*.py"):
            if path.name in {
                "ci_scope.py",
                "test_ci_scope.py",
                "test_ci_job_scope.py",
                "test_native_sweep_scope.py",
            }:
                continue
            named |= set(re.findall(r"packages/([a-z][a-z-]*)", path.read_text(errors="replace")))
    named &= set(graph)
    assert named <= ci_scope.PYTHON_READS, named - ci_scope.PYTHON_READS


def test_changed_files_needs_both_shas() -> None:
    assert ci_scope.changed_files("", "x") is None
    assert ci_scope.changed_files("deadbeef", "deadbeef2") is None
    assert ci_scope.changed_files("HEAD", "HEAD") == []


def test_main_writes_outputs_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("BASE_SHA", "")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert ci_scope.main() == 0
    assert "full=true" in out.read_text()
    assert "changed-file list unavailable" in capsys.readouterr().out
    monkeypatch.setattr(ci_scope, "workspace", lambda: 1 / 0)
    assert ci_scope.main() == 0
    assert "scope could not be decided" in out.read_text()


WORKFLOW = (ci_scope.ROOT / ".github" / "workflows" / "ci.yml").read_text()


def test_the_scope_script_runs_isolated() -> None:
    # -I: a file a pull request adds to scripts/ (json.py) cannot shadow the standard library.
    assert "python3 -I scripts/ci_scope.py" in WORKFLOW
    assert "python3 scripts/ci_scope.py" not in WORKFLOW.replace(
        "python3 -I scripts/ci_scope.py", ""
    )


def test_the_aggregate_job_fails_closed_on_an_unexpected_scope_value() -> None:
    assert "true) test" in WORKFLOW
    assert "false) test" in WORKFLOW
    assert "neither true nor false" in WORKFLOW


def test_scope_files_have_code_owners() -> None:
    owners = (ci_scope.ROOT / ".github" / "CODEOWNERS").read_text()
    assert "/scripts/ci_*" in owners
    assert "/scripts/ci_vitest_weights.json" in owners


def test_replay_view_coverage_includes_its_web_scripts() -> None:
    result = pr(["packages/leaf/src/a.ts"])
    assert "packages/leaf/web/**/*.cjs" in result["ts_cov"].split()


def test_a_relative_source_import_is_a_dependency(tmp_path: Path) -> None:
    for name in ("lib", "user", "other"):
        (tmp_path / "packages" / name / "test").mkdir(parents=True)
        (tmp_path / "packages" / name / "package.json").write_text(
            json.dumps({"name": f"@areneon/{name}"})
        )
    (tmp_path / "packages/user/test/a.test.ts").write_text(
        'import { x } from "../../lib/src/x.ts";\n'
    )
    graph = ci_scope.workspace(tmp_path)
    assert graph["user"] == {"lib"}
    assert graph["other"] == set()
    assert ci_scope.dependents({"lib"}, graph) == {"lib", "user"}
    result = ci_scope.decide("pull_request", "x", ["packages/lib/src/x.ts"], graph)
    assert result["ts_args"] == "packages/lib/ packages/user/"


def test_real_opponent_model_tests_count_as_dependents_of_the_bridge() -> None:
    graph = ci_scope.workspace()
    assert "opponent-model" in ci_scope.dependents({"showdown-bridge"}, graph)


# A push run whose commit is no longer the head of main is superseded (#1702): its commit was
# tested by the merge queue and the run on main's latest commit covers the rest.
HEAD_A = "a" * 40
HEAD_B = "b" * 40


def test_main_head_reads_the_ls_remote_line() -> None:
    assert ci_scope.main_head(f"{HEAD_A}\trefs/heads/main\n") == HEAD_A
    assert ci_scope.main_head("") == ""
    assert ci_scope.main_head("garbage\n") == ""
    assert ci_scope.main_head(f"{HEAD_A}\trefs/heads/other\n") == ""


@pytest.mark.parametrize(
    ("event", "sha", "head", "expected"),
    [
        ("push", HEAD_A, HEAD_B, True),
        ("push", HEAD_A, HEAD_A, False),
        ("push", HEAD_A, "", False),  # ls-remote failed: fail closed, run everything
        ("pull_request", HEAD_A, HEAD_B, False),
        ("merge_group", HEAD_A, HEAD_B, False),
        ("workflow_dispatch", HEAD_A, HEAD_B, False),
    ],
)
def test_only_a_push_behind_main_is_superseded(
    event: str, sha: str, head: str, expected: bool
) -> None:
    assert ci_scope.is_superseded(event, sha, head) is expected


def test_a_superseded_run_turns_every_flag_off() -> None:
    result = ci_scope.decide("push", "main", None, GRAPH, superseded=True)
    assert result["superseded"] == "true"
    assert result["full"] == "false"
    flags = {k: v for k, v in result.items() if k not in {"ts_args", "ts_cov", "reason"}}
    assert {v for k, v in flags.items() if k != "superseded"} == {"false"}
    assert "superseded" in result["reason"]


def test_every_other_run_is_not_superseded() -> None:
    assert ci_scope.decide("push", "main", None, GRAPH)["superseded"] == "false"
    assert pr(["README.md"])["superseded"] == "false"


def test_main_decides_superseded_from_the_ls_remote_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    monkeypatch.setenv("EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_SHA", HEAD_A)
    monkeypatch.setenv("MAIN_LS_REMOTE", f"{HEAD_B}\trefs/heads/main")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(ci_scope, "workspace", lambda: GRAPH)
    assert ci_scope.main() == 0
    assert "superseded=true" in out.read_text()
    out.write_text("")
    monkeypatch.setenv("MAIN_LS_REMOTE", f"{HEAD_A}\trefs/heads/main")
    assert ci_scope.main() == 0
    assert "superseded=false" in out.read_text()


def test_push_runs_on_main_have_a_group_per_commit() -> None:
    assert (
        "ci-${{ github.ref }}${{ github.event_name == 'push' && format('-{0}', github.sha) || '' }}"
        in WORKFLOW
    )
    assert "git ls-remote origin refs/heads/main" in WORKFLOW


def test_every_job_the_aggregate_needs_skips_when_superseded() -> None:
    assert "outputs.superseded" in WORKFLOW
    for job in ("team-guard", "gitleaks", "osv"):
        block = WORKFLOW.split(f"\n  {job}:\n", 1)[1].split("\n\n", 1)[0]
        assert "needs: scope" in block, job
        assert "needs.scope.outputs.superseded != 'true'" in block, job
