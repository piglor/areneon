"""Which native observation sweeps a CI run needs (ADR-033 section 3, #1591)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from scripts import native_sweep_scope as scope

ROOT = scope.ROOT


def test_the_release_set_is_the_commit_set_of_the_identity_code() -> None:
    source = (ROOT / "crates/areneon-observe/src/identity.rs").read_text(encoding="utf-8")
    block = re.search(r"pub const COMMIT_SET: \[&str; \d+\] = \[(.*?)\];", source, re.S)
    assert block is not None
    declared = set(re.findall(r'"([^"]+)"', block.group(1)))
    assert declared == set(scope.COMMIT_PREFIXES) | scope.COMMIT_FILES
    assert (ROOT / scope.CORPUS_FILE).is_file()
    assert (ROOT / scope.REGRESSIONS).is_dir()


@pytest.mark.parametrize(
    ("changed", "light", "heavy"),
    [
        (
            ["docs/architecture/native-observation.md", "README.md", "crates/x/README.md"],
            "false",
            "false",
        ),
        (["docs/a.md", "scripts/ci_scope.py"], "true", "false"),
        (["packages/schema/x.json"], "true", "false"),
        (["Makefile"], "true", "false"),
        (["crates/areneon-loop/src/lib.rs"], "true", "false"),
        (["crates/areneon-observe/src/cli.rs"], "true", "true"),
        (["crates/areneon-observe-core/src/lib.rs"], "true", "true"),
        (["Cargo.lock"], "true", "true"),
        (["rust-toolchain.toml"], "true", "true"),
        (["Cargo.toml"], "true", "true"),
        (["config/native-observation/bit-equality.json"], "true", "true"),
        (["fixtures/native-observation/regressions/" + "a" * 32 + ".json"], "true", "true"),
        (["fixtures/native-observation/regressions/README.md"], "false", "false"),
        (["config/native-observation/other.json"], "true", "false"),
    ],
)
def test_light_unless_documentation_and_heavy_when_the_pull_request_is_a_release(
    changed: list[str], light: str, heavy: str
) -> None:
    decision = scope.decide("pull_request", changed)
    assert (decision["light"], decision["heavy"]) == (light, heavy)
    assert decision["reason"]


def test_what_it_cannot_decide_it_runs() -> None:
    unknown: list[list[str] | None] = [None, []]
    for changed in unknown:
        assert scope.decide("pull_request", changed)["heavy"] == "true"
        assert scope.decide("pull_request", changed)["light"] == "true"


@pytest.mark.parametrize("event", ["push", "merge_group", "workflow_dispatch", ""])
def test_any_other_event_runs_the_light_sweep_only(event: str) -> None:
    assert scope.decide(event, ["docs/a.md"]) == scope.decide(event, None)
    assert (scope.decide(event, None)["light"], scope.decide(event, None)["heavy"]) == (
        "true",
        "false",
    )


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_the_changed_files_are_the_diff_of_the_pull_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "a@b.c")
    git(tmp_path, "config", "user.name", "n")
    (tmp_path / "a.txt").write_text("1")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-q", "-m", "one")
    base = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "b.md").write_text("2")
    git(tmp_path, "add", "b.md")
    git(tmp_path, "commit", "-q", "-m", "two")
    head = git(tmp_path, "rev-parse", "HEAD")
    monkeypatch.setattr(scope, "ROOT", tmp_path)
    assert scope.changed_files(base, head) == ["b.md"]
    assert scope.changed_files("", head) is None
    assert scope.changed_files("0" * 40, head) is None


def test_main_writes_the_outputs_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setattr(scope, "changed_files", lambda base, head: ["docs/a.md"])
    assert scope.main() == 0
    assert "light=false" in output.read_text(encoding="utf-8")
    assert "heavy=false" in capsys.readouterr().out

    def broken(base: str, head: str) -> list[str]:
        raise OSError("no git")

    monkeypatch.setattr(scope, "changed_files", broken)
    assert scope.main() == 0
    assert "heavy=true" in capsys.readouterr().out
    monkeypatch.delenv("GITHUB_OUTPUT")
    monkeypatch.setenv("EVENT_NAME", "push")
    assert scope.main() == 0
    assert "light=true" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("changed", "light"),
    [
        (["db/migrations/a.sql"], "false"),
        (["tests/ml/test_a.py", "evaluation/a.json"], "false"),
        (["packages/bot-client/src/a.ts", "README.md"], "false"),
        (["packages/rules-store/test/a.test.ts"], "false"),
        (["packages/rules-store/package.json"], "true"),
        (["packages/showdown-bridge/src/a.ts"], "true"),
        (["packages/a-new-package/src/a.ts"], "true"),
        (["packages/bot-client/src/a.ts", "crates/areneon-observe/src/lib.rs"], "true"),
        (["config/x.json"], "true"),
        (["ml/areneon_ml/x.py"], "true"),
    ],
)
def test_the_light_sweep_skips_only_what_it_cannot_read(changed: list[str], light: str) -> None:
    assert scope.decide("pull_request", changed)["light"] == light


def test_a_merge_queue_test_pull_request_runs_the_light_sweep_and_a_release_the_heavy() -> None:
    queue = "trunk-merge/pr-1/abc"
    decision = scope.decide("pull_request", ["docs/a.md"], queue)
    assert (decision["light"], decision["heavy"]) == ("true", "false")
    assert scope.decide("pull_request", ["docs/a.md"], "feature")["light"] == "false"
    assert scope.decide("pull_request", ["Cargo.lock"], queue)["heavy"] == "true"
    assert scope.decide("pull_request", None, queue)["heavy"] == "true"
