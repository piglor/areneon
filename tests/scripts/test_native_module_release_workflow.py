"""The native-module-release workflow: a Release of the module of the commit it is dispatched on.

It takes the module a successful `native-module.yml` run built for exactly this commit (never builds one from a
caller's ref), packs it with `scripts/native_module_release.py`, and only the last job holds a write token.
"""

# ruff: noqa: E501
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from tests.scripts.test_workflow_cache_scope import cache_scope_violations, steps_of, uses_of

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github/workflows/native-module-release.yml"


def doc() -> dict[str, Any]:
    loaded = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def trigger() -> dict[str, Any]:
    raw: dict[Any, Any] = doc()
    value = raw.get("on", raw.get(True))
    assert isinstance(value, dict)
    return value


def job(name: str) -> dict[str, Any]:
    found = doc()["jobs"][name]
    assert isinstance(found, dict)
    return found


def test_it_is_dispatched_by_hand_with_one_dry_run_switch_and_no_ref() -> None:
    assert set(trigger()) == {"workflow_dispatch"}
    inputs = trigger()["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"dry_run"}
    assert inputs["dry_run"]["type"] == "boolean"
    assert inputs["dry_run"]["default"] is False
    assert "inputs.ref" not in PATH.read_text()


def test_only_the_publish_job_can_write() -> None:
    assert doc()["permissions"] == {"contents": "read"}
    assert set(doc()["jobs"]) == {"package", "publish"}
    assert job("package")["permissions"] == {"contents": "read", "actions": "read"}
    assert job("publish")["permissions"] == {"contents": "write"}
    assert job("publish")["needs"] == "package"


def test_the_package_job_checks_out_only_its_own_commit_and_saves_no_cache() -> None:
    steps = job("package")["steps"]
    checkouts = [s for s in steps if uses_of(s).startswith("actions/checkout@")]
    assert len(checkouts) == 1
    assert checkouts[0]["with"] == {"persist-credentials": False}
    assert cache_scope_violations(doc(), guarded=False) == []


def test_the_publish_job_runs_no_repository_code() -> None:
    steps = job("publish")["steps"]
    assert not [s for s in steps if uses_of(s).startswith("actions/checkout@")]
    assert not [s for s in steps if "python" in str(s.get("run") or "")]


def test_every_action_is_pinned_by_sha_and_no_input_is_inlined_into_a_script() -> None:
    for step in steps_of(doc()):
        target = str(step.get("uses") or "")
        if target:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", target), target
        assert "${{ inputs." not in str(step.get("run") or "")


def test_the_dry_run_switch_skips_only_the_release() -> None:
    assert job("publish")["if"] == "${{ !inputs.dry_run }}"
    assert "if" not in job("package")


def test_the_package_job_takes_a_run_of_this_commit_by_its_title_and_verifies_it() -> None:
    text = "\n".join(str(s.get("run") or "") for s in job("package")["steps"])
    assert "gh run list" in text
    assert "--workflow native-module.yml" in text
    assert "--event workflow_dispatch" in text
    assert 'headSha == \\"$GITHUB_SHA\\"' in text or 'headSha == "$GITHUB_SHA"' in text
    assert "native module @ $GITHUB_SHA" in text
    assert "scripts/native_module_release.py pack" in text
    assert "python3 -I" in text
    # no run for this commit: the message says what to dispatch first
    assert "dispatch native-module.yml on this ref first" in text


def test_the_release_is_named_for_the_commit_and_never_overwrites_one() -> None:
    steps = job("publish")["steps"]
    text = "\n".join(str(s.get("run") or "") for s in steps)
    assert "gh release create" in text
    assert '--target "$GITHUB_SHA"' in text
    assert "native-module-${GITHUB_SHA:0:12}" in text
    assert "--clobber" not in text
    assert "--latest=false" in text, "the repository's latest release is the rules channel's"
    assert "gh release view" in text
    env = {k: v for s in steps for k, v in (s.get("env") or {}).items()}
    assert env["GH_TOKEN"] == "${{ github.token }}"
    # the assets are the packed files and the notes say how to fetch them without a token
    assert "native-module-release/" in text or "release/" in text


def test_the_dry_run_keeps_the_packed_files_as_an_artifact() -> None:
    uploads = [
        s for s in job("package")["steps"] if uses_of(s).startswith("actions/upload-artifact@")
    ]
    assert len(uploads) == 1
    assert uploads[0]["with"]["if-no-files-found"] == "error"
    downloads = [
        s for s in job("publish")["steps"] if uses_of(s).startswith("actions/download-artifact@")
    ]
    assert len(downloads) == 1
    assert downloads[0]["with"]["name"] == uploads[0]["with"]["name"]


@pytest.mark.parametrize("name", ["package", "publish"])
def test_every_job_has_a_timeout(name: str) -> None:
    assert 0 < job(name)["timeout-minutes"] <= 30
