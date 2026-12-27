"""Every notebook pins a commit that is on main.

A pull request is squashed when it merges, so a commit of its branch never reaches main: it can be
fetched only until the branch and the pull request's own ref are gone, and it is not the code that
was merged. A notebook is therefore pinned after the merge, to a commit of main.

This needs main's history, which a shallow checkout does not have. The python-static job of CI
fetches it and sets ``NOTEBOOK_PINS_REQUIRED=1``, under which a missing history is a failure; the
sharded test jobs skip these tests."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted(p.name for p in (ROOT / "notebooks").glob("*.ipynb"))
MAIN = "origin/main"
#: Notebooks that still pin a commit of their pull request's branch. Take a name out when its
#: notebook is pinned again; add none.
NOT_YET_ON_MAIN = {"preview-labels.ipynb", "preview-practice.ipynb"}


def git(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def pin_of(text: str) -> str:
    found = re.findall(r'\bCOMMIT = \\?"([0-9a-f]{40})\\?"', text)
    assert len(found) == 1, "a notebook names its commit once, in full"
    return str(found[0])


def history_problem(cwd: Path = ROOT) -> str | None:
    """Why main's history cannot be asked here, or None."""
    if git("rev-parse", "--verify", "-q", MAIN, cwd=cwd).returncode != 0:
        return f"{MAIN} is not fetched"
    if git("rev-parse", "--is-shallow-repository", cwd=cwd).stdout.strip() != "false":
        return "the checkout is shallow"
    return None


def on_main(commit: str, cwd: Path = ROOT) -> bool:
    return git("merge-base", "--is-ancestor", commit, MAIN, cwd=cwd).returncode == 0


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_the_notebook_pins_a_commit_of_main(name: str) -> None:
    problem = history_problem()
    if problem is not None:
        if os.environ.get("NOTEBOOK_PINS_REQUIRED") == "1":
            pytest.fail(f"the pins cannot be checked: {problem}")
        pytest.skip(f"{problem}: the python-static job of CI checks the pins")
    pin = pin_of((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    if name in NOT_YET_ON_MAIN and not on_main(pin):
        pytest.xfail("still pins a commit of its pull request's branch")
    assert on_main(pin), "the pinned commit is not on main: pin a commit of main after the merge"


def test_a_commit_of_a_squashed_branch_is_not_on_main(tmp_path: Path) -> None:
    def run(*args: str) -> str:
        name = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        done = git(*name, *args, cwd=tmp_path)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    run("init", "-q")
    assert history_problem(tmp_path) == "origin/main is not fetched"
    run("commit", "-q", "--allow-empty", "-m", "merged")
    merged = run("rev-parse", "HEAD")
    run("update-ref", "refs/remotes/origin/main", merged)
    run("commit", "-q", "--allow-empty", "-m", "of the branch")
    assert history_problem(tmp_path) is None
    assert on_main(merged, tmp_path)
    assert not on_main(run("rev-parse", "HEAD"), tmp_path)
    assert not on_main("0" * 40, tmp_path), "nor is a commit nobody has"


def test_a_pin_is_one_full_commit() -> None:
    assert pin_of('"COMMIT = \\"' + "a" * 40 + '\\"\\n"') == "a" * 40
    for text in ("", 'COMMIT = "abc"', 'COMMIT = "main"'):
        with pytest.raises(AssertionError, match="names its commit once"):
            pin_of(text)
