"""scripts/compare_engines.py: who may start it, what it keeps, and that it repeats no team."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.private import engine_comparison

from scripts import compare_engines as ce
from tests.ml.loop.test_run_limits_real_teams import GOOD, RAW
from tests.ml.private import test_start_permit as permit
from tests.ml.private.test_owner_session import session

run_dir = permit.run_dir
CANARY = "Secretnickname @ Choice Scarf"


@pytest.fixture(autouse=True)
def mask() -> Iterator[None]:
    before = os.umask(0o022)
    yield
    os.umask(before)


@pytest.fixture
def root(run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout whose Node is a stand-in, with the owner's permit."""
    monkeypatch.setattr(permit, "RAW", RAW)
    permit.teams_file(run_dir).write_text("stand-in")
    permit.give(run_dir)
    made = tmp_path / "checkout"
    (made / ".tmp/run-host").mkdir(parents=True)
    script = made / ce.SCRIPT_GLOB.replace("*", "stand-in")
    script.parent.mkdir(parents=True)
    script.touch()
    host = {"node_bin": str(made), "native": {"ledger_hash": "e" * 64}}
    (made / ".tmp/run-host/installed.json").write_text(json.dumps(host))
    (run_dir / "config.json").write_text(json.dumps(RAW))
    monkeypatch.setattr(ce, "commit_of", lambda _: "c" * 40)
    return made


def node(root: Path, code: int, out: object, err: str = "") -> None:
    (root / "out").write_text(json.dumps(out))
    (root / "err").write_text(err)
    path = root / "node"
    path.write_text(
        f'#!/bin/sh\necho "$@" > {root}/words\ncat {root}/out\ncat {root}/err >&2\nexit {code}\n'
    )
    path.chmod(0o755)


def compare(root: Path, run_dir: Path, who: Any = permit.MACHINE, *more: str) -> int:
    words = ["--config", str(run_dir / "config.json"), "--processes", "3", *more]
    return ce.main(words, root=root, session=who)


@pytest.mark.parametrize(("code", "differing"), [(0, 0), (1, 2)])
def test_the_numbers_are_kept_for_the_start(
    root: Path, run_dir: Path, capsys: pytest.CaptureFixture[str], code: int, differing: int
) -> None:
    report = GOOD | {"differing_battles": differing, "first_differences": [{"where": CANARY}]}
    node(root, code, report, CANARY)
    assert compare(root, run_dir) == code
    said = capsys.readouterr()
    assert json.loads(said.out)["differing_battles"] == differing
    file = run_dir / engine_comparison.FILE
    assert "Secret" not in said.out + said.err + file.read_text()
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    teams = json.loads(permit.permit_file(run_dir).read_text())["training_teams_sha256"]
    of = engine_comparison.facts(RAW, teams, "c" * 40, "e" * 64)
    assert engine_comparison.passed(run_dir, of) == (code == 0)
    assert "--battles 10000 --processes 3" in (root / "words").read_text()


@pytest.mark.parametrize(
    ("err", "said"),
    [
        (f"{CANARY}\ncompare-engines: the native module is not clean\n", "module is not clean"),
        (CANARY, "did not end by itself"),
    ],
)
def test_a_comparison_that_failed_keeps_nothing_and_quotes_nothing(
    root: Path, run_dir: Path, capsys: pytest.CaptureFixture[str], err: str, said: str
) -> None:
    node(root, 2, {}, err)
    assert compare(root, run_dir) == 2
    words = capsys.readouterr().err
    assert said in words
    assert "Secret" not in words
    assert not (run_dir / engine_comparison.FILE).exists()


def test_an_agent_and_a_start_without_a_permit_are_refused(root: Path, run_dir: Path) -> None:
    node(root, 0, GOOD)
    assert compare(root, run_dir, session(env={"CLAUDECODE": "1"})) == 2
    permit.permit_file(run_dir).unlink()
    assert compare(root, run_dir) == 2
    assert not (root / "words").exists()


def test_it_is_for_such_a_run_and_a_machine_with_the_engine(
    root: Path, run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / ".tmp/run-host/installed.json").write_text('{"node_bin": "/n", "native": null}')
    assert compare(root, run_dir) == 2
    assert "without the native engine" in capsys.readouterr().err
    (run_dir / "config.json").write_text("{}")
    assert compare(root, run_dir) == 2
    assert "none of the owner's teams" in capsys.readouterr().err


def test_the_commit_is_the_checkouts() -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ce.ROOT, capture_output=True, text=True, check=True
    )
    assert ce.commit_of(ce.ROOT) == head.stdout.strip()


def test_the_script_is_there_once(
    root: Path, run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ce.script_of(ce.ROOT).is_file()
    node(root, 0, GOOD)
    other = root / ce.SCRIPT_GLOB.replace("*", "another")
    other.parent.mkdir(parents=True)
    other.touch()
    assert compare(root, run_dir) == 2
    assert "script once" in capsys.readouterr().err
    assert not (root / "words").exists()
