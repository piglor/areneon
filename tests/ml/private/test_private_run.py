"""The start of a run on the owner's own teams: who, where, and what an error may say."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import __main__ as module
from areneon_ml.loop.__main__ import EXIT_FAULT, EXIT_PLAY, EXIT_REFUSED, main
from areneon_ml.loop.play import PlayError
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import ERROR_FILE, PrivateRunError, guarded_run, play_script
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from tests.ml.model.support import SAMPLES
from tests.ml.private.test_private_root import root

REPO = Path(__file__).resolve().parents[3]
OWNERS = {"private_pool": {"data_class": "private"}}
#: What a team line in an error looks like; it must never reach the terminal.
CANARY = "Secretnickname @ Choice Scarf"


def owner() -> OwnerSession:
    return OwnerSession(env={}, is_terminal=lambda: (True, True, True), open_terminal=lambda: None)


def test_a_run_without_the_owners_teams_is_not_touched(tmp_path: Path) -> None:
    before = tempfile.gettempdir()
    assert guarded_run({}, tmp_path / "not-there", tempfile.gettempdir) == before


@pytest.mark.parametrize("name", ["CLAUDECODE", "AI_AGENT"])
def test_an_agent_session_never_gets_as_far_as_the_run(tmp_path: Path, name: str) -> None:
    session = OwnerSession(
        env={name: "1"}, is_terminal=lambda: (True, True, True), open_terminal=lambda: None
    )
    with pytest.raises(OwnerSessionError):
        guarded_run(OWNERS, root(tmp_path), lambda: pytest.fail("reached"), session=session)


def test_the_run_directory_must_be_a_private_one(tmp_path: Path) -> None:
    for place in (tmp_path / "not-there", root(tmp_path, 0o750)):
        with pytest.raises(PrivateRootError):
            guarded_run(OWNERS, place, lambda: pytest.fail("reached"), session=owner())


def test_a_relative_run_directory_is_taken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = root(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert guarded_run(OWNERS, run_dir.relative_to(tmp_path), lambda: 1, session=owner()) == 1


def test_scratch_files_stay_below_private_data_and_the_process_is_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = root(tmp_path)
    scratch = str(tmp_path / "private-data" / "tmp")

    def body() -> tuple[str, str | None]:
        (run_dir / "file").write_text("x")
        return tempfile.gettempdir(), os.environ.get("TMPDIR")

    mask = os.umask(0o022)
    try:
        for tmpdir in (None, "/somewhere"):
            if tmpdir is None:
                monkeypatch.delenv("TMPDIR", raising=False)
            else:
                monkeypatch.setenv("TMPDIR", tmpdir)
            assert guarded_run(OWNERS, run_dir, body, session=owner()) == (scratch, scratch)
            assert os.environ.get("TMPDIR") == tmpdir
            assert tempfile.gettempdir() != scratch
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(mask)
    assert stat.S_IMODE((run_dir / "file").stat().st_mode) == 0o600
    assert stat.S_IMODE(Path(scratch).stat().st_mode) == 0o700


def test_the_words_of_an_error_go_to_the_run_directory_only(tmp_path: Path) -> None:
    run_dir = root(tmp_path)

    def fail(word: str) -> None:
        raise ValueError(f"{CANARY} {word}")

    for body in (lambda: fail("first"), lambda: fail("second")):
        with pytest.raises(PrivateRunError) as caught:
            guarded_run(OWNERS, run_dir, body, session=owner())
        assert CANARY not in str(caught.value)
        assert caught.value.__suppress_context__
    kept = run_dir / ERROR_FILE
    assert f"{CANARY} second" in kept.read_text()
    assert f"{CANARY} first" not in kept.read_text()
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600


def _command(tmp_path: Path, run_dir: Path) -> list[str]:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(OWNERS))
    return [
        "run", "--config", str(config), "--run-dir", str(run_dir),
        "--engine-data", str(tmp_path / "engine-data.json"), "--generations", "1",
    ]  # fmt: skip


def test_the_command_refuses_an_agent_before_it_reads_more_than_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setattr(module, "_train", lambda *_: pytest.fail("reached"))
    assert main(_command(tmp_path, root(tmp_path))) == EXIT_REFUSED
    assert "agent" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "code"), [(PlayError(CANARY), EXIT_PLAY), (KeyError(CANARY), EXIT_FAULT)]
)
def test_the_command_shows_fixed_words_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    code: int,
) -> None:
    def train(*_: object) -> dict[str, object]:
        raise error

    monkeypatch.setattr("areneon_ml.private.private_run.assert_owner_start", lambda *_, **__: None)
    monkeypatch.setattr(module, "_train", train)
    assert main(_command(tmp_path, root(tmp_path))) == code
    shown = capsys.readouterr()
    assert CANARY not in shown.err + shown.out
    assert ERROR_FILE in shown.err


def test_the_driver_starts_the_owners_loop_script_for_such_a_run_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = json.loads((SAMPLES / "training-run-config/valid/public-teams.json").read_text())
    raw |= {"format_id": ACTIVE_FORMAT, "lineage_id": "private-x"}
    named = {"data_class": "private", "snapshot_hash": "a" * 64, "pool_commitment": "b" * 64}
    seen: list[str] = []

    def node(**kwargs: Any) -> None:
        seen.append(kwargs["play_script"])
        raise PlayError("started")

    monkeypatch.setattr("areneon_ml.private.private_run.assert_owner_start", lambda *_, **__: None)
    monkeypatch.setattr(module, "NodePlayer", node)
    config = tmp_path / "config.json"
    for private in ({}, {"private_pool": named | {"share_permille": 100}}):
        config.write_text(json.dumps(raw | private))
        args = _command(tmp_path, root(tmp_path, name=f"out{len(seen)}"))
        args[args.index("--engine-data") + 1] = str(engine_data_path(ACTIVE_FORMAT))
        config.write_text(json.dumps(raw | private))
        assert main(args) == EXIT_PLAY
    assert seen == ["packages/team-dataset/scripts/play-generation.ts", play_script(REPO)]


def test_the_loop_script_of_such_a_run_is_there() -> None:
    assert (REPO / play_script(REPO)).is_file()
