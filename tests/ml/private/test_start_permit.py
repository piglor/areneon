"""The owner's start permit: what it allows, and every way around it that must fail."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.training_teams import pool_key
from areneon_ml.private import start_permit as sp
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import guarded_run

from tests.ml.private.test_owner_session import session
from tests.ml.private.test_private_root import root

HERE = "01234567-89ab-cdef-0123-456789abcdef"
OTHER = "11234567-89ab-cdef-0123-456789abcdef"
NOW = 1_800_000_000
RAW: dict[str, Any] = {
    "format_id": "a-format",
    "seeds": {"run_key": "a-run"},
    "generation": {"excluded_abilities": []},
    "private_pool": {"data_class": "private", "share_permille": 60},
    "public_teams": {"path": ".tmp/public-teams", "share_permille": 240},
}
#: A machine of the kind the permit is for: no terminal, no agent.
MACHINE = session(flags=(False, False, False))


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The private run directory on the machine, with a stand-in training teams file."""
    boot = tmp_path / "boot_id"
    boot.write_text(f"{HERE}\n")
    write_declaration(tmp_path / "declarations")
    monkeypatch.setattr(sp, "PRODUCTION", tmp_path / "declarations")
    monkeypatch.setattr(sp, "REPO", tmp_path / "checkout")
    monkeypatch.setattr(sp, "this_machine", lambda: boot.read_text().strip())
    monkeypatch.setattr("time.time", lambda: NOW)
    made = root(tmp_path, name="run")
    made.parent.chmod(0o700)
    teams_file(made).parent.mkdir(mode=0o700)
    teams_file(made).write_text("stand-in")
    return made


def write_declaration(folder: Path, **change: Any) -> None:
    """The declaration of a production run with the key and the share of ``RAW``."""
    folder.mkdir(exist_ok=True)
    declared = {"run_key": "a-run", "teams": {"real_permille": 300}} | change
    (folder / "one.json").write_text(json.dumps(declared))


def teams_file(run_dir: Path) -> Path:
    return run_dir.parent / "training-teams" / f"{pool_key(RAW)}.json"


def permit_file(run_dir: Path) -> Path:
    return run_dir.parent / sp.NAME


def give(run_dir: Path, **change: Any) -> Path:
    """The permit in its place, with ``change`` made to it by hand."""
    path = permit_file(run_dir)
    path.write_text(json.dumps(sp.make(RAW, teams_file(run_dir), HERE, now=NOW) | change))
    path.chmod(0o600)
    return path


def start(
    run_dir: Path,
    raw: dict[str, Any] = RAW,
    who: OwnerSession = MACHINE,
    stop: int | None = None,
) -> str:
    try:
        sp.assert_owner_start(raw, run_dir, who, stop=stop)
    except OwnerSessionError as error:
        return str(error.code)
    return "ok"


def test_the_permit_stands_for_the_owners_terminal(run_dir: Path) -> None:
    assert start(run_dir) == "not_a_terminal"
    give(run_dir)
    assert start(run_dir) == "ok"
    assert guarded_run(RAW, run_dir, lambda: 7, session=MACHINE) == 7


def test_the_owners_own_terminal_needs_none(run_dir: Path) -> None:
    assert start(run_dir, who=session()) == "ok"


@pytest.mark.parametrize("name", ["CLAUDECODE", "AI_AGENT"])
@pytest.mark.parametrize("flags", [(True, True, True), (False, False, False)])
def test_an_agents_session_is_refused_with_a_good_permit(
    run_dir: Path, name: str, flags: tuple[bool, bool, bool]
) -> None:
    give(run_dir)
    assert start(run_dir, who=session(env={name: "1"}, flags=flags)) == "agent_session"


@pytest.mark.parametrize(
    "raw",
    [
        RAW | {"seeds": {"run_key": "b-run"}},
        RAW | {"games": 1},
        RAW | {"private_pool": RAW["private_pool"] | {"snapshot_hash": "0"}},
    ],
)
def test_another_run_or_config_is_refused(run_dir: Path, raw: dict[str, Any]) -> None:
    give(run_dir)
    assert start(run_dir, raw) == "other_run"


@pytest.mark.parametrize(
    "change",
    [{"run_key": "b-run"}, {"teams": "generated"}, {"teams": {"real_permille": 299}}],
)
def test_the_permit_is_for_a_declared_production_run_alone(
    run_dir: Path, tmp_path: Path, change: dict[str, Any]
) -> None:
    give(run_dir)
    write_declaration(tmp_path / "declarations", **change)
    assert start(run_dir) == "no_production"
    # Nor is one written. At home, in their own terminal, any run of theirs starts without it.
    with pytest.raises(ValueError, match="production run"):
        sp.make(RAW, teams_file(run_dir), HERE, now=NOW)
    assert start(run_dir, who=session()) == "ok"


@pytest.mark.parametrize(
    "found",
    [
        "private-data/snapshots/a/manifest.json",
        "private-data/teams/one.txt",
        "private-data/pool-salt",
        "private-data/work/shard-0.jsonl",
        "private-data/run/copy/teams.jsonl",
        "private-data/elsewhere/0.parquet",
        "checkout/.tmp/public-teams/a/manifest.json",
    ],
)
def test_beside_held_out_teams_nothing_starts_by_permit(
    run_dir: Path, tmp_path: Path, found: str
) -> None:
    give(run_dir)
    (tmp_path / "private-data/snapshots").mkdir()  # an empty one is no snapshot
    assert start(run_dir) == "ok"
    (tmp_path / found).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / found).write_text("x")
    assert start(run_dir) == "held_out_here"
    assert start(run_dir, who=session()) == "ok"


def test_another_or_no_teams_file_is_refused(run_dir: Path) -> None:
    give(run_dir)
    teams_file(run_dir).write_text("other teams")
    assert start(run_dir) == "other_teams"
    teams_file(run_dir).unlink()
    assert start(run_dir) == "other_teams"
    give_nothing = permit_file(run_dir)
    held = json.loads(give_nothing.read_text()) | {"training_teams_sha256": None}
    give_nothing.write_text(json.dumps(held))
    assert start(run_dir) == "other_teams"


def test_another_machine_or_a_restarted_one_is_refused(run_dir: Path) -> None:
    give(run_dir, machine=OTHER)
    assert start(run_dir) == "other_machine"


def test_the_permit_ends(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    give(run_dir)
    last = NOW + sp.MAX_HOURS * 3600
    for now, wanted in ((last - 1, "ok"), (last, "expired"), (NOW - 1, "expired")):
        monkeypatch.setattr("time.time", lambda now=now: now)
        assert start(run_dir) == wanted
    monkeypatch.setattr("time.time", lambda: NOW)
    give(run_dir, ends_unix=NOW + 365 * 24 * 3600)
    assert start(run_dir) == "expired"


def test_a_stop_is_accepted_by_its_number_only(run_dir: Path) -> None:
    give(run_dir)
    assert start(run_dir, stop=1) == "stop_not_named"
    give(run_dir, accepts_stop=1)
    assert start(run_dir, stop=1) == "ok"
    assert start(run_dir, stop=2) == "stop_not_named"
    give(run_dir, accepts_stop=True)
    assert start(run_dir, stop=1) == "unreadable"


@pytest.mark.parametrize(
    "change",
    [{"format": "start-permit/2"}, {"more": 1}, {"ends_unix": "9"}, {"ends_unix": True}],
)
def test_another_form_is_refused(run_dir: Path, change: dict[str, Any]) -> None:
    give(run_dir, **change)
    assert start(run_dir) == "unreadable"


@pytest.mark.parametrize("text", ["", "[]", "1", "{}", "\xff"])
def test_what_is_no_permit_is_refused(run_dir: Path, text: str) -> None:
    give(run_dir).write_bytes(text.encode("latin-1"))
    assert start(run_dir) == "unreadable"


def test_a_file_others_can_read_or_a_link_is_refused(run_dir: Path, tmp_path: Path) -> None:
    path = give(run_dir)
    path.chmod(0o640)
    assert start(run_dir) == "unreadable"
    path.chmod(0o600)
    shutil.move(path, tmp_path / "elsewhere")
    path.symlink_to(tmp_path / "elsewhere")
    assert start(run_dir) == "unreadable"


def test_a_file_of_another_user_is_refused(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    give(run_dir)
    monkeypatch.setattr(sp, "_me", lambda: os.getuid() + 1)
    assert start(run_dir) == "unreadable"


def test_the_run_directory_must_be_private(run_dir: Path) -> None:
    give(run_dir)
    run_dir.chmod(0o755)
    with pytest.raises(PrivateRootError):
        sp.assert_owner_start(RAW, run_dir, MACHINE)


def test_the_boot_id_is_the_machines(tmp_path: Path) -> None:
    (tmp_path / "boot").write_text(f"{HERE}\n")
    assert sp.this_machine(tmp_path / "boot") == HERE


# ---- the owner's command ----


def command(run_dir: Path, *more: str, raw: object = RAW, machine: str = HERE) -> list[str]:
    config = run_dir / "config.json"
    config.write_text(json.dumps(raw))
    return [
        "--config", str(config), "--teams", str(teams_file(run_dir)), "--machine", machine,
        "--out", str(permit_file(run_dir)), *more,
    ]  # fmt: skip


def test_the_command_writes_a_private_file_that_starts_the_run(
    run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert sp.main(command(run_dir, "--accept-stop", "2"), session=session()) == 0
    assert stat.S_IMODE(permit_file(run_dir).stat().st_mode) == 0o600
    assert "stand-in" not in permit_file(run_dir).read_text()
    assert start(run_dir, stop=2) == "ok"
    assert str(run_dir) not in capsys.readouterr().out
    # An older permit is not replaced unseen.
    assert sp.main(command(run_dir), session=session()) == 2


@pytest.mark.parametrize("who", [session(env={"CLAUDECODE": "1"}), MACHINE])
def test_only_the_owners_terminal_writes_one(run_dir: Path, who: OwnerSession) -> None:
    give(run_dir)  # a permit does not make a permit
    held = permit_file(run_dir).read_bytes()
    assert sp.main(command(run_dir), session=who) == 2
    assert permit_file(run_dir).read_bytes() == held


@pytest.mark.parametrize(
    ("more", "change", "words"),
    [
        (("--hours", "15"), {}, "--hours is from 1 to 14"),
        (("--hours", "0"), {}, "--hours is from 1 to 14"),
        (("--accept-stop", "0"), {}, "--accept-stop is a stop's number, from 1"),
        ((), {"machine": "my-machine"}, "--machine is the text"),
        ((), {"raw": {"private_pool": {}}}, "cannot be read"),
        ((), {"raw": []}, "cannot be read"),
        ((), {"raw": {k: v for k, v in RAW.items() if k != "private_pool"}}, "none of your own"),
    ],
)
def test_a_wrong_command_writes_nothing_and_quotes_no_path(
    run_dir: Path,
    capsys: pytest.CaptureFixture[str],
    more: tuple[str, ...],
    change: dict[str, Any],
    words: str,
) -> None:
    assert sp.main(command(run_dir, *more, **change), session=session()) == 2
    said = capsys.readouterr().err
    assert words in said
    assert str(run_dir) not in said
    assert not permit_file(run_dir).exists()
