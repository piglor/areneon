"""scripts/continue_run.py: one command for a new machine, a restarted one and the first one."""

from __future__ import annotations

import getpass
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from scripts import continue_run as cr
from scripts import run_status, start_run

KEY = "a-run"
MARKER = "do-not-print-me"
#: A sample credential file; nothing in it is real.
EXAMPLE_FILE = f"""AWS_ACCESS_KEY_ID='id'
AWS_SECRET_ACCESS_KEY='{MARKER}'
AWS_ENDPOINT_URL='https://a.b'
AWS_DEFAULT_REGION='auto'
"""
BUCKETS = ["--inputs-bucket", "in", "--results-bucket", "out"]
ARGS = ["--run-key", KEY, "--manifest-hash", "f" * 64, *BUCKETS]


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class Machine:
    """A set-up machine whose commands are recorded, and leave behind what the real ones do."""

    def __init__(self, tmp: Path, stored: int = 0) -> None:
        self.root, self.home, self.stored = tmp / "areneon", tmp / "home", stored
        self.ran: list[list[str]] = []
        self.fails: str | None = None
        self.start: dict[str, Any] = {
            "format": "run-start/1",
            "generations": 40,
            "options": ["--native-play", "a-card"],
        }
        write(self.root / ".tmp/run-host/installed.json", json.dumps({"node_bin": "/n"}))
        for which in ("inputs", "results"):
            secret = write(self.home / f"{which}-{KEY}.env", EXAMPLE_FILE)
            secret.chmod(0o600)

    @property
    def inputs(self) -> Path:
        return self.root / ".tmp/inputs" / KEY

    @property
    def run_dir(self) -> Path:
        return self.root / ".tmp/runs" / KEY

    def commit(self, *generations: int) -> None:
        for g in generations:
            (self.run_dir / f"generations/g{g:06d}").mkdir(parents=True)

    def run(self, argv: Sequence[str]) -> str:
        words = list(argv)
        self.ran.append(words)
        if self.fails is not None and self.fails in words:
            raise cr.Failed
        if "fetch" in words:
            write(self.inputs / "run-config.json", "{}")
            write(self.inputs / "start/options.json", json.dumps(self.start))
            write(self.inputs / "start/limits.json", "{}")
        if "pull" in words:
            self.commit(*range(self.stored))
        return f'{{"generations":{self.stored},"delete_denied":true}}\n' if "check" in words else ""

    def go(self, *more: str) -> int:
        return cr.main([*ARGS, *more], root=self.root, home=self.home, run=self.run)

    def did(self) -> list[str]:
        """The steps by one word each."""
        names = ("fetch", "check", "claim", "pull", "--check-only", "enable-linger", "restart")
        return [name for words in self.ran for name in names if name in words]


def test_the_first_machine_a_new_one_and_a_restarted_one_take_the_same_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = Machine(tmp_path / "first")
    assert first.go() == 0
    assert first.did() == [
        "fetch",
        "check",
        "claim",
        "check",
        "--check-only",
        "enable-linger",
        "restart",
    ]
    assert ["loginctl", "enable-linger", getpass.getuser()] in first.ran  # works without a session

    new = Machine(tmp_path / "new", stored=3)
    assert new.go() == 0
    assert new.did() == [
        "fetch",
        "check",
        "claim",
        "check",
        "pull",
        "--check-only",
        "enable-linger",
        "restart",
    ]
    pull = next(words for words in new.ran if "pull" in words)
    assert pull[pull.index("--out") + 1] == str(new.run_dir)
    assert "--to-go-on" in pull

    new.ran.clear()
    new.commit(3)  # one more, not stored yet
    assert new.go() == 0
    assert new.did() == ["check", "claim", "--check-only", "enable-linger", "restart"]
    assert "with 4 generations (3 of them in the bucket)" in capsys.readouterr().err


def test_the_two_commands_are_those_that_were_published(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = Machine(tmp_path)
    teams = ["--evaluation-dataset", "teams/a", "--evaluation-dataset", "/teams/b"]
    assert machine.go("--no-service", "--generations", "12", *teams) == 0
    assert machine.did() == ["fetch", "check", "claim", "check", "--check-only"]
    said = capsys.readouterr()
    made = json.loads(said.out)
    assert made["run"][1:3] == ["-m", "scripts.start_run"]
    assert made["run"][-4:] == ["--generations", "12", "--native-play", "a-card"]
    assert made["push"][1:4] == [
        "-m",
        "scripts.with_credentials",
        f"{machine.home}/results-{KEY}.env",
    ]
    assert made["push"][-3:] == ["--follow", "--until-generation", "12"]
    named = made["evaluations"].index("--follow") + 1
    assert made["evaluations"][named:] == [
        "--evaluation-dataset",
        str(machine.root / "teams/a"),
        "--evaluation-dataset",
        "/teams/b",
    ]
    assert made["evaluations"][:4] == made["push"][:4]
    assert MARKER not in said.out + said.err + json.dumps(machine.ran)


def test_the_services_start_again_and_hold_no_secret(tmp_path: Path) -> None:
    machine = Machine(tmp_path)
    machine.start["options"] = ["--x", 'a "b" $c %d \\e']
    assert machine.go() == 0
    folder = machine.home / ".config/systemd/user"
    run = (folder / f"areneon-run-{KEY}.service").read_text()
    push = (folder / f"areneon-push-{KEY}.service").read_text()
    assert '"--x" "a \\"b\\" $$c %%d \\\\e"' in run
    assert "RestartPreventExitStatus=2 3 20 21" in run
    assert "EnvironmentFile" not in run + push  # systemd would log a line it cannot read
    assert "with_credentials" not in run
    assert f'"scripts.with_credentials" "{machine.home}/results-{KEY}.env"' in push
    assert MARKER not in run + push
    assert "OOMPolicy=continue" in run  # else a run short of memory is ended as if by its owner
    assert "OOMPolicy=continue" in (cr.ROOT / "docs/run-watchdog.md").read_text()
    assert "SuccessExitStatus=143" in run  # a `kill` of the watchdog is no crash
    last = (folder / f"areneon-last-push-{KEY}.service").read_text()
    assert "--follow" not in last
    assert "--until-generation" not in last
    assert last.count('"out"') == 1
    assert "[Install]" not in last  # never by itself
    started = [words for words in machine.ran if "restart" in words or "enable" in words]
    assert [len([w for w in words if w.startswith("areneon-")]) for words in started] == [3, 3]
    results = (folder / f"areneon-evaluations-{KEY}.service").read_text()
    for text in (run, push, results):
        assert "Restart=on-failure" in text
        assert "WantedBy=default.target" in text


def test_the_declaration_goes_where_the_start_looks_for_it_and_over_no_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = Machine(tmp_path)
    assert machine.go() == 0
    assert not (machine.root / start_run.EXPERIMENT).exists()
    write(machine.inputs / "start/declaration.json", '{"a": 1}')
    assert machine.go() == 0
    assert machine.go() == 0
    assert (machine.root / start_run.EXPERIMENT).read_text() == '{"a": 1}'
    write(machine.root / start_run.EXPERIMENT, '{"a": 2}')
    assert machine.go() == 2
    assert "another declaration" in capsys.readouterr().err


def test_what_the_old_machine_stored_until_the_claim_is_pulled_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = Machine(tmp_path)
    run = machine.run

    def last_push(argv: Sequence[str]) -> str:
        machine.stored += "claim" in argv
        return run(argv)

    machine.run = last_push  # type: ignore[method-assign]
    assert machine.go() == 0
    assert "goes on after 1 generations pulled" in capsys.readouterr().err


def test_an_older_machine_that_comes_back_does_not_play_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = Machine(tmp_path, stored=5)
    machine.commit(0, 1, 2)
    assert machine.go() == 2
    assert "another machine went on with it" in capsys.readouterr().err
    assert machine.did() == ["fetch", "check"]  # it does not claim the run either


@pytest.mark.parametrize("step", ["fetch", "check", "claim", "pull", "--check-only", "restart"])
def test_a_step_that_fails_ends_the_command(tmp_path: Path, step: str) -> None:
    machine = Machine(tmp_path, stored=2)
    machine.fails = step
    assert machine.go() == 1
    assert machine.did()[-1] == step


def test_what_is_missing_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def refused(machine: Machine, words: str, *more: str) -> None:
        assert machine.go(*more) == 2
        assert words in capsys.readouterr().err
        assert "restart" not in machine.did()

    refused(Machine(tmp_path / "key"), "not a run key", "--run-key", "../x")
    bare = Machine(tmp_path / "bare")
    (bare.root / ".tmp/run-host/installed.json").unlink()
    refused(bare, "not set up")
    none = Machine(tmp_path / "none")
    (none.home / f"inputs-{KEY}.env").unlink()
    refused(none, "the inputs credential is not there")
    seen = Machine(tmp_path / "seen")
    (seen.home / f"results-{KEY}.env").chmod(0o644)
    refused(seen, "others can read the credential file")
    other = Machine(tmp_path / "other")
    other.start["format"] = "run-start/2"
    refused(other, "another format")
    old = Machine(tmp_path / "old")
    write(old.inputs / "run-config.json", "{}")
    refused(old, "publish the inputs with --generations")
    listed = Machine(tmp_path / "listed")
    write(listed.inputs / "start/options.json", "[]")
    refused(listed, "not a JSON object")


def test_a_run_that_plays_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = Machine(tmp_path)
    write(Path(f"{machine.run_dir}.watch") / "watch.json", '{"pid": 7}')
    monkeypatch.setattr(run_status, "watching", lambda pid: pid == 7)
    assert machine.go() == 2
    assert "plays here already" in capsys.readouterr().err
    assert machine.ran == []


@pytest.mark.parametrize("which", ["inputs", "results"])
def test_a_credential_file_of_another_form_is_refused_before_anything_starts(
    tmp_path: Path, which: str, capfd: pytest.CaptureFixture[str]
) -> None:
    machine = Machine(tmp_path)
    secret = machine.home / f"{which}-{KEY}.env"
    secret.write_text(EXAMPLE_FILE.replace("AWS_SECRET", "export AWS_SECRET"))
    assert machine.go() == 2
    said = capfd.readouterr()
    assert f"line 2 of {secret} begins with `export`" in said.err
    assert MARKER not in said.out + said.err
    assert machine.ran == []
    assert not (machine.home / ".config").exists()


def test_a_command_gets_the_credentials_of_its_file_alone(tmp_path: Path) -> None:
    secret = write(tmp_path / "a file.env", EXAMPLE_FILE)
    secret.chmod(0o600)
    name = "AWS_SECRET_ACCESS_KEY"
    begin = [sys.executable, "-m", "scripts.with_credentials", str(secret)]
    assert cr.shell([*begin, "printenv", name]) == f"{MARKER}\n"
    with pytest.raises(cr.Failed):
        cr.shell(["env", "-u", name, "printenv", name])


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="needs systemd-analyze")
def test_systemd_reads_the_units(tmp_path: Path) -> None:
    machine = Machine(tmp_path)
    for path in (machine.root / ".venv/bin/python", tmp_path / "n/node"):
        write(path, "#!/bin/sh\n").chmod(0o755)
    installed = json.dumps({"node_bin": str(tmp_path / "n")})
    write(machine.root / ".tmp/run-host/installed.json", installed)
    assert machine.go() == 0
    files = sorted(str(p) for p in (machine.home / ".config/systemd/user").iterdir())
    done = subprocess.run(
        ["systemd-analyze", "verify", "--user", *files], capture_output=True, text=True, check=False
    )
    assert [line for line in done.stderr.splitlines() if "areneon-" in line] == []
