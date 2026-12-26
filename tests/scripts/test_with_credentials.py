"""scripts/with_credentials.py: a credential file of another form is refused, and never shown."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from scripts import with_credentials as wc

ROOT = Path(__file__).resolve().parents[2]
#: Made up; as long as a real one.
MADE_UP = "abc" * 21 + "d"
GOOD = [
    "AWS_ACCESS_KEY_ID='" + "ab" * 16 + "'",
    f"AWS_SECRET_ACCESS_KEY='{MADE_UP}'",
    'AWS_ENDPOINT_URL="https://an-account.example"',
    "AWS_DEFAULT_REGION=auto",
]


def secret(tmp: Path, lines: Sequence[str], mode: int = 0o600) -> Path:
    path = tmp / "a file.env"
    path.write_text("\n".join(lines) + "\n")
    path.chmod(mode)
    return path


def test_the_command_gets_the_values_and_the_words_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEPT", "yes")
    path = secret(tmp_path, ["# mine", "", *GOOD, "AWS_SESSION_TOKEN='a+b/c=='"])
    seen: list[tuple[list[str], Mapping[str, str]]] = []

    def start(argv: Sequence[str], env: Mapping[str, str]) -> int:
        seen.append((list(argv), env))
        return 5

    assert wc.main([str(path), "a command", "$x", "--y"], start=start) == 5
    argv, env = seen[0]
    assert argv == ["a command", "$x", "--y"]
    assert env["AWS_SECRET_ACCESS_KEY"] == MADE_UP
    assert env["AWS_ENDPOINT_URL"] == "https://an-account.example"
    assert (env["AWS_DEFAULT_REGION"], env["AWS_SESSION_TOKEN"]) == ("auto", "a+b/c==")
    assert env["KEPT"] == "yes"


def test_the_program_becomes_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    became: list[object] = []
    monkeypatch.setattr(os, "execvpe", lambda *words: became.extend(words))
    wc.become(("x", "y"), {"A": "b"})
    assert became == ["x", ["x", "y"], {"A": "b"}]


@pytest.mark.parametrize(
    ("line", "rule"),
    [
        (f"export AWS_SECRET_ACCESS_KEY='{MADE_UP}'", "line 2 of .* begins with `export`"),
        (f" AWS_SECRET_ACCESS_KEY='{MADE_UP}'", "line 2 of .* is not one NAME='value'"),
        (f"AWS_SECRET_ACCESS_KEY = {MADE_UP}", "line 2 of .* is not one NAME='value'"),
        (f"AWS_SECRET_ACCESS_KEY='{MADE_UP}", "line 2 of .* is not one NAME='value'"),
        (f"AWS_SECRET_ACCESS_KEY='{MADE_UP}'\r", "line 2 of .* has a Windows line ending"),
        (f"AWS_SECRET_ACCESS_KEY=$({MADE_UP})", "line 2 of .* is not one NAME='value'"),
        (MADE_UP, "line 2 of .* is not one NAME='value'"),
        (f"A_{MADE_UP.upper()}='x'", "line 2 of .* sets another name than AWS_"),
        (f"AWS_SECRET_KEY='{MADE_UP}'", "line 2 of .* sets another name than AWS_"),
        (f"AWS_ACCESS_KEY_ID='{MADE_UP}'", "line 2 of .* sets a name a second time"),
        (f"# {MADE_UP}", "does not set AWS_SECRET_ACCESS_KEY"),
    ],
)
def test_another_form_is_refused_without_a_value(tmp_path: Path, line: str, rule: str) -> None:
    path = secret(tmp_path, [GOOD[0], line, *GOOD[2:]])
    # The real program, for its output is what a terminal or the system log would hold.
    done = subprocess.run(
        [sys.executable, "-m", "scripts.with_credentials", str(path), "echo", "started"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout) == (2, "")
    assert MADE_UP not in done.stderr
    assert MADE_UP.upper() not in done.stderr
    with pytest.raises(wc.Refused, match=rule):
        wc.credentials(path)


def test_a_file_that_is_missing_or_open_to_others_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert wc.main([str(tmp_path / "none"), "echo"]) == 2
    assert "is not there or cannot be read" in capsys.readouterr().err
    assert wc.main([str(secret(tmp_path, GOOD, 0o640)), "echo"]) == 2
    assert "chmod 600" in capsys.readouterr().err
    assert wc.main([str(tmp_path / "a file.env")]) == 2
    assert "usage" in capsys.readouterr().err
