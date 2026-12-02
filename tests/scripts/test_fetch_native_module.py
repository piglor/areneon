"""The verification half of scripts/fetch-native-module.sh (#1610).

An artifact is installed only if it is exactly what SHA256SUMS lists, holds only regular files,
and names the clean pinned fork and the requested source commit.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fetch-native-module.sh"
FORK = "a" * 40
SRC = "b" * 40


def make(root: Path, *, fork: str = FORK, clean: bool = True, src: str = SRC) -> Path:
    art = root / "native-module-aaaaaaaa"
    (art / "ninjask" / "python").mkdir(parents=True)
    (art / "ninjask" / "python" / "m.py").write_text("x = 1\n")
    (art / "ninjask" / "build.json").write_text(
        json.dumps({"fork_commit": fork, "fork_clean": clean})
    )
    (art / "ninjask" / "SOURCE.json").write_text(json.dumps({"monorepo_commit": src}))
    write_sums(art)
    return art


def write_sums(art: Path) -> None:
    lines = []
    for p in sorted(p for p in (art / "ninjask").rglob("*") if p.is_file() and not p.is_symlink()):
        lines.append(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(art).as_posix()}"
        )
    (art / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def verify(art: Path, pinned: str = FORK, sha: str = SRC) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), "--verify", str(art), pinned, sha],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ},
    )


def test_a_good_artifact_passes(tmp_path: Path) -> None:
    assert verify(make(tmp_path)).returncode == 0


def test_a_bad_checksum_is_refused(tmp_path: Path) -> None:
    art = make(tmp_path)
    (art / "ninjask" / "python" / "m.py").write_text("x = 2\n")
    assert verify(art).returncode != 0


def test_an_extra_file_is_refused(tmp_path: Path) -> None:
    art = make(tmp_path)
    (art / "ninjask" / "python" / "extra.py").write_text("evil\n")
    assert verify(art).returncode != 0


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    art = make(tmp_path)
    (art / "ninjask" / "python" / "m.py").unlink()
    assert verify(art).returncode != 0


def test_a_symlink_is_refused_even_if_listed(tmp_path: Path) -> None:
    art = make(tmp_path)
    (tmp_path / "outside").write_text("secret\n")
    (art / "ninjask" / "python" / "m.py").unlink()
    (art / "ninjask" / "python" / "m.py").symlink_to(tmp_path / "outside")
    digest = hashlib.sha256(b"secret\n").hexdigest()
    (art / "SHA256SUMS").write_text(f"{digest}  ninjask/python/m.py\n")
    assert verify(art).returncode != 0


def test_a_dotdot_or_absolute_path_in_the_sums_is_refused(tmp_path: Path) -> None:
    art = make(tmp_path)
    (tmp_path / "x").write_text("x\n")
    h = hashlib.sha256(b"x\n").hexdigest()
    sums = (art / "SHA256SUMS").read_text()
    (art / "SHA256SUMS").write_text(sums + f"{h}  ninjask/../../x\n")
    assert verify(art).returncode != 0
    (art / "SHA256SUMS").write_text(sums + f"{h}  /etc/passwd\n")
    assert verify(art).returncode != 0


@pytest.mark.parametrize("kw", [{"fork": "c" * 40}, {"clean": False}, {"src": "d" * 40}])
def test_the_wrong_commit_or_a_dirty_build_is_refused(
    tmp_path: Path, kw: dict[str, object]
) -> None:
    assert verify(make(tmp_path, **kw)).returncode != 0  # type: ignore[arg-type]


def test_artifact_content_is_never_code(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    art = make(tmp_path, src=f"');require('fs').writeFileSync('{marker}','x');('")
    verify(art)
    assert not marker.exists()
    art2 = tmp_path / "it's"
    art2.mkdir()
    assert not marker.exists()


@pytest.mark.parametrize("dest", ["/", "", "$HOME", "$HOME/", "/nonexistent-parent/x"])
def test_an_unsafe_destination_is_refused(dest: str, tmp_path: Path) -> None:
    env = {**os.environ, "HOME": str(tmp_path)}
    d = dest.replace("$HOME", str(tmp_path))
    r = subprocess.run(
        ["bash", str(SCRIPT), "--check-dest", d],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert r.returncode != 0


def test_a_normal_destination_is_accepted(tmp_path: Path) -> None:
    env = {**os.environ, "HOME": str(tmp_path / "home")}
    (tmp_path / "work").mkdir()
    r = subprocess.run(
        ["bash", str(SCRIPT), "--check-dest", str(tmp_path / "work" / "ninjask")],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert r.returncode == 0


def test_unknown_flags_are_refused() -> None:
    assert (
        subprocess.run(
            ["bash", str(SCRIPT), "main", "--nope"], capture_output=True, text=True, check=False
        ).returncode
        != 0
    )
