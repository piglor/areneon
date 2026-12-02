"""scripts/fetch-native-module.sh (#1610): verification, destination safety and the install swap.

Every check line of the script ends in `# check:<name>`. `test_each_check_is_tested` replaces each
one with `:` in a copy and requires its test to fail, so a check nothing exercises cannot stay.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest

REAL = Path(__file__).resolve().parents[2] / "scripts" / "fetch-native-module.sh"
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


def sums_lines(art: Path) -> list[str]:
    files = sorted(p for p in (art / "ninjask").rglob("*") if p.is_file() and not p.is_symlink())
    return [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(art).as_posix()}"
        for p in files
    ]


def write_sums(art: Path, lines: list[str] | None = None, *, end: str = "\n") -> None:
    (art / "SHA256SUMS").write_text("\n".join(sums_lines(art) if lines is None else lines) + end)


def run(
    script: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **(env or {})},
    )


def refused(r: subprocess.CompletedProcess[str], words: str) -> None:
    assert r.returncode != 0, r.stdout + r.stderr
    assert words in r.stderr, r.stderr


# ---- the checks: each takes (tmp_path, script) and asserts ----


def c_good(tmp: Path, s: Path) -> None:
    assert run(s, "--verify", str(make(tmp)), FORK, SRC).returncode == 0


def c_symlink(tmp: Path, s: Path) -> None:
    art = make(tmp)  # the full valid SHA256SUMS; only a symlink is added
    (art / "ninjask" / "python" / "link.py").symlink_to(art / "ninjask" / "python" / "m.py")
    refused(run(s, "--verify", str(art), FORK, SRC), "symlink")


def c_artifact_paths(tmp: Path, s: Path) -> None:
    """A name holding a newline (it prints as two paths) is refused as an unsafe path."""
    art = make(tmp)
    (art / "ninjask" / "zz\nninjask").mkdir()
    (art / "ninjask" / "zz\nninjask" / "SOURCE.json").write_text("{}")
    refused(run(s, "--verify", str(art), FORK, SRC), "unsafe path in the artifact")


def c_sums_paths(tmp: Path, s: Path) -> None:
    art = make(tmp)
    h = hashlib.sha256(b"x\n").hexdigest()
    for bad in ("ninjask/../../x", "/etc/passwd", "../x", "/dev/zero", "ninjask/a b"):
        write_sums(art, [*sums_lines(art), f"{h}  {bad}"])
        refused(run(s, "--verify", str(art), FORK, SRC), "unsafe path in SHA256SUMS")


def c_sums_newline(tmp: Path, s: Path) -> None:
    """An unterminated last line is read by sha256sum, not by `read`; here it names /etc/passwd."""
    art = make(tmp)
    h = hashlib.sha256(b"x\n").hexdigest()
    write_sums(art, [*sums_lines(art), f"{h}  /etc/passwd"], end="")
    refused(run(s, "--verify", str(art), FORK, SRC), "must end with a newline")
    write_sums(art, end="")
    refused(run(s, "--verify", str(art), FORK, SRC), "must end with a newline")


def c_sums_duplicates(tmp: Path, s: Path) -> None:
    art = make(tmp)
    lines = sums_lines(art)
    write_sums(art, [*lines, lines[0]])
    refused(run(s, "--verify", str(art), FORK, SRC), "twice")


def c_exact_set(tmp: Path, s: Path) -> None:
    art = make(tmp)
    (art / "ninjask" / "python" / "extra.py").write_text("evil\n")
    refused(run(s, "--verify", str(art), FORK, SRC), "not exactly the files")
    (art / "ninjask" / "python" / "extra.py").unlink()
    (art / "ninjask" / "python" / "m.py").unlink()
    refused(run(s, "--verify", str(art), FORK, SRC), "not exactly the files")


def c_checksums(tmp: Path, s: Path) -> None:
    art = make(tmp)
    (art / "ninjask" / "python" / "m.py").write_text("x = 2\n")
    refused(run(s, "--verify", str(art), FORK, SRC), "does not match")


def c_fork_commit(tmp: Path, s: Path) -> None:
    refused(run(s, "--verify", str(make(tmp, fork="c" * 40)), FORK, SRC), "pinned fork commit")


def c_fork_clean(tmp: Path, s: Path) -> None:
    refused(run(s, "--verify", str(make(tmp, clean=False)), FORK, SRC), "not a clean build")
    art = make(tmp / "t", clean=True)
    (art / "ninjask" / "build.json").write_text(
        json.dumps({"fork_commit": FORK, "fork_clean": "true"})
    )
    write_sums(art)
    refused(run(s, "--verify", str(art), FORK, SRC), "not a clean build")


def c_source_commit(tmp: Path, s: Path) -> None:
    refused(run(s, "--verify", str(make(tmp, src="d" * 40)), FORK, SRC), "another commit")
    art = make(
        tmp / "t", src=SRC + "\n"
    )  # a newline must not be stripped away before the comparison
    refused(run(s, "--verify", str(art), FORK, SRC), "another commit")


def c_artifact_shape(tmp: Path, s: Path) -> None:
    art = make(tmp)
    link = tmp / "link"
    link.symlink_to(art)
    refused(run(s, "--verify", str(link), FORK, SRC), "not a native-module artifact")


def c_verify_args(tmp: Path, s: Path) -> None:
    refused(run(s, "--verify", str(make(tmp)), FORK, SRC, "extra"), "usage")


def c_dest_symlink(tmp: Path, s: Path) -> None:
    (tmp / "real").mkdir()
    (tmp / "ln").symlink_to(tmp / "real")
    refused(run(s, "--check-dest", str(tmp / "ln")), "symlink")


def c_dest_root_home(tmp: Path, s: Path) -> None:
    env = {"HOME": str(tmp)}
    refused(run(s, "--check-dest", "/", env=env), "refusing")
    refused(run(s, "--check-dest", str(tmp), env=env), "refusing")
    refused(run(s, "--check-dest", str(tmp) + "/", env=env), "refusing")


def c_dest_pwd(tmp: Path, s: Path) -> None:
    (tmp / "a" / "b").mkdir(parents=True)
    for d in (tmp / "a" / "b", tmp / "a", tmp):
        r = subprocess.run(
            ["bash", str(s), "--check-dest", str(d)],
            cwd=tmp / "a" / "b",
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "HOME": "/nonexistent"},
        )
        refused(r, "working directory")


def c_dest_parent(tmp: Path, s: Path) -> None:
    refused(run(s, "--check-dest", str(tmp / "missing" / "x")), "does not exist")
    assert (
        run(s, "--check-dest", str(tmp / "missing" / ".tmp" / "ninjask"), "mkparent").returncode
        == 0
    )
    assert (tmp / "missing" / ".tmp").is_dir()


def c_rollback(tmp: Path, s: Path) -> None:
    dest, src = tmp / "dest", tmp / "src"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    src.mkdir()
    (src / "new.txt").write_text("new")
    r = run(s, "--install", str(src), str(dest), env={"FETCH_NM_TEST_HOOK": "swap:fail"})
    assert r.returncode != 0
    assert (dest / "old.txt").read_text() == "old", (
        "the old tree must be put back when the swap fails"
    )
    assert not [p for p in tmp.iterdir() if p.name.startswith(".native-module.")]


def c_install_ok(tmp: Path, s: Path) -> None:
    dest, src = tmp / "dest", tmp / "src"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    src.mkdir()
    (src / "new.txt").write_text("new")
    assert run(s, "--install", str(src), str(dest)).returncode == 0
    assert (dest / "new.txt").read_text() == "new"
    assert not (dest / "old.txt").exists()
    assert not [p for p in tmp.iterdir() if p.name.startswith(".native-module.")]


def c_signal(tmp: Path, s: Path) -> None:
    """SIGINT between the two renames: the destination is restored and the stage removed."""
    dest, src = tmp / "dest", tmp / "src"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    src.mkdir()
    (src / "new.txt").write_text("new")
    p = subprocess.Popen(
        ["bash", str(s), "--install", str(src), str(dest)],
        env={**os.environ, "FETCH_NM_TEST_HOOK": "aside:sleep"},
        stderr=subprocess.PIPE,
        text=True,
    )
    for _ in range(100):  # until the old tree is aside
        if not dest.exists():
            break
        time.sleep(0.05)
    assert not dest.exists()
    p.send_signal(signal.SIGINT)
    p.wait(timeout=10)
    assert p.returncode == 130
    assert (dest / "old.txt").read_text() == "old"
    assert not [x for x in tmp.iterdir() if x.name.startswith(".native-module.")]


CHECKS: dict[str, Callable[[Path, Path], None]] = {
    "symlink": c_symlink,
    "artifact-paths": c_artifact_paths,
    "sums-paths": c_sums_paths,
    "sums-newline": c_sums_newline,
    "sums-duplicates": c_sums_duplicates,
    "exact-set": c_exact_set,
    "checksums": c_checksums,
    "fork-commit": c_fork_commit,
    "fork-clean": c_fork_clean,
    "source-commit": c_source_commit,
    "artifact-shape": c_artifact_shape,
    "verify-args": c_verify_args,
    "dest-symlink": c_dest_symlink,
    "dest-root-home": c_dest_root_home,
    "dest-pwd": c_dest_pwd,
    "dest-parent": c_dest_parent,
    "rollback": c_rollback,
}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_check_holds(name: str, tmp_path: Path) -> None:
    CHECKS[name](tmp_path, REAL)


def test_a_good_artifact_and_a_plain_install_pass(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    c_good(tmp_path / "a", REAL)
    c_install_ok(tmp_path / "b", REAL)


def test_sigint_restores_the_destination(tmp_path: Path) -> None:
    c_signal(tmp_path, REAL)


def test_a_quote_in_the_artifact_path_is_only_data(tmp_path: Path) -> None:
    """The first version put the artifact path into a `node -p` program: a quote broke it."""
    nasty = tmp_path / 'it\'s "); process.exit(3); ("'
    nasty.mkdir()
    art = make(nasty)
    assert run(REAL, "--verify", str(art), FORK, SRC).returncode == 0


def test_unknown_flags_and_arguments_are_refused() -> None:
    refused(run(REAL, "main", "--nope"), "unknown argument")
    refused(run(REAL, "--nope"), "unknown flag")


def test_each_check_is_tested(tmp_path: Path) -> None:
    """Replace each `# check:<name>` line with `:` in a copy: its test must go red."""
    text = REAL.read_text()
    names = set(re.findall(r"# check:([a-z-]+)\s*$", text, re.M))
    assert names - set(CHECKS) == set(), "a check line has no test"
    for name in sorted(names & set(CHECKS)):
        mutated = tmp_path / f"{name}.sh"
        mutated.write_text(
            "\n".join(
                ":" if ln.rstrip().endswith(f"# check:{name}") else ln for ln in text.splitlines()
            )
            + "\n"
        )
        work = tmp_path / f"w-{name}"
        work.mkdir()
        try:
            CHECKS[name](work, mutated)
        except (AssertionError, OSError):
            continue
        pytest.fail(f"the test of check:{name} still passes with the check deleted")
