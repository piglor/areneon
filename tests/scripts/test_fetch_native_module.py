"""scripts/fetch-native-module.sh and scripts/native_module_artifact.py (#1610).

The helper holds every trust decision about a downloaded artifact. Each check is one statement ending in
`# check:<name>`; `test_each_check_is_tested` replaces each such statement with `pass` in a copy of the helper
and requires the test registered for it to fail. The shell script's run filter is mutated the same way.
"""

# ruff: noqa: E501, PLR0913  (fixtures and stub commands read better unwrapped)
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
HELPER = SCRIPTS / "native_module_artifact.py"
SHELL = SCRIPTS / "fetch-native-module.sh"
FORK = "a" * 40
SRC = "b" * 40
PROBE = "ninjask/target/release/ninjask-probe"
ROOT_USER = hasattr(os, "geteuid") and os.geteuid() == 0


def make(root: Path, *, fork: str = FORK, clean: object = True, src: str = SRC) -> Path:
    """root/dl/native-module-aaaaaaaa; returns root/dl (what `gh run download` makes)."""
    dl = root / "dl"
    art = dl / "native-module-aaaaaaaa"
    (art / "ninjask" / "python").mkdir(parents=True)
    (art / "ninjask" / "target" / "release").mkdir(parents=True)
    (art / "ninjask" / "python" / "m.py").write_text("x = 1\n")
    (art / PROBE).write_text("probe\n")
    (art / "ninjask" / "build.json").write_text(
        json.dumps({"fork_commit": fork, "fork_clean": clean})
    )
    (art / "ninjask" / "SOURCE.json").write_text(json.dumps({"monorepo_commit": src}))
    write_sums(art)
    return dl


def the(dl: Path) -> Path:
    return next(dl.iterdir())


def sums_lines(art: Path) -> list[str]:
    files = sorted(p for p in (art / "ninjask").rglob("*") if p.is_file() and not p.is_symlink())
    return [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(art).as_posix()}"
        for p in files
    ]


def write_sums(art: Path, lines: list[str] | None = None, *, end: bytes = b"\n") -> None:
    body = "\n".join(sums_lines(art) if lines is None else lines)
    (art / "SHA256SUMS").write_bytes(body.encode("utf-8") + end)


@dataclass
class Result:
    returncode: int
    stderr: str


_MODULES: dict[Path, Any] = {}


def load(helper: Path) -> Any:
    """The helper (or a mutated copy) as a module, so its lines are measured by the coverage run."""
    if helper not in _MODULES:
        spec = importlib.util.spec_from_file_location(f"nm_artifact_{len(_MODULES)}", helper)
        assert spec is not None
        assert spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _MODULES[helper] = mod
    return _MODULES[helper]


def install(
    helper: Path,
    dl: Path,
    dest: Path | str,
    *,
    pinned: str = FORK,
    sha: str = SRC,
    extra: tuple[str, ...] = (),
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> Result:
    argv = ["install", "--download", str(dl), "--pinned", pinned, "--sha", sha]
    argv += ["--dest", str(dest), *extra]
    err = io.StringIO()
    old_cwd, old_env = os.getcwd(), dict(os.environ)
    try:
        if cwd is not None:
            os.chdir(cwd)
        os.environ.update(env or {})
        with contextlib.redirect_stderr(err):
            rc = int(load(helper).main(argv))
    finally:
        os.chdir(old_cwd)
        os.environ.clear()
        os.environ.update(old_env)
    return Result(rc, err.getvalue())


def refused(r: Result, words: str) -> None:
    assert r.returncode != 0, r.stderr
    assert words in r.stderr, r.stderr


def stages(tmp: Path) -> list[Path]:
    return [p for p in tmp.iterdir() if p.name.startswith(".native-module.")]


# ---- one case per check: (tmp_path, helper) ----


def c_sums_nul(tmp: Path, h: Path) -> None:
    """bash `read` drops a NUL and sha256sum truncates at it: here the second line names m.py2 for sha256sum."""
    dl = make(tmp)
    art = the(dl)
    (art / "ninjask" / "python" / "m.py2").write_text("unverified\n")
    line = sums_lines(art)[0]  # build.json's line is first; use m.py's own digest for both
    m = hashlib.sha256((art / "ninjask" / "python" / "m.py").read_bytes()).hexdigest()
    del line
    lines = [x for x in sums_lines(art) if "m.py2" not in x]
    (art / "SHA256SUMS").write_bytes(
        ("\n".join(lines) + f"\n{m}  ninjask/python/m.py\0" + "2\n").encode()
    )
    refused(install(h, dl, tmp / "dest"), "NUL byte")


def c_sums_ascii(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    (art / "ninjask" / "python" / "café.py").write_text("x\n")
    write_sums(art)
    refused(install(h, dl, tmp / "dest"), "not ASCII")


def c_sums_newline(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    write_sums(art, [*sums_lines(art), f"{'0' * 64}  /etc/passwd"], end=b"")
    refused(install(h, dl, tmp / "dest"), "must end with a newline")
    write_sums(art, end=b"")
    refused(install(h, dl, tmp / "dest"), "must end with a newline")


def c_sums_format(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    first = sums_lines(art)[0]
    digest, path = first.split("  ")
    for bad in (
        f"\\{digest}  {path}",
        f"{digest} *{path}",
        f"{digest.upper()}  {path}",
        f"{digest} {path}",
    ):
        write_sums(art, [bad, *sums_lines(art)[1:]])
        refused(install(h, dl, tmp / "dest"), "malformed SHA256SUMS line")


def c_sums_paths(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    z = hashlib.sha256(b"x\n").hexdigest()
    for bad in (
        "ninjask/../../x",
        "/etc/passwd",
        "../x",
        "/dev/zero",
        "ninjask/a b",
        "ninjask//x",
        "x",
    ):
        write_sums(art, [*sums_lines(art), f"{z}  {bad}"])
        refused(install(h, dl, tmp / "dest"), "unsafe path in SHA256SUMS")


def c_unreadable(tmp: Path, h: Path) -> None:
    """A directory find would skip: its (hidden) contents, even a symlink, must not pass."""
    if ROOT_USER:
        pytest.skip("root reads every directory")
    dl = make(tmp)
    art = the(dl)
    hidden = art / "ninjask" / "python" / "hidden"
    hidden.mkdir()
    (hidden / "link").symlink_to("/etc/passwd")
    hidden.chmod(0o300)
    try:
        refused(install(h, dl, tmp / "dest"), "an unreadable directory in the artifact")
    finally:
        hidden.chmod(0o700)


def c_artifact_names(tmp: Path, h: Path) -> None:
    for name in ("a b.py", ".hidden", "x\ny.py", "café"):
        t = tmp / f"t{abs(hash(name))}"
        t.mkdir()
        dl = make(t)
        art = the(dl)
        (art / "ninjask" / "python" / name).write_text("x\n")
        refused(install(h, dl, t / "dest"), "unsafe path in the artifact")


def c_symlink(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)  # the full valid SHA256SUMS; only a symlink is added
    (art / "ninjask" / "python" / "link.py").symlink_to(art / "ninjask" / "python" / "m.py")
    refused(install(h, dl, tmp / "dest"), "symlink")
    (art / "ninjask" / "python" / "link.py").unlink()
    (art / "ninjask" / "python" / "dirlink").symlink_to(art / "ninjask" / "python")
    refused(install(h, dl, tmp / "dest"), "symlink")


def c_special(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    os.mkfifo(the(dl) / "ninjask" / "python" / "pipe")
    refused(install(h, dl, tmp / "dest"), "special file")


def c_json_duplicates(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    c = f'"fork_commit": "{FORK}"'
    (art / "ninjask" / "build.json").write_text("{" + c + ", " + c + ', "fork_clean": true}')
    write_sums(art)
    refused(install(h, dl, tmp / "dest"), "repeated key")


def c_json_object(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    (art / "ninjask" / "build.json").write_text("[]")
    write_sums(art)
    refused(install(h, dl, tmp / "dest"), "not an object")


def c_commit_ids(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    refused(install(h, dl, tmp / "dest", pinned="xyz"), "bad commit id")
    refused(install(h, dl, tmp / "dest", sha="B" * 40), "bad commit id")


def c_artifact_shape(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    (the(dl) / "extra").write_text("x")
    refused(install(h, dl, tmp / "dest"), "not a native-module artifact")
    t = tmp / "t"
    t.mkdir()
    dl2 = make(t)
    real = the(dl2)
    moved = t / "real"
    real.rename(moved)
    (dl2 / "native-module-aaaaaaaa").symlink_to(moved)
    refused(install(h, dl2, t / "dest"), "not a native-module artifact")


def c_artifact_links(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    (tmp / "sums").write_bytes((art / "SHA256SUMS").read_bytes())
    (art / "SHA256SUMS").unlink()
    (art / "SHA256SUMS").symlink_to(tmp / "sums")
    refused(install(h, dl, tmp / "dest"), "not a native-module artifact")


def c_sums_duplicates(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    lines = sums_lines(art)
    write_sums(art, [*lines, lines[0]])
    refused(install(h, dl, tmp / "dest"), "twice")


def c_exact_set(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    (art / "ninjask" / "python" / "extra.py").write_text("evil\n")
    refused(install(h, dl, tmp / "dest"), "not exactly the files")
    (art / "ninjask" / "python" / "extra.py").unlink()
    (art / "ninjask" / "python" / "m.py").unlink()
    refused(install(h, dl, tmp / "dest"), "not exactly the files")


def c_checksums(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    (the(dl) / "ninjask" / "python" / "m.py").write_text("x = 2\n")
    refused(install(h, dl, tmp / "dest"), "does not match")


def c_fork_commit(tmp: Path, h: Path) -> None:
    refused(install(h, make(tmp, fork="c" * 40), tmp / "dest"), "pinned fork commit")


def c_fork_clean(tmp: Path, h: Path) -> None:
    for i, clean in enumerate((False, "true", 1, None)):
        t = tmp / f"t{i}"
        t.mkdir()
        refused(install(h, make(t, clean=clean), t / "dest"), "not a clean build")


def c_source_commit(tmp: Path, h: Path) -> None:
    refused(install(h, make(tmp, src="d" * 40), tmp / "dest"), "another commit")
    t = tmp / "t"
    t.mkdir()
    refused(install(h, make(t, src=SRC + "\n"), t / "dest"), "another commit")


def c_probe(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    art = the(dl)
    (art / PROBE).unlink()
    write_sums(art)
    refused(install(h, dl, tmp / "dest"), "no probe")


def c_download_count(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    (dl / "native-module-bbbbbbbb").mkdir()
    refused(install(h, dl, tmp / "dest"), "exactly one native-module artifact")
    empty = tmp / "empty"
    empty.mkdir()
    refused(install(h, empty, tmp / "dest"), "exactly one native-module artifact")


def c_dest_empty(tmp: Path, h: Path) -> None:
    refused(install(h, make(tmp), ""), "empty destination")


def c_dest_symlink(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    (tmp / "real").mkdir()
    (tmp / "ln").symlink_to(tmp / "real")
    for d in ("ln", "ln/", "ln//", "ln///"):
        refused(install(h, dl, tmp / d if not d.endswith("/") else str(tmp / d)), "symlink")
        assert (tmp / "real").is_dir()
        assert not list((tmp / "real").iterdir())


def c_dest_root_home(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    env = {"HOME": str(tmp)}
    refused(install(h, dl, "/", env=env), "refusing to replace")
    refused(install(h, dl, tmp, env=env), "refusing to replace")
    refused(install(h, dl, str(tmp) + "//", env=env), "refusing to replace")


def c_dest_pwd(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    work = tmp / "a" / "b"
    work.mkdir(parents=True)
    for d in (work, work.parent, tmp):
        refused(install(h, dl, d, cwd=work, env={"HOME": "/nonexistent"}), "working directory")


def c_dest_dir(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    (tmp / "file").write_text("x")
    refused(install(h, dl, tmp / "file"), "not a directory")


def c_dest_parent(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    refused(install(h, dl, tmp / "missing" / "x"), "does not exist")
    r = install(h, dl, tmp / "fresh" / ".tmp" / "ninjask", extra=("--mkparent",))
    assert r.returncode == 0, r.stderr
    assert (tmp / "fresh" / ".tmp" / "ninjask" / "build.json").is_file()


def c_rollback(tmp: Path, h: Path) -> None:
    dl = make(tmp)
    dest = tmp / "dest"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    r = install(h, dl, dest, env={"FETCH_NM_TEST_HOOK": "swap_fail:fail"})
    assert r.returncode != 0
    assert (dest / "old.txt").read_text() == "old", "the old tree must be put back"
    assert not stages(tmp)


CHECKS: dict[str, Callable[[Path, Path], None]] = {
    "sums-nul": c_sums_nul,
    "sums-ascii": c_sums_ascii,
    "sums-newline": c_sums_newline,
    "sums-format": c_sums_format,
    "sums-paths": c_sums_paths,
    "unreadable": c_unreadable,
    "artifact-names": c_artifact_names,
    "symlink": c_symlink,
    "special": c_special,
    "json-duplicates": c_json_duplicates,
    "json-object": c_json_object,
    "commit-ids": c_commit_ids,
    "artifact-shape": c_artifact_shape,
    "artifact-links": c_artifact_links,
    "sums-duplicates": c_sums_duplicates,
    "exact-set": c_exact_set,
    "checksums": c_checksums,
    "fork-commit": c_fork_commit,
    "fork-clean": c_fork_clean,
    "source-commit": c_source_commit,
    "probe": c_probe,
    "download-count": c_download_count,
    "dest-empty": c_dest_empty,
    "dest-symlink": c_dest_symlink,
    "dest-root-home": c_dest_root_home,
    "dest-pwd": c_dest_pwd,
    "dest-dir": c_dest_dir,
    "dest-parent": c_dest_parent,
    "rollback": c_rollback,
}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_check_holds(name: str, tmp_path: Path) -> None:
    CHECKS[name](tmp_path, HELPER)


def test_a_good_artifact_is_installed_over_an_old_tree(tmp_path: Path) -> None:
    dl = make(tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    r = install(HELPER, dl, dest)
    assert r.returncode == 0, r.stderr
    assert (dest / "python" / "m.py").read_text() == "x = 1\n"
    assert not (dest / "old.txt").exists()
    assert stat.S_IMODE((dest / "target" / "release" / "ninjask-probe").stat().st_mode) == 0o755
    assert not stages(tmp_path)


def test_the_wave_worker_is_made_executable(tmp_path: Path) -> None:
    """upload-artifact zips drop mode bits: the installer sets 0755 on the Python-free worker as on the probe."""
    dl = make(tmp_path)
    art = the(dl)
    worker = art / "ninjask" / "loop-py" / "bin" / "areneon-wave-worker"
    worker.parent.mkdir(parents=True)
    worker.write_text("worker\n")
    worker.chmod(0o644)
    write_sums(art)
    dest = tmp_path / "dest"
    r = install(HELPER, dl, dest)
    assert r.returncode == 0, r.stderr
    assert stat.S_IMODE((dest / "loop-py" / "bin" / "areneon-wave-worker").stat().st_mode) == 0o755


def test_a_worker_that_is_not_a_regular_file_is_refused(tmp_path: Path) -> None:
    dl = make(tmp_path)
    art = the(dl)
    worker = art / "ninjask" / "loop-py" / "bin" / "areneon-wave-worker"
    worker.parent.mkdir(parents=True)
    worker.mkdir()
    write_sums(art)
    r = install(HELPER, dl, tmp_path / "dest")
    assert r.returncode != 0
    assert "worker" in r.stderr


def test_a_json_stream_of_two_documents_is_refused(tmp_path: Path) -> None:
    dl = make(tmp_path)
    art = the(dl)
    doc = json.dumps({"fork_commit": FORK, "fork_clean": True})
    (art / "ninjask" / "build.json").write_text(doc + doc)
    write_sums(art)
    refused(install(HELPER, dl, tmp_path / "dest"), "cannot be read")


def test_a_quote_in_the_artifact_path_is_only_data(tmp_path: Path) -> None:
    nasty = tmp_path / 'it\'s "); process.exit(3); ("'
    nasty.mkdir()
    r = install(HELPER, make(nasty), tmp_path / "dest")
    assert r.returncode == 0, r.stderr


def test_sigint_while_copying_leaves_the_destination_alone(tmp_path: Path) -> None:
    dl = make(tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    p = subprocess.Popen(
        [
            sys.executable,
            "-I",
            str(HELPER),
            "install",
            "--download",
            str(dl),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--dest",
            str(dest),
        ],
        env={**os.environ, "FETCH_NM_TEST_HOOK": "copy:sleep"},
        stderr=subprocess.PIPE,
        text=True,
    )
    for _ in range(200):
        if stages(tmp_path):
            break
        time.sleep(0.05)
    assert stages(tmp_path)
    p.send_signal(signal.SIGINT)
    p.wait(timeout=10)
    assert p.returncode == 130
    assert (dest / "old.txt").read_text() == "old"
    assert not stages(tmp_path)


def test_signals_wait_for_the_swap(tmp_path: Path) -> None:
    """SIGINT between the two renames is held until the install is whole: the new tree is in place."""
    dl = make(tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "old.txt").write_text("old")
    p = subprocess.Popen(
        [
            sys.executable,
            "-I",
            str(HELPER),
            "install",
            "--download",
            str(dl),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--dest",
            str(dest),
        ],
        env={**os.environ, "FETCH_NM_TEST_HOOK": "swap_pause:sleep", "FETCH_NM_TEST_SLEEP": "2"},
        stderr=subprocess.PIPE,
        text=True,
    )
    for _ in range(200):  # until the old tree is aside
        if not dest.exists():
            break
        time.sleep(0.05)
    assert not dest.exists()
    p.send_signal(signal.SIGINT)
    p.wait(timeout=20)
    assert (dest / "build.json").is_file()
    assert not (dest / "old.txt").exists()
    assert not stages(tmp_path)


# ---- the shell script: finding the run (gh is a stub) ----

STUB = """#!/usr/bin/env bash
echo "$@" >> "$GH_LOG"
case "$1" in
  run)
    case "$2" in
      list) f=""; while [[ $# -gt 0 ]]; do [[ "$1" == --jq ]] && f="$2"; shift; done; jq -r "$f" "$GH_RUNS" ;;
      download) d=""; while [[ $# -gt 0 ]]; do [[ "$1" == --dir ]] && d="$2"; shift; done
                mkdir -p "$d"; cp -r "$GH_ARTIFACT"/. "$d"/ ;;
      view) echo success ;;
      watch) ;;
    esac ;;
  api) echo 1 ;;
  workflow) echo dispatched >> "$GH_LOG.dispatch"; exit "${GH_DISPATCH_RC:-1}" ;;
esac
"""


def shell_env(
    tmp: Path, runs: list[dict[str, object]], *, dispatch_rc: int = 1
) -> tuple[Path, dict[str, str], str]:
    repo = tmp / "repo"
    pin = repo / "packages" / "showdown-bridge" / "src"
    pin.mkdir(parents=True)
    (pin / "ninjask-pin.ts").write_text(f'export const PINNED_NINJASK_COMMIT = "{FORK}";\n')
    for cmd in (
        ["init", "-q"],
        ["config", "user.email", "t@t"],
        ["config", "user.name", "t"],
        ["add", "-A"],
    ):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "x"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "remote", "add", "origin", "https://github.com/o/r.git"],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    sha = head.stdout.strip()
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(STUB)
    (bin_dir / "gh").chmod(0o755)
    art_root = tmp / "art"
    art_root.mkdir()
    art = the(make(art_root, src=sha))
    (tmp / "runs.json").write_text(json.dumps(runs))
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GH_LOG": str(tmp / "gh.log"),
        "GH_RUNS": str(tmp / "runs.json"),
        "GH_ARTIFACT": str(art.parent),
        "GH_DISPATCH_RC": str(dispatch_rc),
        "FETCH_NM_POLLS": "1",
        "FETCH_NM_POLL_SECS": "0",
    }
    return repo, env, sha


def run_shell(
    script: Path, repo: Path, env: dict[str, str], dest: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), "HEAD", "--dest", str(dest)],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **env},
    )


OTHER = "e" * 40  # the head of a run of some other commit (a modified copy of the workflow)


def runs_for(
    sha: str, *, evil_sha: str = OTHER, evil_event: str = "workflow_dispatch"
) -> list[dict[str, object]]:
    title = f"native module @ {sha}"
    return [
        {
            "databaseId": 200,
            "displayTitle": title,
            "conclusion": "success",
            "headSha": evil_sha,
            "event": evil_event,
        },
        {
            "databaseId": 100,
            "displayTitle": title,
            "conclusion": "success",
            "headSha": sha,
            "event": "workflow_dispatch",
        },
    ]


def s_branch(tmp: Path, script: Path) -> None:
    """A run of another commit (a modified copy of the workflow) is never used; the one on this commit is."""
    repo, env, sha = shell_env(tmp, [])
    (tmp / "runs.json").write_text(json.dumps(runs_for(sha)))
    r = run_shell(script, repo, env, tmp / "dest")
    assert r.returncode == 0, r.stderr
    log = (tmp / "gh.log").read_text()
    assert "run download 100 " in log
    assert "run download 200" not in log


def s_event(tmp: Path, script: Path) -> None:
    repo, env, sha = shell_env(tmp, [])
    runs = runs_for(sha)
    runs[1]["event"] = "push"  # the run of this commit was not a dispatch: nothing usable remains
    runs[0]["headSha"] = OTHER
    (tmp / "runs.json").write_text(json.dumps(runs))
    r = run_shell(script, repo, env, tmp / "dest")
    assert r.returncode != 0
    assert (tmp / "gh.log.dispatch").exists(), "a fresh run must be dispatched"
    assert "run download" not in (tmp / "gh.log").read_text()


def s_poll(tmp: Path, script: Path) -> None:
    """After a dispatch, only a dispatch run of this commit with the title above the earlier ids counts."""
    repo, env, sha = shell_env(tmp, [], dispatch_rc=0)
    title = f"native module @ {sha}"
    (tmp / "runs.json").write_text(
        json.dumps(
            [
                {
                    "databaseId": 300,
                    "displayTitle": title,
                    "conclusion": "success",
                    "headSha": OTHER,
                    "event": "workflow_dispatch",
                }
            ]
        )
    )
    # a run of another commit is "newer" than nothing: the earlier max id (300) is not above itself
    env["GH_RUNS"] = str(tmp / "runs.json")
    r = run_shell(script, repo, env, tmp / "dest")
    assert r.returncode != 0
    assert "run download" not in (tmp / "gh.log").read_text()
    assert "predate" in r.stderr, (
        "the error says an older commit's workflow cannot be built this way"
    )


@pytest.mark.parametrize("case", [s_branch, s_event, s_poll])
def test_the_run_must_be_a_dispatch_on_this_commit(
    case: Callable[[Path, Path], None], tmp_path: Path
) -> None:
    case(tmp_path, SHELL)


def test_a_commit_off_main_is_fetched_with_a_warning(tmp_path: Path) -> None:
    """Only main's history is trusted by default: any other commit warns on stderr; one on origin/main does not."""
    repo, env, sha = shell_env(tmp_path, [])
    (tmp_path / "runs.json").write_text(json.dumps(runs_for(sha)[1:]))
    r = run_shell(SHELL, repo, env, tmp_path / "dest")
    assert r.returncode == 0, r.stderr
    assert "not an ancestor of origin/main" in r.stderr
    subprocess.run(
        ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", sha], check=True
    )
    r = run_shell(SHELL, repo, env, tmp_path / "dest2")
    assert r.returncode == 0, r.stderr
    assert "not an ancestor" not in r.stderr


def test_the_wave_extension_is_moved_beside_the_module(tmp_path: Path) -> None:
    """An artifact that carries ninjask/loop-py/ leaves it at <dest dir>/loop-py, not inside the module; one without is fine."""
    repo, env, sha = shell_env(tmp_path, [])
    art = Path(env["GH_ARTIFACT"]) / the(Path(env["GH_ARTIFACT"])).name
    loop = art / "ninjask" / "loop-py"
    (loop / "python").mkdir(parents=True)
    (loop / "python" / "areneon_loop_py.abi3.so").write_text("so\n")
    (loop / "build.json").write_text(json.dumps({"monorepo_commit": sha}))
    write_sums(art)
    (tmp_path / "runs.json").write_text(json.dumps(runs_for(sha)[1:]))
    stale = tmp_path / "loop-py"
    stale.mkdir()
    (stale / "old").write_text("old\n")
    r = run_shell(SHELL, repo, env, tmp_path / "ninjask")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "loop-py" / "python" / "areneon_loop_py.abi3.so").is_file()
    assert json.loads((tmp_path / "loop-py" / "build.json").read_text())["monorepo_commit"] == sha
    assert not (tmp_path / "loop-py" / "old").exists()
    assert not (tmp_path / "ninjask" / "loop-py").exists()
    (tmp_path / "plain").mkdir()
    plain_repo, plain_env, plain_sha = shell_env(tmp_path / "plain", [])
    (tmp_path / "plain" / "runs.json").write_text(json.dumps(runs_for(plain_sha)[1:]))
    r = run_shell(SHELL, plain_repo, plain_env, tmp_path / "plain" / "ninjask")
    assert r.returncode == 0, r.stderr
    assert "carries no wave host extension" in r.stderr
    assert not (tmp_path / "plain" / "loop-py").exists()


def test_shell_arguments_are_checked(tmp_path: Path) -> None:
    for args in (["--nope"], ["main", "--nope"], ["main", "--dest"], []):
        r = subprocess.run(
            ["bash", str(SHELL), *args], capture_output=True, text=True, check=False, cwd=tmp_path
        )
        assert r.returncode != 0


def _statement_lines(source: str, name: str) -> tuple[int, int]:
    tree = ast.parse(source)
    lines = source.splitlines()
    for node in ast.walk(tree):
        marked = isinstance(node, ast.Expr) and node.end_lineno is not None
        if marked and re.search(rf"# check:{re.escape(name)}\s*$", lines[node.end_lineno - 1]):  # type: ignore[attr-defined]
            return node.lineno, node.end_lineno  # type: ignore[attr-defined]
    raise AssertionError(name)


def test_each_check_is_tested(tmp_path: Path) -> None:
    """Replace each `# check:<name>` statement with `pass` in a copy: the test registered for it must go red."""
    text = HELPER.read_text()
    names = set(re.findall(r"# check:([a-z0-9-]+)\s*$", text, re.M))
    assert names == set(CHECKS), "every check has exactly one test"
    for name in sorted(names):
        first, last = _statement_lines(text, name)
        lines = text.splitlines()
        indent = re.match(r"\s*", lines[first - 1]).group(0)  # type: ignore[union-attr]
        mutated = tmp_path / f"{name}.py"
        mutated.write_text("\n".join([*lines[: first - 1], indent + "pass", *lines[last:]]) + "\n")
        work = tmp_path / f"w-{name}"
        work.mkdir()
        try:
            CHECKS[name](work, mutated)
        except Exception:  # a failed assertion or a crash of the mutated helper: both are red
            continue
        except pytest.skip.Exception:
            continue
        pytest.fail(f"the test of check:{name} still passes with the check deleted")


def test_the_run_filter_of_the_shell_is_tested(tmp_path: Path) -> None:
    """Drop the commit/event filter from a copy of the shell script: the stubbed-gh tests must go red."""
    text = SHELL.read_text()
    marker = "select($RUNS and "
    assert text.count(marker) == 2
    first = text.index(marker)
    second = text.index(marker, first + 1)
    cases = (s_branch, s_poll_listing)
    for i, at in enumerate((first, second)):
        d = tmp_path / f"m{i}"
        d.mkdir()
        mutated = text[:at] + "select(" + text[at + len(marker) :]
        (d / "fetch-native-module.sh").write_text(mutated)
        (d / "native_module_artifact.py").write_text(HELPER.read_text())
        w = d / "w"
        w.mkdir()
        try:
            cases[i](w, d / "fetch-native-module.sh")
        except AssertionError:
            continue
        pytest.fail(f"mutation {i} of the shell run filter was not caught")


def s_poll_listing(tmp: Path, script: Path) -> None:
    """The polling loop after a dispatch: a run of another commit that appears is not the dispatched one."""
    repo, env, sha = shell_env(tmp, [], dispatch_rc=0)
    title = f"native module @ {sha}"
    runs = [
        {
            "databaseId": 1,
            "displayTitle": "old",
            "conclusion": "success",
            "headSha": sha,
            "event": "push",
        }
    ]
    (tmp / "runs.json").write_text(json.dumps(runs))
    # the stub lists the same file before and after: add the evil run only once `workflow run` was called
    stub = (
        (tmp / "bin" / "gh")
        .read_text()
        .replace(
            "workflow) echo dispatched",
            f'workflow) cp {tmp}/after.json "$GH_RUNS"; echo dispatched',
        )
    )
    (tmp / "bin" / "gh").write_text(stub)
    runs.append(
        {
            "databaseId": 500,
            "displayTitle": title,
            "conclusion": "success",
            "headSha": OTHER,
            "event": "workflow_dispatch",
        }
    )
    (tmp / "after.json").write_text(json.dumps(runs))
    r = run_shell(script, repo, env, tmp / "dest")
    assert r.returncode != 0, r.stderr
    assert "run download" not in (tmp / "gh.log").read_text()
