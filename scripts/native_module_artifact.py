"""Verifies and installs the native module that the "Native module" workflow built (#1610).

Standard library only, run as `python -I scripts/native_module_artifact.py ...` by
scripts/fetch-native-module.sh. All trust decisions about a downloaded artifact are here: the
shell only finds and downloads it. Every check fails closed (any OSError is a refusal) and is
one statement ending in `# check:<name>`; tests/scripts/test_fetch_native_module.py replaces
each such statement with `pass` in a copy and requires its test to fail.

  install --download DIR --pinned FORK_COMMIT --sha COMMIT --dest DEST [--mkparent]

DIR is what `gh run download` made: exactly one native-module-* directory holding SHA256SUMS
and ninjask/. The artifact is installed at DEST only if SHA256SUMS lists exactly the regular
files under ninjask/ (as `<64 hex>  <path>` lines, ASCII, no repeat, plain names), every hash
matches (computed here), build.json names the clean pinned fork commit and SOURCE.json the
requested commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
COMPONENT = re.compile(r"[A-Za-z0-9_+-][A-Za-z0-9._+-]{0,127}")
PROBE = "ninjask/target/release/ninjask-probe"
WORKER = "ninjask/loop-py/bin/areneon-wave-worker"


class Refused(Exception):
    pass


def refuse(message: str) -> None:
    raise Refused(message)


def ensure(ok: bool, message: str) -> None:
    if not ok:
        raise Refused(message)


def hook(point: str) -> None:
    """A seam for the install tests: FETCH_NM_TEST_HOOK=<point>:<sleep|fail>."""
    spec = os.environ.get("FETCH_NM_TEST_HOOK", "")
    if spec.startswith(point + ":"):
        if spec.endswith(":sleep"):
            time.sleep(float(os.environ.get("FETCH_NM_TEST_SLEEP", "30")))
        elif spec.endswith(":fail"):
            raise OSError("test failure")


def safe_path(path: str) -> bool:
    parts = path.split("/")
    return parts[0] == "ninjask" and all(COMPONENT.fullmatch(p) for p in parts[1:])


def read_sums(art: Path) -> list[tuple[str, str]]:
    try:
        data = (art / "SHA256SUMS").read_bytes()
    except OSError:
        refuse("cannot read SHA256SUMS")
    ensure(b"\0" not in data, "SHA256SUMS holds a NUL byte")  # check:sums-nul
    ensure(bool(data.isascii()), "SHA256SUMS is not ASCII")  # check:sums-ascii
    ensure(bool(data.endswith(b"\n")), "SHA256SUMS must end with a newline")  # check:sums-newline
    entries = []
    for raw in data[:-1].split(b"\n"):
        m = re.fullmatch(rb"([0-9a-f]{64})  (.+)", raw)
        ensure(m is not None, "malformed SHA256SUMS line")  # check:sums-format
        assert m is not None  # narrowing only: the check above refuses
        path = m.group(2).decode("ascii")
        ensure(bool(safe_path(path)), "unsafe path in SHA256SUMS")  # check:sums-paths
        entries.append((m.group(1).decode("ascii"), path))
    return entries


def walk(root: Path, rel: str, files: list[str]) -> None:
    """Collects the files under root without following links; refuses all else."""
    ensure(
        bool(os.access(root, os.R_OK | os.X_OK)), "an unreadable directory in the artifact"
    )  # check:unreadable
    try:
        with os.scandir(root) as it:
            entries = list(it)
    except OSError:
        refuse("an unreadable directory could not be listed")
    for e in entries:
        ensure(
            bool(COMPONENT.fullmatch(e.name)), "unsafe path in the artifact"
        )  # check:artifact-names
        try:
            link, is_dir, is_file = (
                e.is_symlink(),
                e.is_dir(follow_symlinks=False),
                e.is_file(follow_symlinks=False),
            )
        except OSError:
            refuse("an unreadable entry in the artifact")
        ensure(not (link), "the artifact holds a symlink")  # check:symlink
        if is_dir:
            walk(Path(e.path), f"{rel}/{e.name}", files)
        elif is_file:
            files.append(f"{rel}/{e.name}")
        else:
            ensure(False, "the artifact holds a special file")  # check:special


def sha256_of(path: Path) -> str:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            ensure(bool(stat.S_ISREG(os.fstat(f.fileno()).st_mode)), "not a regular file")
            h = hashlib.sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            return h.hexdigest()
    except OSError:
        refuse("cannot read a file of the artifact")
    raise AssertionError  # unreachable


def read_json(path: Path) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        ensure(
            len(keys) == len(set(keys)), "a repeated key in a JSON file"
        )  # check:json-duplicates
        return dict(pairs)

    try:
        value = json.loads(path.read_bytes().decode("utf-8"), object_pairs_hook=no_duplicates)
    except (OSError, ValueError):
        refuse(
            "a JSON file of the artifact cannot be read"
        )  # one document only: trailing data is a ValueError
    ensure(
        bool(isinstance(value, dict)), "a JSON file of the artifact is not an object"
    )  # check:json-object
    document: dict[str, Any] = value
    return document


def verify(art: Path, pinned: str, sha: str) -> list[str]:
    """Returns the verified relative file paths; raises Refused."""
    ensure(
        not (not HEX40.fullmatch(pinned) or not HEX40.fullmatch(sha)), "bad commit id"
    )  # check:commit-ids
    try:
        top = sorted(e.name for e in os.scandir(art))
        top_ok = os.path.isdir(art) and not os.path.islink(art)
    except OSError:
        refuse("cannot read the artifact")
    ensure(
        not (not top_ok or top != ["SHA256SUMS", "ninjask"]), "not a native-module artifact"
    )  # check:artifact-shape
    ensure(
        not (os.path.islink(art / "SHA256SUMS") or os.path.islink(art / "ninjask")),
        "not a native-module artifact",
    )  # check:artifact-links
    entries = read_sums(art)
    listed = [p for _, p in entries]
    ensure(
        len(listed) == len(set(listed)), "SHA256SUMS lists a path twice"
    )  # check:sums-duplicates
    present: list[str] = []
    walk(art / "ninjask", "ninjask", present)
    ensure(
        sorted(listed) == sorted(present),
        "the files of the artifact are not exactly the files SHA256SUMS lists",
    )  # check:exact-set
    for digest, path in entries:
        ensure(
            sha256_of(art / path) == digest, "SHA256SUMS does not match the files"
        )  # check:checksums
    build, source = (
        read_json(art / "ninjask" / "build.json"),
        read_json(art / "ninjask" / "SOURCE.json"),
    )
    ensure(
        bool(isinstance(build.get("fork_commit"), str) and build["fork_commit"] == pinned),
        f"build.json does not name the pinned fork commit {pinned}",
    )  # check:fork-commit
    ensure(
        not (build.get("fork_clean") is not True), "build.json is not a clean build"
    )  # check:fork-clean
    ensure(
        bool(isinstance(source.get("monorepo_commit"), str) and source["monorepo_commit"] == sha),
        f"the artifact was built from another commit than {sha}",
    )  # check:source-commit
    ensure(not (PROBE not in present), "the artifact has no probe")  # check:probe
    return present


def check_dest(arg: str, mkparent: bool) -> Path:
    ensure(bool(arg), "empty destination")  # check:dest-empty
    stripped = arg.rstrip("/") or "/"
    ensure(
        not (os.path.islink(stripped)), "refusing a destination that is a symlink"
    )  # check:dest-symlink
    d = Path(os.path.realpath(stripped))
    here, home = os.path.realpath("."), os.path.realpath(os.environ.get("HOME", "/nonexistent"))
    ensure(str(d) not in ("/", home), f"refusing to replace {d}")  # check:dest-root-home
    ensure(
        not (here == str(d) or here.startswith(str(d) + os.sep)),
        "refusing to replace the working directory or one of its parents",
    )  # check:dest-pwd
    ensure(
        not (d.exists() and not d.is_dir()), "the destination exists and is not a directory"
    )  # check:dest-dir
    if mkparent:
        d.parent.mkdir(parents=True, exist_ok=True)
    ensure(bool(d.parent.is_dir()), f"the parent of {d} does not exist")  # check:dest-parent
    return d


def fsync_tree(root: Path) -> None:
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            fd = os.open(os.path.join(dirpath, n), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        fd = os.open(dirpath, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def install(art: Path, files: list[str], dest: Path) -> None:
    stage = Path(tempfile.mkdtemp(prefix=".native-module.", dir=dest.parent))
    old = stage / "old"
    swapped = False
    try:
        hook("copy")
        new = stage / "new"
        shutil.copytree(art / "ninjask", new, symlinks=True)
        fsync_tree(new)
        probe = new / PROBE.removeprefix("ninjask/")
        ensure(bool(stat.S_ISREG(os.lstat(probe).st_mode)), "the probe is not a regular file")
        os.chmod(probe, 0o755)
        # upload-artifact zips drop mode bits: the worker, when present, is made executable too.
        worker = new / WORKER.removeprefix("ninjask/")
        if os.path.lexists(worker):
            ensure(bool(stat.S_ISREG(os.lstat(worker).st_mode)), "the worker is not a regular file")
            os.chmod(worker, 0o755)
        # The swap is not interrupted: INT and TERM wait until both renames are done (or undone).
        mask = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, mask)
        try:
            had_old = os.path.lexists(dest)
            if had_old:
                os.rename(dest, old)
            try:
                hook("swap_pause")
                hook("swap_fail")
                os.rename(new, dest)
                swapped = True
            except BaseException:
                if had_old and not os.path.lexists(dest):
                    os.rename(old, dest)  # check:rollback
                raise
            fd = os.open(dest.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    assert swapped


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="native_module_artifact.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ins = sub.add_parser("install")
    ins.add_argument("--download", required=True)
    ins.add_argument("--pinned", required=True)
    ins.add_argument("--sha", required=True)
    ins.add_argument("--dest", required=True)
    ins.add_argument("--mkparent", action="store_true")
    args = ap.parse_args(argv)
    try:
        dest = check_dest(args.dest, args.mkparent)
        try:
            arts = [Path(args.download) / e.name for e in os.scandir(args.download)]
        except OSError:
            refuse("cannot read the download directory")
        ensure(
            not (len(arts) != 1 or not arts[0].name.startswith("native-module-")),
            "expected exactly one native-module artifact",
        )  # check:download-count
        files = verify(arts[0], args.pinned, args.sha)
        install(arts[0], files, dest)
    except Refused as e:
        print(f"fetch-native-module: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"fetch-native-module: could not install ({e.__class__.__name__})", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(f"installed native module for fork {args.pinned} at {dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
