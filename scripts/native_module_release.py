"""The native module of a commit as a public GitHub Release, packed by CI and installed with no token.

Standard library only, run as `python3 -I scripts/native_module_release.py ...`.

  pack            --download DIR --pinned FORK_COMMIT --sha COMMIT --out DIR
  install-release --release-dir DIR --pinned FORK_COMMIT --sha COMMIT --dest DEST [--mkparent]
  fetch           --base-url URL (--pinned FORK_COMMIT | --root CHECKOUT) --sha COMMIT --dest DEST [--mkparent]

`pack` is what the "Native module release" workflow runs: DIR is what `gh run download` made of a "Native module"
run of this commit (one native-module-* directory). The artifact goes through the same checks as an install from
the artifact (`native_module_artifact.verify`: exact file set, hashes, the clean pinned fork commit, the requested
commit), and only then is written as a deterministic tarball plus a manifest with its SHA-256. `fetch` downloads
`<base>/native-module-<sha12>/<asset>` (https, or a file URL for tests), checks the tarball against the manifest,
extracts it by rule (plain files and directories, plain names, a size and member limit), and hands the extracted
artifact to `native_module_artifact.verify` and `install` unchanged. The wave host's extension and the worker, which
ride in the artifact as `ninjask/loop-py/`, are moved beside the module at `<dest>/../loop-py`, the layout
`make native-loop-py` makes. Every refusal is a sentence naming a rule; no path or value of a private place is printed.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any

HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
FORMAT = "native-module-release/1"
MANIFEST_KEYS = frozenset(
    {
        "files",
        "fork_commit",
        "format",
        "monorepo_commit",
        "tarball",
        "tarball_bytes",
        "tarball_sha256",
    }
)
#: The two files a run of the wave needs from the artifact, named with their own hashes in the manifest.
WAVE_FILES = (
    "ninjask/loop-py/python/areneon_loop_py.abi3.so",
    "ninjask/loop-py/bin/areneon-wave-worker",
)
MAX_TARBALL_BYTES = 2 << 30
MAX_MANIFEST_BYTES = 1 << 20
MAX_UNPACKED_BYTES = 6 << 30
MAX_MEMBERS = 20000
DEFAULT_BASE = "https://github.com/piglor/areneon/releases/download"


class Refused(Exception):
    """A rule the release or the request does not meet."""


def _load_artifact() -> ModuleType:
    """`native_module_artifact.py` beside this file, loaded by path (isolated mode puts no script directory on sys.path)."""
    path = Path(__file__).resolve().with_name("native_module_artifact.py")
    spec = importlib.util.spec_from_file_location("native_module_artifact_checks", path)
    if spec is None or spec.loader is None:
        raise Refused("the artifact checks cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ARTIFACT = _load_artifact()
COMPONENT = ARTIFACT.COMPONENT


def tag_of(sha: str) -> str:
    if not HEX40.fullmatch(sha):
        raise Refused("a commit is 40 lowercase hex digits")
    return f"native-module-{sha[:12]}"


def asset_names(sha: str) -> tuple[str, str]:
    """(tarball, manifest) asset names of a commit's release."""
    tag = tag_of(sha)
    return f"{tag}.tar.gz", f"{tag}.manifest.json"


def _artifact_dir(download: Path) -> Path:
    try:
        entries = [Path(download) / e.name for e in os.scandir(download)]
    except OSError:
        raise Refused("cannot read the download directory") from None
    if len(entries) != 1 or not entries[0].name.startswith("native-module-"):
        raise Refused("expected exactly one native-module artifact")
    return entries[0]


def _verified(art: Path, pinned: str, sha: str) -> list[str]:
    try:
        files: list[str] = ARTIFACT.verify(art, pinned, sha)
    except ARTIFACT.Refused as exc:
        raise Refused(str(exc)) from None
    return files


def _tarinfo(name: str, *, directory: bool, size: int = 0) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
    info.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
    info.mode = 0o755 if directory else 0o644
    info.size = 0 if directory else size
    return info


def pack(download: Path, pinned: str, sha: str, out: Path) -> dict[str, Any]:
    """Verifies the artifact and writes its release assets into `out` (created); returns the manifest."""
    tarball_name, manifest_name = asset_names(sha)
    art = _artifact_dir(download)
    _verified(art, pinned, sha)
    top = art.name
    entries = sorted(art.rglob("*"), key=lambda p: p.relative_to(art).as_posix())
    raw = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        tar.addfile(_tarinfo(top, directory=True))
        for source in entries:
            name = f"{top}/{source.relative_to(art).as_posix()}"
            if source.is_dir():
                tar.addfile(_tarinfo(name, directory=True))
            else:
                data = source.read_bytes()
                tar.addfile(_tarinfo(name, directory=False, size=len(data)), io.BytesIO(data))
    data = raw.getvalue()
    sums = {line[66:]: line[:64] for line in (art / "SHA256SUMS").read_text().splitlines()}
    manifest = {
        "format": FORMAT,
        "monorepo_commit": sha,
        "fork_commit": pinned,
        "tarball": tarball_name,
        "tarball_bytes": len(data),
        "tarball_sha256": hashlib.sha256(data).hexdigest(),
        "files": {path: sums[path] for path in WAVE_FILES if path in sums},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / tarball_name).write_bytes(data)
    (out / manifest_name).write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n")
    return manifest


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise Refused("a repeated key in the manifest")
    return dict(pairs)


def read_manifest(path: Path, pinned: str, sha: str) -> dict[str, Any]:
    """The manifest of this commit's release, held to its format and to the commits asked for."""
    try:
        if path.stat().st_size > MAX_MANIFEST_BYTES:
            raise Refused("the manifest is too large")
        value = json.loads(path.read_bytes().decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (OSError, ValueError):
        raise Refused("the manifest cannot be read") from None
    if not isinstance(value, dict):
        raise Refused("the manifest is not an object")
    manifest: dict[str, Any] = value
    ok = (
        set(manifest) == MANIFEST_KEYS
        and manifest["format"] == FORMAT
        and isinstance(manifest["files"], dict)
        and isinstance(manifest["tarball"], str)
        and isinstance(manifest["tarball_bytes"], int)
        and not isinstance(manifest["tarball_bytes"], bool)
        and isinstance(manifest["tarball_sha256"], str)
        and HEX64.fullmatch(manifest["tarball_sha256"]) is not None
    )
    if not ok:
        raise Refused("not a native-module release manifest")
    if manifest["monorepo_commit"] != sha:
        raise Refused("the manifest is of another commit than the one asked for")
    if manifest["fork_commit"] != pinned:
        raise Refused(
            f"the manifest names another fork commit than the pinned fork commit {pinned}"
        )
    if manifest["tarball"] != asset_names(sha)[0]:
        raise Refused("the manifest names another tarball than this commit's")
    if not 0 < manifest["tarball_bytes"] <= MAX_TARBALL_BYTES:
        raise Refused("the tarball is too large or empty")
    return manifest


def _unpack(tarball: Path, into: Path, fork: str) -> Path:
    """Extracts the tarball into `into` by rule and returns the artifact directory (`native-module-<fork8>`)."""
    top = f"native-module-{fork[:8]}"
    seen: set[str] = set()
    total = 0
    try:
        with tarfile.open(tarball, "r:gz") as tar:
            count = 0
            for info in tar:
                count += 1
                if count > MAX_MEMBERS:
                    raise Refused("the tarball holds too many entries")
                if not (info.isreg() or info.isdir()):
                    raise Refused("the tarball may hold only plain files and directories")
                parts = info.name.split("/")
                if not all(COMPONENT.fullmatch(p) for p in parts):
                    raise Refused("unsafe path in the tarball")
                if parts[0] != top:
                    raise Refused("not a native-module artifact")
                if info.name in seen:
                    raise Refused("the tarball lists a path twice")
                seen.add(info.name)
                target = into.joinpath(*parts)
                if info.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                total += info.size
                if total > MAX_UNPACKED_BYTES:
                    raise Refused(f"the tarball unpacks to more than {MAX_UNPACKED_BYTES} bytes")
                source = tar.extractfile(info)
                if source is None:
                    raise Refused("the tarball holds an unreadable file")
                target.parent.mkdir(parents=True, exist_ok=True)
                with source, target.open("xb") as handle:
                    shutil.copyfileobj(source, handle)
    except (tarfile.TarError, EOFError, gzip.BadGzipFile):
        raise Refused("the tarball cannot be read") from None
    return into / top


def _relocate_loop_py(dest: Path) -> bool:
    """Moves `<dest>/loop-py` beside the module (`make native-loop-py`'s layout); removes an older one. True if one moved."""
    loop_dest = dest.parent / "loop-py"
    shutil.rmtree(loop_dest, ignore_errors=True)
    inside = dest / "loop-py"
    if inside.is_dir():
        shutil.move(str(inside), str(loop_dest))
        return True
    return False


def install_release(release: Path, pinned: str, sha: str, dest_arg: str, mkparent: bool) -> Path:
    """Checks the release's manifest and tarball, unpacks, verifies and installs the module at `dest_arg`."""
    tarball_name, manifest_name = asset_names(sha)
    try:
        dest: Path = ARTIFACT.check_dest(dest_arg, mkparent)
    except ARTIFACT.Refused as exc:
        raise Refused(str(exc)) from None
    manifest = read_manifest(release / manifest_name, pinned, sha)
    tarball = release / tarball_name
    digest = hashlib.sha256()
    size = 0
    try:
        with tarball.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                size += len(block)
                digest.update(block)
    except OSError:
        raise Refused("cannot read the tarball") from None
    if size != manifest["tarball_bytes"] or digest.hexdigest() != manifest["tarball_sha256"]:
        raise Refused("the tarball does not match the manifest")
    with tempfile.TemporaryDirectory(prefix=".native-release.", dir=dest.parent) as scratch:
        art = _unpack(tarball, Path(scratch), pinned)
        files = _verified(art, pinned, sha)
        try:
            ARTIFACT.install(art, files, dest)
        except ARTIFACT.Refused as exc:
            raise Refused(str(exc)) from None
    if _relocate_loop_py(dest):
        print(f"installed the wave host's extension at {dest.parent / 'loop-py'}", file=sys.stderr)
    else:
        print("this release carries no wave host extension", file=sys.stderr)
    return dest


def pinned_from_checkout(root: Path) -> str:
    """The pinned fork commit of a checkout (`PINNED_NINJASK_COMMIT` in packages/showdown-bridge/src/ninjask-pin.ts)."""
    try:
        text = (root / "packages/showdown-bridge/src/ninjask-pin.ts").read_text()
    except OSError:
        text = ""
    found = re.search(r'PINNED_NINJASK_COMMIT = "([0-9a-f]{40})"', text)
    if found is None:
        raise Refused("no PINNED_NINJASK_COMMIT in the checkout")
    return found[1]


def _download(url: str, target: Path, limit: int) -> None:
    parts = urllib.parse.urlparse(url)
    if not ((parts.scheme == "https" and parts.netloc) or (parts.scheme == "file" and parts.path)):
        raise Refused("the base URL is not an https or file URL")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as handle:
            size = 0
            for block in iter(lambda: response.read(1 << 20), b""):
                size += len(block)
                if size > limit:
                    raise Refused("a release asset is too large")
                handle.write(block)
    except (urllib.error.URLError, FileNotFoundError):
        raise Refused(
            "no native-module release for this commit (dispatch the Native module release workflow on it)"
        ) from None


def fetch(base_url: str, pinned: str, sha: str, dest_arg: str, mkparent: bool) -> Path:
    """Downloads the two assets of the commit's release (no token) and installs them."""
    tarball_name, manifest_name = asset_names(sha)
    base = f"{base_url.rstrip('/')}/{tag_of(sha)}"
    with tempfile.TemporaryDirectory(prefix="native-release-") as scratch:
        directory = Path(scratch)
        _download(f"{base}/{manifest_name}", directory / manifest_name, MAX_MANIFEST_BYTES)
        manifest = read_manifest(directory / manifest_name, pinned, sha)
        _download(
            f"{base}/{tarball_name}",
            directory / tarball_name,
            min(MAX_TARBALL_BYTES, manifest["tarball_bytes"]),
        )
        return install_release(directory, pinned, sha, dest_arg, mkparent)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="native_module_release.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack")
    pk.add_argument("--download", required=True)
    pk.add_argument("--pinned", required=True)
    pk.add_argument("--sha", required=True)
    pk.add_argument("--out", required=True)
    for name in ("install-release", "fetch"):
        sp = sub.add_parser(name)
        sp.add_argument("--sha", required=True)
        sp.add_argument("--dest", required=True)
        sp.add_argument("--mkparent", action="store_true")
        if name == "install-release":
            sp.add_argument("--release-dir", required=True)
            sp.add_argument("--pinned", required=True)
        else:
            sp.add_argument("--base-url", default=DEFAULT_BASE)
            sp.add_argument("--pinned")
            sp.add_argument("--root")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "pack":
            pack(Path(args.download), args.pinned, args.sha, Path(args.out))
        elif args.cmd == "install-release":
            install_release(Path(args.release_dir), args.pinned, args.sha, args.dest, args.mkparent)
            print(f"installed native module for fork {args.pinned} at {args.dest}", file=sys.stderr)
        else:
            if args.pinned is None and args.root is None:
                raise Refused("give --pinned or --root")
            pinned = (
                args.pinned if args.pinned is not None else pinned_from_checkout(Path(args.root))
            )
            fetch(args.base_url, pinned, args.sha, args.dest, args.mkparent)
            print(f"installed native module for fork {pinned} at {args.dest}", file=sys.stderr)
    except Refused as exc:
        print(f"native-module-release: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f"native-module-release: could not complete ({exc.__class__.__name__})", file=sys.stderr
        )
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
