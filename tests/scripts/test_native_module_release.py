"""scripts/native_module_release.py: the native module of a commit as a public Release, packed and installed.

The release holds a tarball of the verified artifact (the same files `native_module_artifact.py` checks) and a
manifest with its SHA-256. The install side takes no token and holds the same checks as the artifact path: the
tarball is checked against the manifest, extracted by rule, and the extracted artifact goes through
`native_module_artifact.verify` and `install` unchanged.
"""

# ruff: noqa: E501, PLR0912
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts import native_module_release as nmr

FORK = "a" * 40
SRC = "b" * 40
SCRIPT = Path(nmr.__file__)
WORKER = "ninjask/loop-py/bin/areneon-wave-worker"
EXT = "ninjask/loop-py/python/areneon_loop_py.abi3.so"


def make_artifact(root: Path, *, fork: str = FORK, src: str = SRC) -> Path:
    """root/dl/native-module-aaaaaaaa: what `gh run download` leaves. Returns root/dl."""
    dl = root / "dl"
    art = dl / f"native-module-{fork[:8]}"
    for rel, text in {
        "ninjask/python/ninjask/__init__.py": "x = 1\n",
        "ninjask/target/release/ninjask-probe": "probe\n",
        EXT: "ext\n",
        WORKER: "worker\n",
        "ninjask/loop-py/build.json": json.dumps({"fork_commit": fork}),
        "ninjask/build.json": json.dumps({"fork_commit": fork, "fork_clean": True}),
        "ninjask/SOURCE.json": json.dumps({"monorepo_commit": src}),
    }.items():
        path = art / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    files = sorted(p for p in (art / "ninjask").rglob("*") if p.is_file())
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(art).as_posix()}"
        for p in files
    ]
    (art / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return dl


def pack(tmp: Path, **kw: str) -> Path:
    dl = make_artifact(tmp / "src", **kw)
    out = tmp / "release"
    nmr.pack(dl, kw.get("fork", FORK), kw.get("src", SRC), out)
    return out


def release_dir_for(tmp: Path) -> Path:
    """A packed release laid out as a download base: <base>/native-module-<sha12>/<asset>."""
    out = pack(tmp)
    base = tmp / "base"
    (base / nmr.tag_of(SRC)).mkdir(parents=True)
    for f in out.iterdir():
        (base / nmr.tag_of(SRC) / f.name).write_bytes(f.read_bytes())
    return base


def rewrite_tarball(
    release: Path, members: list[tuple[tarfile.TarInfo, bytes | None]], *, fix_manifest: bool = True
) -> None:
    """Replaces the release's tarball by one with exactly these members, and (by default) its manifest's hash and size."""
    tar_path = release / nmr.asset_names(SRC)[0]
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for info, data in members:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    tar_path.write_bytes(buf.getvalue())
    if fix_manifest:
        manifest_path = release / nmr.asset_names(SRC)[1]
        manifest = json.loads(manifest_path.read_text())
        manifest["tarball_sha256"] = hashlib.sha256(buf.getvalue()).hexdigest()
        manifest["tarball_bytes"] = len(buf.getvalue())
        manifest_path.write_text(json.dumps(manifest, sort_keys=True))


def member(
    name: str, kind: bytes = tarfile.REGTYPE, data: bytes = b"x", link: str = ""
) -> tuple[tarfile.TarInfo, bytes | None]:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = link
    info.mode = 0o755 if kind == tarfile.DIRTYPE else 0o644
    if kind == tarfile.REGTYPE:
        info.size = len(data)
        return info, data
    return info, None


def install(release: Path, dest: Path, **kw: object) -> int:
    return int(
        nmr.main(
            [
                "install-release",
                "--release-dir",
                str(release),
                "--pinned",
                str(kw.get("pinned", FORK)),
                "--sha",
                str(kw.get("sha", SRC)),
                "--dest",
                str(dest),
                "--mkparent",
            ]
        )
    )


# ---- names ----


def test_the_tag_and_the_assets_are_named_for_the_commit() -> None:
    assert nmr.tag_of(SRC) == "native-module-" + SRC[:12]
    assert nmr.asset_names(SRC) == (
        f"native-module-{SRC[:12]}.tar.gz",
        f"native-module-{SRC[:12]}.manifest.json",
    )
    with pytest.raises(nmr.Refused, match="40 lowercase hex"):
        nmr.tag_of("abc")
    with pytest.raises(nmr.Refused, match="40 lowercase hex"):
        nmr.tag_of(SRC.upper())


# ---- pack ----


def test_pack_writes_a_tarball_and_a_manifest_with_the_hashes(tmp_path: Path) -> None:
    out = pack(tmp_path)
    tarball, manifest_name = nmr.asset_names(SRC)
    assert sorted(p.name for p in out.iterdir()) == sorted([tarball, manifest_name])
    manifest = json.loads((out / manifest_name).read_text())
    data = (out / tarball).read_bytes()
    assert manifest["format"] == "native-module-release/1"
    assert manifest["monorepo_commit"] == SRC
    assert manifest["fork_commit"] == FORK
    assert manifest["tarball"] == tarball
    assert manifest["tarball_sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["tarball_bytes"] == len(data)
    # the two files a run needs are named with their own hashes (the same as SHA256SUMS lists)
    assert manifest["files"][EXT] == hashlib.sha256(b"ext\n").hexdigest()
    assert manifest["files"][WORKER] == hashlib.sha256(b"worker\n").hexdigest()
    assert set(manifest) == {
        "files",
        "fork_commit",
        "format",
        "monorepo_commit",
        "tarball",
        "tarball_bytes",
        "tarball_sha256",
    }


def test_pack_is_deterministic_and_the_tarball_holds_only_plain_files(tmp_path: Path) -> None:
    first = pack(tmp_path / "one")
    second = pack(tmp_path / "two")
    name = nmr.asset_names(SRC)[0]
    assert (first / name).read_bytes() == (second / name).read_bytes()
    with tarfile.open(first / name) as tar:
        members = tar.getmembers()
    assert members, "the tarball is not empty"
    assert {m.type for m in members} <= {tarfile.REGTYPE, tarfile.DIRTYPE}
    assert {(m.mtime, m.uid, m.gid, m.uname, m.gname) for m in members} == {(0, 0, 0, "", "")}
    top = {m.name.split("/")[0] for m in members}
    assert top == {f"native-module-{FORK[:8]}"}
    names = [m.name for m in members]
    assert names == sorted(names)


@pytest.mark.parametrize(
    ("case", "words"),
    [
        ("source", "built from another commit"),
        ("fork", "pinned fork commit"),
        ("hash", "does not match"),
        ("extra", "exactly the files"),
        ("two", "exactly one native-module artifact"),
        ("none", "cannot read the download directory"),
    ],
)
def test_pack_refuses_what_the_artifact_install_refuses(
    tmp_path: Path, case: str, words: str
) -> None:
    dl = make_artifact(tmp_path / "src")
    art = next(dl.iterdir())
    pinned, sha = FORK, SRC
    if case == "source":
        sha = "c" * 40
    elif case == "fork":
        pinned = "d" * 40
    elif case == "hash":
        (art / "ninjask/python/ninjask/__init__.py").write_text("x = 2\n")
    elif case == "extra":
        (art / "ninjask/python/extra.py").write_text("y\n")
    elif case == "two":
        (dl / "native-module-bbbbbbbb").mkdir()
    elif case == "none":
        dl = tmp_path / "missing"
    with pytest.raises(nmr.Refused, match=words):
        nmr.pack(dl, pinned, sha, tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


# ---- install from a release directory ----


def test_install_release_round_trips_the_artifact_and_moves_the_extension(tmp_path: Path) -> None:
    release = pack(tmp_path)
    dest = tmp_path / "work" / ".tmp" / "ninjask"
    assert install(release, dest) == 0
    assert (dest / "python/ninjask/__init__.py").read_text() == "x = 1\n"
    probe = dest / "target/release/ninjask-probe"
    assert os.access(probe, os.X_OK)
    # the wave host's extension and the worker sit beside the module, where `make native-loop-py` puts them
    loop = dest.parent / "loop-py"
    assert (loop / "python/areneon_loop_py.abi3.so").read_text() == "ext\n"
    worker = loop / "bin/areneon-wave-worker"
    assert worker.read_text() == "worker\n"
    assert os.access(worker, os.X_OK)
    assert not (dest / "loop-py").exists()


def test_install_release_replaces_an_earlier_install(tmp_path: Path) -> None:
    release = pack(tmp_path)
    dest = tmp_path / "work" / "ninjask"
    dest.mkdir(parents=True)
    (dest / "stale").write_text("old")
    (dest.parent / "loop-py").mkdir()
    (dest.parent / "loop-py" / "stale").write_text("old")
    assert install(release, dest) == 0
    assert not (dest / "stale").exists()
    assert not (dest.parent / "loop-py" / "stale").exists()


def test_an_artifact_without_the_extension_installs_without_one(tmp_path: Path) -> None:
    dl = make_artifact(tmp_path / "src")
    art = next(dl.iterdir())
    for rel in (EXT, WORKER, "ninjask/loop-py/build.json"):
        (art / rel).unlink()
    (art / "ninjask/loop-py/python").rmdir()
    (art / "ninjask/loop-py/bin").rmdir()
    (art / "ninjask/loop-py").rmdir()
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(art).as_posix()}"
        for p in sorted((art / "ninjask").rglob("*"))
        if p.is_file()
    ]
    (art / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    out = tmp_path / "release"
    manifest = nmr.pack(dl, FORK, SRC, out)
    assert manifest["files"] == {}
    dest = tmp_path / "work" / "ninjask"
    assert install(out, dest) == 0
    assert not (dest.parent / "loop-py").exists()


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ("tamper", "does not match the manifest"),
        ("short", "does not match the manifest"),
        ("sha", "another commit"),
        ("pinned", "pinned fork commit"),
        ("format", "not a native-module release manifest"),
        ("name", "names another tarball"),
        ("fork", "another fork commit"),
        ("keys", "not a native-module release manifest"),
        ("dup", "repeated key"),
        ("notjson", "cannot be read"),
        ("array", "not an object"),
        ("missing", "cannot read"),
        ("huge", "too large"),
    ],
)
def test_install_release_refuses_a_release_that_is_not_the_one_asked_for(
    tmp_path: Path, change: str, words: str
) -> None:
    release = pack(tmp_path)
    tarball, manifest_name = nmr.asset_names(SRC)
    manifest = json.loads((release / manifest_name).read_text())
    kw: dict[str, str] = {}
    text: str | None = None
    if change == "tamper":
        data = bytearray((release / tarball).read_bytes())
        data[-12] ^= 1
        (release / tarball).write_bytes(bytes(data))
    elif change == "short":
        (release / tarball).write_bytes((release / tarball).read_bytes()[:-1])
    elif change == "sha":
        kw["sha"] = "c" * 40
        manifest_name = nmr.asset_names("c" * 40)[1]
        (release / nmr.asset_names(SRC)[1]).rename(release / manifest_name)
        (release / tarball).rename(release / nmr.asset_names("c" * 40)[0])
    elif change == "pinned":
        kw["pinned"] = "d" * 40
    elif change == "format":
        manifest["format"] = "native-module-release/2"
        text = json.dumps(manifest)
    elif change == "name":
        manifest["tarball"] = "other.tar.gz"
        text = json.dumps(manifest)
    elif change == "fork":
        manifest["fork_commit"] = "e" * 40
        text = json.dumps(manifest)
    elif change == "keys":
        manifest["extra"] = 1
        text = json.dumps(manifest)
    elif change == "dup":
        text = '{"format": "native-module-release/1", "format": "native-module-release/1"}'
    elif change == "notjson":
        text = "{"
    elif change == "array":
        text = "[]"
    elif change == "missing":
        (release / tarball).unlink()
    elif change == "huge":
        manifest["tarball_bytes"] = nmr.MAX_TARBALL_BYTES + 1
        text = json.dumps(manifest)
    if text is not None:
        (release / manifest_name).write_text(text)
    dest = tmp_path / "work" / "ninjask"
    rc = nmr.main(
        [
            "install-release",
            "--release-dir",
            str(release),
            "--pinned",
            kw.get("pinned", FORK),
            "--sha",
            kw.get("sha", SRC),
            "--dest",
            str(dest),
            "--mkparent",
        ]
    )
    assert rc == 1
    assert not dest.exists()


def test_a_refusal_names_a_rule_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = pack(tmp_path)
    (release / nmr.asset_names(SRC)[0]).write_bytes(b"not a tarball")
    assert install(release, tmp_path / "work" / "ninjask") == 1
    err = capsys.readouterr().err
    assert err.startswith("native-module-release: ")
    assert str(tmp_path) not in err


@pytest.mark.parametrize(
    ("bad", "words"),
    [
        ("link", "only plain files"),
        ("hard", "only plain files"),
        ("fifo", "only plain files"),
        ("absolute", "unsafe path"),
        ("dotdot", "unsafe path"),
        ("odd", "unsafe path"),
        ("outside", "not a native-module artifact"),
        ("twice", "twice"),
    ],
)
def test_a_tarball_member_that_is_not_a_plain_file_in_the_artifact_is_refused(
    tmp_path: Path, bad: str, words: str
) -> None:
    release = pack(tmp_path)
    top = f"native-module-{FORK[:8]}"
    members = [member(top, tarfile.DIRTYPE), member(f"{top}/SHA256SUMS", data=b"")]
    if bad == "link":
        members.append(member(f"{top}/ninjask", tarfile.SYMTYPE, link="/etc"))
    elif bad == "hard":
        members.append(member(f"{top}/h", tarfile.LNKTYPE, link=f"{top}/SHA256SUMS"))
    elif bad == "fifo":
        members.append(member(f"{top}/f", tarfile.FIFOTYPE))
    elif bad == "absolute":
        members.append(member("/etc/passwd"))
    elif bad == "dotdot":
        members.append(member(f"{top}/../x"))
    elif bad == "odd":
        members.append(member(f"{top}/a b"))
    elif bad == "outside":
        members.append(member("elsewhere/file"))
    elif bad == "twice":
        members.append(member(f"{top}/SHA256SUMS", data=b""))
    rewrite_tarball(release, members)
    assert install(release, tmp_path / "work" / "ninjask") == 1


def test_a_tarball_whose_contents_fail_the_artifact_checks_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The extracted artifact goes through `native_module_artifact.verify`: a file the sums do not list is refused there."""
    release = pack(tmp_path)
    top = f"native-module-{FORK[:8]}"
    sums = b"0" * 64 + b"  ninjask/build.json\n"
    members = [
        member(top, tarfile.DIRTYPE),
        member(f"{top}/SHA256SUMS", data=sums),
        member(f"{top}/ninjask", tarfile.DIRTYPE),
        member(f"{top}/ninjask/build.json", data=b"{}"),
    ]
    rewrite_tarball(release, members)
    assert install(release, tmp_path / "work" / "ninjask") == 1
    assert "SHA256SUMS does not match" in capsys.readouterr().err


def test_a_tarball_over_the_size_limit_when_unpacked_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    release = pack(tmp_path)
    monkeypatch.setattr(nmr, "MAX_UNPACKED_BYTES", 10)
    assert install(release, tmp_path / "work" / "ninjask") == 1
    assert "unpacks to more than" in capsys.readouterr().err
    monkeypatch.setattr(nmr, "MAX_UNPACKED_BYTES", 1 << 40)
    monkeypatch.setattr(nmr, "MAX_MEMBERS", 2)
    assert install(release, tmp_path / "work" / "ninjask") == 1


def test_the_destination_rules_of_the_artifact_install_hold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = pack(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    old = os.environ.get("HOME")
    os.environ["HOME"] = str(home)
    try:
        assert install(release, home) == 1
    finally:
        if old is not None:
            os.environ["HOME"] = old
    assert "refusing to replace" in capsys.readouterr().err


# ---- fetch ----


def test_fetch_downloads_the_two_assets_over_file_urls_and_installs(tmp_path: Path) -> None:
    base = release_dir_for(tmp_path)
    dest = tmp_path / "work" / "ninjask"
    rc = nmr.main(
        [
            "fetch",
            "--base-url",
            base.as_uri(),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--dest",
            str(dest),
            "--mkparent",
        ]
    )
    assert rc == 0
    assert (dest / "python/ninjask/__init__.py").is_file()
    assert (dest.parent / "loop-py/bin/areneon-wave-worker").is_file()


def test_fetch_takes_the_pinned_fork_commit_from_a_checkout(tmp_path: Path) -> None:
    base = release_dir_for(tmp_path)
    root = tmp_path / "checkout"
    pin = root / "packages/showdown-bridge/src/ninjask-pin.ts"
    pin.parent.mkdir(parents=True)
    pin.write_text(f'export const PINNED_NINJASK_COMMIT = "{FORK}";\n')
    dest = tmp_path / "work" / "ninjask"
    rc = nmr.main(
        [
            "fetch",
            "--base-url",
            base.as_uri(),
            "--root",
            str(root),
            "--sha",
            SRC,
            "--dest",
            str(dest),
            "--mkparent",
        ]
    )
    assert rc == 0
    assert nmr.pinned_from_checkout(root) == FORK


def test_the_pinned_commit_of_a_checkout_must_be_there(tmp_path: Path) -> None:
    with pytest.raises(nmr.Refused, match="no PINNED_NINJASK_COMMIT"):
        nmr.pinned_from_checkout(tmp_path)
    pin = tmp_path / "packages/showdown-bridge/src/ninjask-pin.ts"
    pin.parent.mkdir(parents=True)
    pin.write_text('export const PINNED_NINJASK_COMMIT = "short";\n')
    with pytest.raises(nmr.Refused, match="no PINNED_NINJASK_COMMIT"):
        nmr.pinned_from_checkout(tmp_path)


def test_fetch_needs_a_pin_from_somewhere(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc = nmr.main(
        ["fetch", "--base-url", tmp_path.as_uri(), "--sha", SRC, "--dest", str(tmp_path / "d")]
    )
    assert rc == 1
    assert "--pinned or --root" in capsys.readouterr().err


@pytest.mark.parametrize(
    "url", ["http://example.invalid/x", "ftp://example.invalid/x", "/tmp/x", "https://"]
)
def test_fetch_takes_only_https_or_file_urls(
    tmp_path: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = nmr.main(
        ["fetch", "--base-url", url, "--pinned", FORK, "--sha", SRC, "--dest", str(tmp_path / "d")]
    )
    assert rc == 1
    assert "https or file URL" in capsys.readouterr().err


def test_fetch_of_a_commit_with_no_release_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = nmr.main(
        [
            "fetch",
            "--base-url",
            tmp_path.as_uri(),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--dest",
            str(tmp_path / "d"),
        ]
    )
    assert rc == 1
    assert "no native-module release for this commit" in capsys.readouterr().err
    assert not (tmp_path / "d").exists()


def test_fetch_refuses_a_download_over_the_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = release_dir_for(tmp_path)
    monkeypatch.setattr(nmr, "MAX_TARBALL_BYTES", 10)
    rc = nmr.main(
        [
            "fetch",
            "--base-url",
            base.as_uri(),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--dest",
            str(tmp_path / "d"),
            "--mkparent",
        ]
    )
    assert rc == 1
    assert "too large" in capsys.readouterr().err


# ---- the command line, as the notebook and the shell run it ----


def test_the_script_runs_isolated_and_loads_the_artifact_checks_by_path(tmp_path: Path) -> None:
    dl = make_artifact(tmp_path / "src")
    out = tmp_path / "release"
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "pack",
            "--download",
            str(dl),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert run.returncode == 0, run.stderr
    dest = tmp_path / "work" / "ninjask"
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "install-release",
            "--release-dir",
            str(out),
            "--pinned",
            FORK,
            "--sha",
            SRC,
            "--dest",
            str(dest),
            "--mkparent",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert run.returncode == 0, run.stderr
    assert (dest / "python/ninjask/__init__.py").is_file()
    bad = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "nothing"], capture_output=True, text=True, check=False
    )
    assert bad.returncode == 2


def test_an_interrupt_is_exit_130(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(nmr, "pack", boom)
    assert (
        nmr.main(
            [
                "pack",
                "--download",
                str(tmp_path),
                "--pinned",
                FORK,
                "--sha",
                SRC,
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 130
    )


def test_an_unreadable_file_is_a_refusal_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = pack(tmp_path)
    tarball = release / nmr.asset_names(SRC)[0]
    tarball.unlink()
    tarball.mkdir()  # reading a directory is an OSError
    assert install(release, tmp_path / "work" / "ninjask") == 1
    assert "native-module-release: " in capsys.readouterr().err
