"""The files of a directory, flushed to disk and hashed by a process of its own.

A generation's files are final when its play has returned, and there are thousands of them. Hashing
them when the generation is committed keeps the next one waiting; hashing them in the learner's
process would take the interpreter from the update. So this module is also a program, run by its
path and with the standard library alone: it starts in a moment and holds nothing of the run.

An early hash is used only for a file that is still the one that was hashed: the same file, length
and times of its last write and last change (``seen``; no program can set the second one back).
Everything else is hashed when the generation is committed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

#: A file is hashed when its last change is at least this old: a second change so soon after the
#: first could leave it the same time.
RECENT_NS = 1_000_000_000
#: How long the commit waits for the process. It had the whole update to finish.
TAKE_SECONDS = 30.0
#: What a file was when it was hashed, and its SHA-256.
Known = dict[str, tuple[tuple[int, ...], str]]


def seen(stat: os.stat_result) -> tuple[int, ...]:
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def hash_files(root: Path, recent_ns: int) -> Known:
    """Flush and hash every file under ``root``; one that cannot be read or is written meanwhile is
    left out. A file that changed a moment ago is waited for."""
    out: Known = {}
    for directory, _, names in os.walk(root):
        for name in names:
            path = os.path.join(directory, name)
            try:
                with open(path, "rb") as handle:
                    age = time.time_ns() - os.fstat(handle.fileno()).st_ctime_ns
                    if age < recent_ns:
                        time.sleep(min(recent_ns, recent_ns - age) / 1e9)
                    before = os.fstat(handle.fileno())
                    now = time.time_ns()
                    os.fsync(handle.fileno())
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    after = os.fstat(handle.fileno())
            except OSError:
                continue
            if seen(before) == seen(after) and now - after.st_ctime_ns >= recent_ns:
                out[Path(path).relative_to(root).as_posix()] = (seen(after), digest)
    return out


class TreeHash:
    """``hash_files`` of a directory, begun now in another process."""

    def __init__(self, root: Path) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        command = [sys.executable, "-I", __file__, str(root), str(RECENT_NS)]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
        except OSError:  # then the commit hashes everything
            return

    def take(self) -> Known:
        """What it found; nothing if it failed or does not answer."""
        if self.process is None:
            return {}
        try:
            answer, _ = self.process.communicate(timeout=TAKE_SECONDS)
            if self.process.returncode != 0:
                return {}
            return {
                name: (tuple(was), digest) for name, (was, digest) in json.loads(answer).items()
            }
        except (subprocess.TimeoutExpired, ValueError):
            return {}

    def close(self) -> None:
        """End it; safe at any time, and twice."""
        if self.process is None:
            return
        self.process.kill()
        self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()


if __name__ == "__main__":
    json.dump(hash_files(Path(sys.argv[1]), int(sys.argv[2])), sys.stdout)
