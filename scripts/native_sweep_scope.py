"""Which native observation sweeps a CI run needs (ADR-033 section 3, #1591). Standard library only.

`python3 -I scripts/native_sweep_scope.py` reads the event from the environment, prints the
decision and, when GITHUB_OUTPUT is set, writes it there. Outputs:

  light     "true" when the light sweep runs: every run except an ordinary pull request whose diff
            holds nothing the sweep can read: documentation (`docs/**`, `*.md`), `db/`, `tests/`,
            `evaluation/` and the workspace packages the sweep's references do not depend on
            (#1530). The exclusions are short lists of what is known to be unread, never a list of
            reference paths, which could never be shown complete: a new package or directory runs
            the sweep until it is listed here (tests/scripts/test_native_sweep_scope.py)
  heavy     "true" when the heavy sweep is required of this run: a release pull request, that is
            any pull request that touches the `commit` set of ADR-033 section 7 (the two crates,
            `Cargo.lock`, `rust-toolchain.toml`, the root `Cargo.toml`), the corpus file or a
            regression recipe. The nightly run is the workflow's own schedule.
  reason    one line saying why

Fail closed: a pull request whose changed-file list cannot be had, or is empty, runs both.
A merge queue test pull request (a branch `trunk-merge/*`) always runs the light sweep and
the heavy one on a release diff, as any other pull request does.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The commit set of ADR-033 section 7 (`identity.COMMIT_SET`; the scope test keeps them equal).
COMMIT_PREFIXES = ("crates/areneon-observe-core/", "crates/areneon-observe/")
COMMIT_FILES = frozenset({"Cargo.lock", "rust-toolchain.toml", "Cargo.toml"})
CORPUS_FILE = "config/native-observation/bit-equality.json"
REGRESSIONS = "fixtures/native-observation/regressions/"


# What the sweep cannot read (#1530). The packages are the workspace packages that the TypeScript
# references of the sweep and the crates do not depend on (the test keeps this equal to the
# complement of ci_scope.NATIVE_SEEDS' dependencies).
UNREAD_PREFIXES = ("db/", "tests/", "evaluation/")
UNREAD_PACKAGES = frozenset(
    {
        "bot-client",
        "local-server",
        "private-team-store",
        "replay-view",
        "rules-importer",
        "rules-store",
    }
)
PACKAGE_FILE_DEPTH = 3


def is_documentation(path: str) -> bool:
    return path.startswith("docs/") or path.endswith(".md")


def is_unread(path: str) -> bool:
    """A path the light sweep cannot read: documentation or an unread directory or package."""
    if is_documentation(path) or path.startswith(UNREAD_PREFIXES):
        return True
    parts = path.split("/")
    if parts[0] != "packages" or len(parts) < PACKAGE_FILE_DEPTH or parts[1] not in UNREAD_PACKAGES:
        return False
    return not (len(parts) == PACKAGE_FILE_DEPTH and parts[2] == "package.json")


def is_release_path(path: str) -> bool:
    return (
        path in COMMIT_FILES
        or path == CORPUS_FILE
        or path.startswith(COMMIT_PREFIXES)
        or (path.startswith(REGRESSIONS) and path.endswith(".json"))
    )


def decide(event: str, changed: list[str] | None, head_ref: str = "") -> dict[str, str]:
    queue = head_ref.startswith("trunk-merge/")
    if event != "pull_request":
        return {
            "light": "true",
            "heavy": "false",
            "reason": f"event {event or 'unknown'}: the light sweep (the nightly run is heavy)",
        }
    if not changed:
        return {
            "light": "true",
            "heavy": "true",
            "reason": "changed-file list unavailable or empty: both sweeps",
        }
    light = queue or not all(is_unread(path) for path in changed)
    release = [path for path in changed if is_release_path(path)]
    reason = (
        f"release pull request: {release[0]}"
        if release
        else "light sweep"
        if light
        else "nothing the sweep reads: no sweep"
    )
    return {"light": str(light).lower(), "heavy": str(bool(release)).lower(), "reason": reason}


def changed_files(base: str, head: str) -> list[str] | None:
    if not base or not head:
        return None
    run = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base}...{head}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return [line for line in run.stdout.splitlines() if line] if run.returncode == 0 else None


def main() -> int:
    env = os.environ
    event = env.get("EVENT_NAME", "")
    try:
        changed = (
            changed_files(env.get("BASE_SHA", ""), env.get("HEAD_SHA", ""))
            if event == "pull_request"
            else None
        )
        result = decide(event, changed, env.get("HEAD_REF", ""))
    except Exception as error:  # fail closed on anything unexpected
        result = {
            "light": "true",
            "heavy": "true",
            "reason": f"scope could not be decided ({type(error).__name__})",
        }
    for key, value in result.items():
        print(f"{key}={value}")
    output = env.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            for key, value in result.items():
                handle.write(f"{key}={value}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
