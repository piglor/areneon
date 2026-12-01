"""Decide how much of the test suite a CI run needs (#1601). Standard library only.

`python scripts/ci_scope.py` reads the event from the environment, prints the decision
and, when GITHUB_OUTPUT is set, writes it there. Outputs:

  full      "true" when every test runs and every coverage threshold is enforced on the
            whole suite; "false" for an affected-only pull request run
  ts        "true" when the TypeScript tests run (always true when full)
  py        "true" when the Python tests run (always true when full)
  ts_args   affected-only: the vitest path filters ("packages/a/ packages/b/"), else empty
  ts_cov    affected-only: the coverage include globs of the changed packages, else empty
  reason    one line saying why

Fail closed: anything that is not clearly a small, understood pull request change is
`full`. That is: a push, a manual run, a merge queue run (merge_group, or a pull request
from a `trunk-merge/*` branch), a changed-file list that cannot be had or is empty, a
shared root (lockfiles, workflows, schemas, configs, fixtures, vendor pins, ...) and any
path this file does not know. The decision for an affected-only run is a function of the
paths alone; coverage thresholds then apply to the changed packages' sources, which the
affected tests (the changed packages and everything that depends on them) cover.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Packages that the Python tests read (a path `packages/<name>` in tests/ or scripts/); a change in
# one of them runs the Python tests. tests/scripts/test_ci_scope.py keeps this list equal to the
# references found in the tree, so it cannot go stale.
PYTHON_READS = frozenset(
    {
        "bot-client",
        "native-engine-bridge",
        "opponent-model",
        "public-state",
        "replay-view",
        "rules-importer",
        "schema",
        "showdown-bridge",
        "team-dataset",
    }
)

# Top-level paths and files whose change can touch any test: the whole suite runs.
SHARED_ROOTS = (
    ".github/workflows/",
    ".github/dependabot.yml",
    "config/",
    "db/",
    "docs/",
    "evaluation/",
    "fixtures/",
    "ml/",
    "rules/",
    "scripts/",
    "vendor/",
    "packages/schema/",
)
SHARED_FILES = frozenset(
    {
        ".editorconfig",
        ".gitattributes",
        ".gitignore",
        ".gitleaks.toml",
        ".gitmodules",
        ".nvmrc",
        ".pokepaste-guard-allow",
        ".pre-commit-config.yaml",
        ".python-version",
        "Makefile",
        "eslint.config.js",
        "osv-scanner.toml",
        "package.json",
        "pnpm-lock.yaml",
        "pnpm-workspace.yaml",
        "pyproject.toml",
        "tsconfig.base.json",
        "tsconfig.json",
        "uv.lock",
        "vitest.config.ts",
    }
)
# Paths no test reads and no gate runs on: a change to only these runs nothing extra.
INERT_FILES = frozenset(
    {
        ".github/CODEOWNERS",
        "AGENTS.md",
        "CLAUDE.md",
        "CONTEXT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "NOTICE",
        "README.md",
        "SECURITY.md",
    }
)
INERT_PREFIXES = (".github/ISSUE_TEMPLATE/",)

# packages/<name>/<file> is the shallowest package path; these files move the whole workspace:
PACKAGE_FILE_DEPTH = 3
PACKAGE_SHARED_FILES = frozenset({"package.json"})


# A relative import of another package's files (`from "../../pkg/src/x.ts"`) is a dependency no
# manifest declares: it makes the importing package's tests cover the other package's sources.
SOURCE_IMPORT = re.compile(r"""(?:from|import)\s*\(?\s*["'](?:\.\./)+([a-z][a-z0-9-]*)/""")
SOURCE_DIRS = ("src", "test", "testing", "scripts")


def imported_packages(root: Path, directory: str, known: set[str]) -> set[str]:
    """Workspace packages whose files this package imports by relative path."""
    found: set[str] = set()
    for sub in SOURCE_DIRS:
        for path in (root / "packages" / directory / sub).rglob("*.ts"):
            if "node_modules" in path.parts:
                continue
            found |= set(SOURCE_IMPORT.findall(path.read_text(encoding="utf-8")))
    return (found & known) - {directory}


def workspace(root: Path = ROOT) -> dict[str, set[str]]:
    """Package directory name -> directory names of the workspace packages it depends on.

    A dependency is a manifest entry or a relative import of the other package's files: the
    opponent-model tests exercise showdown-bridge's damage and speed checks without declaring it,
    and a scoped run must still run them.
    """
    names: dict[str, str] = {}
    manifests: dict[str, dict[str, object]] = {}
    for manifest in sorted((root / "packages").glob("*/package.json")):
        data = json.loads(manifest.read_text())
        manifests[manifest.parent.name] = data
        names[str(data["name"])] = manifest.parent.name
    graph: dict[str, set[str]] = {}
    for directory, data in manifests.items():
        deps: set[str] = set()
        for key in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
            section = data.get(key, {})
            assert isinstance(section, dict)
            deps |= {names[d] for d in section if d in names}
        graph[directory] = deps | imported_packages(root, directory, set(manifests))
    return graph


def dependents(changed: set[str], graph: dict[str, set[str]]) -> set[str]:
    """The changed packages and everything that depends on one, transitively."""
    out = set(changed)
    grew = True
    while grew:
        grew = False
        for name, deps in graph.items():
            if name not in out and deps & out:
                out.add(name)
                grew = True
    return out


def full(reason: str) -> dict[str, str]:
    return {
        "full": "true",
        "ts": "true",
        "py": "true",
        "ts_args": "",
        "ts_cov": "",
        "reason": reason,
    }


def decide(  # noqa: PLR0911
    event: str,
    head_ref: str,
    changed: list[str] | None,
    graph: dict[str, set[str]],
) -> dict[str, str]:
    if event != "pull_request":
        return full(f"event {event or 'unknown'} runs everything")
    if head_ref.startswith("trunk-merge/"):
        return full("merge queue test pull request runs everything")
    if not changed:
        return full("changed-file list unavailable or empty")
    packages: set[str] = set()
    py = False
    for path in changed:
        if path in INERT_FILES or path.startswith(INERT_PREFIXES):
            continue
        if path in SHARED_FILES or path.startswith(SHARED_ROOTS):
            return full(f"shared root changed: {path}")
        parts = path.split("/")
        if parts[0] == "packages" and len(parts) >= PACKAGE_FILE_DEPTH and parts[1] in graph:
            if parts[2] in PACKAGE_SHARED_FILES and len(parts) == PACKAGE_FILE_DEPTH:
                return full(f"package manifest changed: {path}")
            packages.add(parts[1])
            py = py or parts[1] in PYTHON_READS
        elif parts[0] == "tests" and len(parts) > 1:
            py = True
        else:
            return full(f"unknown path: {path}")
    affected = dependents(packages, graph)
    py = py or bool(affected & PYTHON_READS)
    ts = bool(affected)
    ordered = sorted(affected)
    cov = [
        f"packages/{p}/{d}"
        for p in sorted(packages)
        for d in ("src/**", "testing/**", "web/**/*.cjs")
    ]
    return {
        "full": "false",
        "ts": str(ts).lower(),
        "py": str(py).lower(),
        "ts_args": " ".join(f"packages/{p}/" for p in ordered),
        "ts_cov": " ".join(cov),
        "reason": f"affected only: changed {sorted(packages)}, tests of {ordered}"
        if ts or py
        else "no test affected by this change",
    }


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
    if run.returncode != 0:
        return None
    return [line for line in run.stdout.splitlines() if line]


def main() -> int:
    env = os.environ
    try:
        event = env.get("EVENT_NAME", "")
        changed = (
            changed_files(env.get("BASE_SHA", ""), env.get("HEAD_SHA", ""))
            if event == "pull_request"
            else None
        )
        result = decide(event, env.get("HEAD_REF", ""), changed, workspace())
    except Exception as error:  # fail closed on anything unexpected
        result = full(f"scope could not be decided ({type(error).__name__})")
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
