"""Decide how much of the test suite a CI run needs (#1601). Standard library only.

`python scripts/ci_scope.py` reads the event from the environment, prints the decision
and, when GITHUB_OUTPUT is set, writes it there. Outputs:

  full      "true" when every test runs and every coverage threshold is enforced on the
            whole suite; "false" for an affected-only pull request run
  ts        "true" when the TypeScript tests run (always true when full)
  py        "true" when the Python tests run (always true when full)
  ts_args   affected-only: the vitest path filters ("packages/a/ packages/b/"), else empty
  ts_cov    affected-only: the coverage include globs of the changed packages, else empty
  superseded  "true" when a push run's commit is no longer the head of main (#1702): every flag
            below is then "false" and the suite's jobs skip, because the merge queue tested that
            commit and the run on main's latest commit runs the whole suite
  reason    one line saying why

and one flag per job that used to run on every pull request (#1530), "true" when this run
needs it: `ts_static`, `py_static`, `rust`, `ninjask`, `database`, `importer`, `licences`.
They are decided from the paths alone, apart from the test scope above: a shared root can
run the whole test suite and still leave the Rust jobs out. The jobs with no flag (the
secret scan, osv, the PokePaste guard, DCO) read the whole tree and run every time.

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


# The jobs that a pull request can skip (#1530); `ci` in ci.yml reads the same names from the scope
# outputs.
JOBS = ("ts_static", "py_static", "rust", "ninjask", "database", "importer", "licences")
ALL_JOBS = frozenset(JOBS)

# The workspace packages the native jobs (the root Cargo workspace, the Ninjask job and the native
# sweep) read: the TypeScript references they run and the packages the crates name, plus everything
# those depend on (not what depends on them). tests/scripts/test_ci_scope.py keeps this equal to the
# references found in the tree.
NATIVE_SEEDS = frozenset(
    {"showdown-bridge", "native-engine-bridge", "team-dataset", "schema", "public-state"}
)
# The packages the rules store and importer jobs run, with their dependencies.
DATABASE_SEEDS = frozenset({"rules-store", "rules-importer"})
RULES_RELEASES = "fixtures/rules-releases/"

# The root files whose change needs every job: the toolchains, the lockfiles, the manifests and the
# repository settings.
ROOT_ALL_FILES = (
    ".editorconfig",
    ".gitattributes",
    ".gitignore",
    ".gitmodules",
    ".nvmrc",
    ".pre-commit-config.yaml",
    ".python-version",
    "Makefile",
    "package.json",
    "pnpm-lock.yaml",
    "pnpm-workspace.yaml",
    "pyproject.toml",
    "rust-toolchain.toml",
    "uv.lock",
)
# Root files and what a change to each needs. A root file that is not here runs every job
# (tests/scripts/test_ci_job_scope.py holds every tracked root file to being listed, so a new one is
# a reviewed decision).
ROOT_FILE_JOBS: dict[str, frozenset[str]] = {
    **dict.fromkeys(ROOT_ALL_FILES, ALL_JOBS),
    "eslint.config.js": frozenset({"ts_static", "ninjask"}),
    "tsconfig.base.json": frozenset({"ts_static", "ninjask"}),
    "tsconfig.json": frozenset({"ts_static", "ninjask"}),
    "vitest.config.ts": frozenset({"ts_static", "ninjask"}),
    "Cargo.toml": frozenset({"rust", "ninjask"}),
    "Cargo.lock": frozenset({"rust", "ninjask"}),
    "clippy.toml": frozenset({"rust", "ninjask"}),
    "deny.toml": frozenset({"rust", "ninjask"}),
    # Read by the always-run jobs only (secret scan, osv, PokePaste guard).
    ".gitleaks.toml": frozenset(),
    "osv-scanner.toml": frozenset(),
    ".pokepaste-guard-allow": frozenset(),
}
# Top-level directories and what a change under each needs. A directory that is not here runs every
# job.
DIR_JOBS: dict[str, frozenset[str]] = {
    ".agents": frozenset({"ninjask"}),
    ".claude": frozenset({"ninjask"}),
    "crates": frozenset({"rust", "ninjask"}),
    "config": frozenset({"ts_static", "rust", "ninjask"}),
    "fixtures": frozenset({"ts_static", "rust", "ninjask"}),
    "rules": frozenset({"ts_static", "rust", "ninjask", "database", "importer"}),
    "evaluation": frozenset({"ts_static", "ninjask"}),
    "db": frozenset({"database", "importer", "ninjask", "licences"}),
    "docs": frozenset(),
    "ml": frozenset({"py_static", "rust", "ninjask"}),
    # Notebooks are linted by ruff (py_static) and read by no other job.
    "notebooks": frozenset({"py_static"}),
    "tests": frozenset({"py_static", "rust", "ninjask"}),
    # Throwaway experiment code: linted and type-checked, read by no other job.
    "spike": frozenset({"py_static", "ts_static"}),
}
# Every job runs for these top-level directories and files: the workflows, the pins, the toolchains
# and the scripts the jobs call.
ALL_DIRS = frozenset({".github", "vendor", "scripts"})
LICENCE_MANIFESTS = frozenset({"package.json", "pyproject.toml", "uv.lock", "pnpm-lock.yaml"})
TS_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".cjs", ".mjs")


_COMPOSE = re.compile(r"(docker-)?compose(\..+)?\.ya?ml", re.IGNORECASE)


def is_image_recipe(name: str) -> bool:
    """A file the CUDA separation guard of `make licences` reads.

    The same rule as `check_cuda_separation._is_image_recipe`, widened to every name that
    starts like a recipe (a test holds the two together): a recipe it misses would skip
    `licences` on a pull request.
    """
    lower = name.lower()
    return (
        lower.startswith(("dockerfile", "containerfile"))
        or lower.endswith((".dockerfile", ".containerfile"))
        or bool(_COMPOSE.fullmatch(name))
    )


def dependencies(seeds: frozenset[str], graph: dict[str, set[str]]) -> set[str]:
    """The seeds and everything they depend on, transitively."""
    out = set(seeds & set(graph))
    todo = list(out)
    while todo:
        for dep in graph.get(todo.pop(), set()):
            if dep not in out:
                out.add(dep)
                todo.append(dep)
    return out


def package_jobs(parts: list[str], graph: dict[str, set[str]]) -> set[str]:
    """The jobs a change under `packages/` needs: a package's own checks, and those that read it."""
    manifest = len(parts) == PACKAGE_FILE_DEPTH and parts[2] in PACKAGE_SHARED_FILES
    if parts[1] not in graph or manifest:
        return set(ALL_JOBS)
    # The Ninjask job's source scans (isolation, pool readers) walk every package.
    jobs = {"ts_static", "ninjask"}
    if parts[1] == "schema":
        jobs.add("py_static")
    if parts[1] in dependencies(NATIVE_SEEDS, graph):
        jobs |= {"rust", "ninjask"}
    if parts[1] in dependencies(DATABASE_SEEDS, graph):
        jobs |= {"database", "importer"}
    return jobs


def path_jobs(path: str, graph: dict[str, set[str]]) -> set[str]:
    """The jobs a change to this one path needs. Anything not understood needs all of them."""
    parts = path.split("/")
    jobs: set[str] = set()
    if parts[-1] in LICENCE_MANIFESTS or is_image_recipe(parts[-1]):
        jobs.add("licences")
    if path.endswith(".py"):
        jobs.add("py_static")
    if path.endswith(TS_SUFFIXES):
        jobs.add("ts_static")
    if len(parts) == 1:
        if path in ROOT_FILE_JOBS:
            return jobs | ROOT_FILE_JOBS[path]
        return set(ALL_JOBS)
    top = parts[0]
    if top in ALL_DIRS:
        return set(ALL_JOBS)
    if top == "packages":
        return jobs | package_jobs(parts, graph)
    if top not in DIR_JOBS:
        return set(ALL_JOBS)
    jobs |= DIR_JOBS[top]
    if path.startswith(RULES_RELEASES):
        jobs |= {"database", "importer"}
    return jobs


def job_flags(changed: list[str], graph: dict[str, set[str]]) -> dict[str, str]:
    """The per-job flags of a pull request: a job runs when any changed path needs it."""
    needed: set[str] = set()
    for path in changed:
        if path in INERT_FILES or path.startswith(INERT_PREFIXES):
            continue
        needed |= path_jobs(path, graph)
    return {job: str(job in needed).lower() for job in JOBS}


def main_head(ls_remote: str) -> str:
    """The commit on the `refs/heads/main` line of `git ls-remote` output, else empty."""
    for line in ls_remote.splitlines():
        sha, _, ref = line.partition("\t")
        if ref.strip() == "refs/heads/main" and sha:
            return sha
    return ""


def is_superseded(event: str, sha: str, head: str) -> bool:
    """A push run behind main's head; without a head (lookup failed) it is not superseded."""
    return event == "push" and bool(head) and bool(sha) and sha != head


def superseded_result() -> dict[str, str]:
    return {
        "full": "false",
        "ts": "false",
        "py": "false",
        "ts_args": "",
        "ts_cov": "",
        **{job: "false" for job in JOBS},
        "superseded": "true",
        "reason": "superseded push: main has moved on, the merge queue tested this commit",
    }


def full(reason: str) -> dict[str, str]:
    return {
        "full": "true",
        "ts": "true",
        "py": "true",
        "ts_args": "",
        "ts_cov": "",
        **{job: "true" for job in JOBS},
        "superseded": "false",
        "reason": reason,
    }


def decide(
    event: str,
    head_ref: str,
    changed: list[str] | None,
    graph: dict[str, set[str]],
    superseded: bool = False,
) -> dict[str, str]:
    """`decide_tests` and the job flags; only an ordinary pull request or a superseded push skip."""
    if superseded:
        return superseded_result()
    result = decide_tests(event, head_ref, changed, graph)
    if event != "pull_request" or head_ref.startswith("trunk-merge/") or not changed:
        return result
    return {**result, **job_flags(changed, graph)}


def decide_tests(  # noqa: PLR0911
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
        **{job: "false" for job in JOBS},
        "superseded": "false",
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
        superseded = is_superseded(
            event, env.get("GITHUB_SHA", ""), main_head(env.get("MAIN_LS_REMOTE", ""))
        )
        result = decide(event, env.get("HEAD_REF", ""), changed, workspace(), superseded)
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
