"""Deterministic split of the tests over CI shards. Standard library only.

`python scripts/ci_shard.py files I N` prints the pytest arguments of shard I (1 based) of N,
one per line: test files, node ids of heavy items, and `--deselect=ID` for an item that runs in
another shard. The split is a pure function of the file tree and the measured seconds in
`scripts/ci_pytest_weights.json` (rebuilt from CI's junit files by `scripts/ci_pytest_weights.py`):
units in descending seconds, each to the shard with the least seconds so far (ties: the lowest
shard).

`python scripts/ci_shard.py check N [DIR]` proves the pytest shards are a partition:
every test file and every scheduled item is run by exactly one shard (and, with DIR, that the
lists the shards actually ran, `shard-*.txt` in DIR, are exactly the planned ones), so nothing
is silently skipped.

`python scripts/ci_shard.py vitest-files I N TOTAL.json` prints the vitest files of shard I of N
from the whole list (`vitest list --filesOnly --json`), balanced by the measured seconds in
`scripts/ci_vitest_weights.json`.

`python scripts/ci_shard.py check-vitest TOTAL.json DIR N [RESULTS.json]` does the same
for the vitest shards: their `vitest list --filesOnly --json` lists against the whole
suite's, and (with RESULTS) the merged JSON results against both.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_ROOT = "tests"
# pytest's default `python_files`; pyproject sets only `testpaths`.
FILES_ARGS = 4
VITEST_ARGS = 5
CHECK_ARGS = 3
PATTERNS = ("test_*.py", "*_test.py")


def collect_files(root: Path = ROOT) -> list[str]:
    found: set[str] = set()
    for pattern in PATTERNS:
        for path in (root / TEST_ROOT).rglob(pattern):
            if "__pycache__" not in path.parts and path.is_file():
                found.add(path.relative_to(root).as_posix())
    return sorted(found)


PYTEST_WEIGHTS = ROOT / "scripts" / "ci_pytest_weights.json"
# A test file the pytest weights do not know yet counts as this many seconds: the mean of
# the files added between two refreshes.
NEW_PYTEST_FILE_SECONDS = 17
DESELECT = "--deselect="


def load_pytest_weights() -> dict[str, dict[str, int]]:
    loaded: dict[str, dict[str, int]] = json.loads(PYTEST_WEIGHTS.read_text())
    return {"files": loaded.get("files", {}), "items": loaded.get("items", {})}


def _item_file(item: str) -> str:
    return item.split("::", 1)[0]


def shards(
    count: int, root: Path = ROOT, weights: dict[str, dict[str, int]] | None = None
) -> list[list[str]]:
    """The pytest arguments of each shard: test files, balanced by measured seconds.

    `weights` (default: scripts/ci_pytest_weights.json) holds `files`, the seconds of a test
    file without its `items`, and `items`, node ids that are scheduled on their own (the heavy
    parametrizations of a file). Units go longest first to the lightest shard (ties: the lowest
    shard), so the plan is a pure function of the file tree and the weights. A file whose item
    runs in another shard carries `--deselect=ITEM` for it; an item in its file's shard is run by
    the file. A file the weights do not know counts NEW_PYTEST_FILE_SECONDS.
    """
    if count < 1:
        raise ValueError("shard count must be at least 1")
    known = load_pytest_weights() if weights is None else weights
    every = collect_files(root)
    present = set(every)
    items = {i: sec for i, sec in known["items"].items() if _item_file(i) in present}
    units: dict[str, int] = {
        name: known["files"].get(name, NEW_PYTEST_FILE_SECONDS) for name in every
    }
    units.update(items)
    bins: list[list[str]] = [[] for _ in range(count)]
    load = [0] * count
    where: dict[str, int] = {}
    for name in sorted(units, key=lambda u: (-units[u], u)):
        index = min(range(count), key=lambda i: (load[i], i))
        bins[index].append(name)
        load[index] += units[name]
        where[name] = index
    for item in sorted(items):
        home = where[_item_file(item)]
        if where[item] == home:
            bins[home].remove(item)
        else:
            bins[home].append(DESELECT + item)
    return [sorted(b) for b in bins]


def _units_run(entries: list[str], items_of: dict[str, set[str]]) -> list[str]:
    """What one shard's arguments run: files (less their deselected items) and items."""
    deselected = {e.removeprefix(DESELECT) for e in entries if e.startswith(DESELECT)}
    ran: list[str] = []
    for entry in entries:
        if entry.startswith(DESELECT):
            continue
        ran.append(entry)
        if "::" not in entry:
            ran += sorted(items_of.get(entry, set()) - deselected)
    return ran


def check(
    count: int,
    ran_dir: Path | None,
    root: Path = ROOT,
    weights: dict[str, dict[str, int]] | None = None,
) -> list[str]:
    """Problems found; an empty list means a partition (and, with ran_dir, what ran).

    The partition is over the test files and the scheduled items: each runs in exactly one shard.
    """
    problems: list[str] = []
    known = load_pytest_weights() if weights is None else weights
    planned = shards(count, root, known)
    every = collect_files(root)
    items_of: dict[str, set[str]] = {}
    for item in known["items"]:
        if _item_file(item) in every:
            items_of.setdefault(_item_file(item), set()).add(item)
    wanted = set(every) | {i for found in items_of.values() for i in found}
    seen: dict[str, int] = {}
    for i, entries in enumerate(planned, 1):
        for name in _units_run(entries, items_of):
            if name in seen:
                problems.append(f"{name} is in shards {seen[name]} and {i}")
            seen[name] = i
    for name in sorted(wanted - set(seen)):
        problems.append(f"{name} is in no shard")
    if not every:
        problems.append("no test file found")
    if ran_dir is not None:
        for i, entries in enumerate(planned, 1):
            ran_file = ran_dir / f"shard-{i}.txt"
            if not ran_file.is_file():
                problems.append(f"shard {i} recorded no list of the files it ran")
                continue
            ran = sorted(line for line in ran_file.read_text().splitlines() if line)
            if ran != entries:
                problems.append(f"shard {i} ran another list than the planned one")
    return problems


def _vitest_files(path: Path, root: Path) -> set[str]:
    """Test files in a `vitest list --filesOnly --json` file, relative to the repository."""
    entries = json.loads(path.read_text())
    return {Path(e["file"]).resolve().relative_to(root.resolve()).as_posix() for e in entries}


def check_vitest(  # noqa: PLR0913, PLR0917
    total: Path,
    shard_dir: Path,
    count: int,
    results: Path | None,
    root: Path = ROOT,
    allow_empty: bool = False,
) -> list[str]:
    """The vitest shards partition the listed files, and (with results) every one reported."""
    problems: list[str] = []
    every = _vitest_files(total, root)
    if not every and not allow_empty:
        problems.append("no vitest file listed")
    seen: dict[str, int] = {}
    for i in range(1, count + 1):
        listed = shard_dir / f"shard-{i}.json"
        if not listed.is_file():
            problems.append(f"vitest shard {i} recorded no list of its files")
            continue
        for name in sorted(_vitest_files(listed, root)):
            if name in seen:
                problems.append(f"{name} is in vitest shards {seen[name]} and {i}")
            seen[name] = i
    problems += [f"{name} is in no vitest shard" for name in sorted(every - set(seen))]
    problems += [
        f"{name} is listed by a shard but not in the whole suite"
        for name in sorted(set(seen) - every)
    ]
    if results is not None:
        ran = {
            Path(r["name"]).resolve().relative_to(root.resolve()).as_posix()
            for r in json.loads(results.read_text())["testResults"]
        }
        problems += [f"{name} reported no result" for name in sorted(every - ran)]
        problems += [f"{name} reported a result but is not listed" for name in sorted(ran - every)]
    return problems


WEIGHTS = ROOT / "scripts" / "ci_vitest_weights.json"
# A test file the weights do not know yet counts as this many seconds: a new one, and every file
# of the private team package, which no other file may name (its packaging test scans for it).
NEW_FILE_SECONDS = 15


def vitest_shards(
    files: list[str], count: int, weights: dict[str, int] | None = None
) -> list[list[str]]:
    """Vitest files over `count` shards by measured duration (longest first, to the lightest shard).

    A pure function of the file list and the committed weights (seconds per file, from a full run;
    refresh them when the shards drift apart), so a file moves only when the list or weights change.
    """
    if count < 1:
        raise ValueError("shard count must be at least 1")
    known = json.loads(WEIGHTS.read_text()) if weights is None else weights
    bins: list[list[str]] = [[] for _ in range(count)]
    load = [0] * count
    for name in sorted(files, key=lambda f: (-known.get(f, NEW_FILE_SECONDS), f)):
        index = min(range(count), key=lambda i: (load[i], i))
        bins[index].append(name)
        load[index] += known.get(name, NEW_FILE_SECONDS)
    return [sorted(b) for b in bins]


def main(argv: list[str]) -> int:
    try:
        if len(argv) == FILES_ARGS and argv[1] == "files":
            index, count = int(argv[2]), int(argv[3])
            if not 1 <= index <= count:
                raise ValueError("shard index must be within 1..N")
            print("\n".join(shards(count)[index - 1]))
            return 0
        if len(argv) in (CHECK_ARGS, CHECK_ARGS + 1) and argv[1] == "check":
            problems = check(int(argv[2]), Path(argv[3]) if len(argv) == CHECK_ARGS + 1 else None)
            for problem in problems:
                print(f"ci_shard: {problem}", file=sys.stderr)
            return 1 if problems else 0
        if len(argv) == FILES_ARGS + 1 and argv[1] == "vitest-files":
            index, count = int(argv[2]), int(argv[3])
            if not 1 <= index <= count:
                raise ValueError("shard index must be within 1..N")
            listed = sorted(_vitest_files(Path(argv[4]), ROOT))
            print("\n".join(vitest_shards(listed, count)[index - 1]))
            return 0
        if len(argv) in (VITEST_ARGS, VITEST_ARGS + 1) and argv[1] == "check-vitest":
            problems = check_vitest(
                Path(argv[2]),
                Path(argv[3]),
                int(argv[4]),
                Path(argv[5]) if len(argv) == VITEST_ARGS + 1 else None,
                allow_empty=os.environ.get("CI_ALLOW_EMPTY_VITEST") == "1",
            )
            for problem in problems:
                print(f"ci_shard: {problem}", file=sys.stderr)
            return 1 if problems else 0
    except (ValueError, OSError, KeyError) as error:
        print(f"ci_shard: {error}", file=sys.stderr)
        return 2
    print(
        "usage: ci_shard.py files I N | check N [DIR] | vitest-files I N TOTAL"
        " | check-vitest TOTAL DIR N [RESULTS]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
