"""The root Cargo workspace's coverage gate, split over CI shards and merged (the 90% floor).

``make rust-cover`` runs ``cargo llvm-cov`` over the whole workspace in one process. CI runs it in
shards, each a set of the workspace's test targets, and merges their line coverage:

* ``shard N`` runs the targets of shard N (``cargo llvm-cov --no-report``) and writes the lcov file
  ``target/lcov-shard-N.info``;
* ``check`` proves the shards partition the workspace's test targets (a new test binary falls into
  the last shard, which takes everything the others do not name);
* ``merge FILE...`` unions the shards' lcov files (a line is covered when any shard ran it) and
  enforces the floors the single run enforced: the total of lines at least ``--min`` percent, and
  each source file of ``crates/`` at least ``--min`` percent (``check_rust_coverage.py``'s rule).

The heavy test binaries have a shard each, by measured time; the last shard takes the libraries,
the binaries and every other test.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.check_rust_coverage import below_floor

#: The integration test targets that have a shard to themselves (each takes a quarter of an hour or
#: more under coverage).
HEAVY: tuple[str, ...] = ("rows_wave", "sheet_rows", "belief_blocks", "encoder_tensors")
SHARDS = len(HEAVY) + 1


def selectors(shard: int, tests: list[str]) -> list[str]:
    """The ``cargo test`` target selectors of shard ``shard`` (1-based) given every integration test
    target name."""
    if not 1 <= shard <= SHARDS:
        raise ValueError(f"shard {shard} is not one of 1..{SHARDS}")
    if shard <= len(HEAVY):
        return ["--test", HEAVY[shard - 1]]
    out = ["--lib", "--bins"]
    for name in sorted(set(tests) - set(HEAVY)):
        out += ["--test", name]
    return out


def partition_problem(tests: list[str]) -> str | None:
    """None when every integration test target is in exactly one shard and every heavy one exists,
    else why not."""
    missing = [name for name in HEAVY if name not in tests]
    if missing:
        return (
            f"the heavy test targets {missing} do not exist (rename them in scripts/rust_cover.py)"
        )
    seen: dict[str, int] = {}
    for shard in range(1, SHARDS + 1):
        picked = selectors(shard, tests)
        names = [picked[i + 1] for i, flag in enumerate(picked) if flag == "--test"]
        for name in names:
            if name in seen:
                return f"the test target {name} is in shards {seen[name]} and {shard}"
            seen[name] = shard
    left = sorted(set(tests) - set(seen))
    return f"the test targets {left} are in no shard" if left else None


def test_targets(metadata: dict[str, Any]) -> list[str]:
    """The names of the integration test targets of the workspace members in ``cargo metadata``
    output."""
    members = set(metadata["workspace_members"])
    return sorted(
        {
            target["name"]
            for package in metadata["packages"]
            if package["id"] in members
            for target in package["targets"]
            if "test" in target["kind"]
        }
    )


def workspace_tests() -> list[str]:
    out = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return test_targets(json.loads(out))


def parse_lcov(text: str) -> dict[str, dict[int, int]]:
    """``{file: {line: hits}}`` of one lcov file."""
    files: dict[str, dict[int, int]] = {}
    current: dict[int, int] | None = None
    for raw in text.splitlines():
        if raw.startswith("SF:"):
            current = files.setdefault(raw[3:], {})
        elif raw.startswith("DA:") and current is not None:
            line, hits = raw[3:].split(",")[:2]
            current[int(line)] = current.get(int(line), 0) + int(hits)
        elif raw == "end_of_record":
            current = None
    return files


def merge(texts: list[str]) -> dict[str, dict[int, int]]:
    """The union of lcov files: a line's hits are the sum over the shards."""
    merged: dict[str, dict[int, int]] = {}
    for text in texts:
        for name, lines in parse_lcov(text).items():
            into = merged.setdefault(name, {})
            for line, hits in lines.items():
                into[line] = into.get(line, 0) + hits
    return merged


def summary_of(merged: dict[str, dict[int, int]]) -> dict[str, Any]:
    """The merged lines as the shape ``cargo llvm-cov --json --summary-only`` writes (lines
    only)."""
    files = []
    for name, lines in sorted(merged.items()):
        count = len(lines)
        covered = sum(1 for hits in lines.values() if hits > 0)
        percent = 100.0 * covered / count if count else 0.0
        files.append(
            {
                "filename": name,
                "summary": {"lines": {"count": count, "covered": covered, "percent": percent}},
            }
        )
    return {"data": [{"files": files}]}


def total_percent(summary: dict[str, Any]) -> float:
    count = covered = 0
    for data in summary["data"]:
        for entry in data["files"]:
            count += entry["summary"]["lines"]["count"]
            covered += entry["summary"]["lines"]["covered"]
    return 100.0 * covered / count if count else 100.0


def verdict(summary: dict[str, Any], floor: float) -> list[str]:
    """Every way the merged coverage misses the floors; empty when it holds."""
    problems = [f"{line}" for line in below_floor(summary, floor)]
    total = total_percent(summary)
    if total < floor:
        problems.append(f"total: {total:.2f}% of lines < {floor}%")
    return problems


def shard_files_problem(names: list[str], shards: int) -> str | None:
    """None when ``names`` are exactly the lcov files of shards 1..``shards``, else what differs."""
    want = {f"lcov-shard-{n}.info" for n in range(1, shards + 1)}
    if len(names) != len(set(names)) or set(names) != want:
        return f"the lcov files {sorted(names)} are not exactly {sorted(want)}"
    return None


def leftover_profiles(target: Path) -> list[Path]:
    """The raw and indexed profile files under ``target`` (a past run's; none may be there)."""
    if not target.is_dir():
        return []
    return sorted([*target.rglob("*.profraw"), *target.rglob("*.profdata")])


def run_shard(shard: int, target: Path = Path("target")) -> int:
    tests = workspace_tests()
    problem = partition_problem(tests)
    if problem is not None:
        print(f"rust-cover: {problem}", file=sys.stderr)
        return 1
    chosen = selectors(shard, tests)
    base = ["cargo", "llvm-cov", "--locked", "--workspace"]
    # `--no-report` keeps the profiles of every earlier run (a restored cache holds them) and a
    # report counts them again: start from none, and refuse to go on if any is left.
    subprocess.run(["cargo", "llvm-cov", "clean", "--workspace"], check=True)
    left = leftover_profiles(target)
    if left:
        print(
            f"rust-cover: {len(left)} profile files survived the clean, e.g. {left[0]}",
            file=sys.stderr,
        )
        return 1
    subprocess.run([*base, "--no-report", "--no-fail-fast", *chosen], check=True)
    out = target / f"lcov-shard-{shard}.info"
    subprocess.run(["cargo", "llvm-cov", "report", "--lcov", "--output-path", str(out)], check=True)
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    shard = sub.add_parser("shard")
    shard.add_argument("number", type=int)
    sub.add_parser("check")
    merged = sub.add_parser("merge")
    merged.add_argument("files", nargs="+", type=Path)
    merged.add_argument("--min", type=float, default=90.0)
    merged.add_argument("--shards", type=int, default=SHARDS)
    args = parser.parse_args(argv)
    if args.command == "shard":
        return run_shard(args.number)
    if args.command == "check":
        problem = partition_problem(workspace_tests())
        if problem is not None:
            print(f"rust-cover: {problem}", file=sys.stderr)
        return 0 if problem is None else 1
    problem = shard_files_problem([path.name for path in args.files], args.shards)
    if problem is not None:
        print(f"rust-cover: {problem}", file=sys.stderr)
        return 1
    summary = summary_of(merge([path.read_text(encoding="utf-8") for path in args.files]))
    bad = verdict(summary, args.min)
    for line in bad:
        print(f"coverage: {line}", file=sys.stderr)
    if bad:
        return 1
    files = sum(len(d["files"]) for d in summary["data"])
    total = total_percent(summary)
    print(
        f"coverage: {files} files, {total:.2f}% of lines in total, each crates/ file >= {args.min}%"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
