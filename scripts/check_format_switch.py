"""Dry run of a regulation switch: what still reads the live format outside the active record.

``config/regulation/active.json`` names the live format; a regulation switch should change that
record, add the new format's data and nothing else. This check points the active format at a
hypothetical next format and lists

- every line of a tracked source, test, script or workflow file that still spells the live format
  id (the places that would keep reading the old format after a switch), and
- every tracked path that is keyed by the live format id (``fixtures/showdown/<format>/...``,
  ``config/.../<format>/...``) with the path the next format would need, and whether it exists.

``--max`` turns the first list into a gate: the count of such lines must not exceed it. The gate is
pinned in ``tests/scripts/test_format_switch_diff.py`` at the residual count, so the number can
only go down without a visible edit there.

``uv run python -m scripts.check_format_switch [--next FORMAT_ID] [--max N] [--paths]``
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from areneon_ml.regulation import (
    ACTIVE_REGULATION_FILE,
    ActiveRegulation,
    active_regulation,
    parse_active_regulation,
)

REPO = Path(__file__).resolve().parents[1]

# Records and data the format id belongs to: reviewed, hashed or format-keyed data, and prose.
# A switch adds the next format's records beside these; it does not edit them.
RECORD_PREFIXES = (
    "fixtures/",
    "config/",
    "rules/",
    "docs/",
    "vendor/",
    "ml/areneon_ml/reducer/data/",
)
RECORD_SUFFIXES = (".md", ".lock", ".png", ".gz")


def tracked_files(repo: Path = REPO) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout
    return [f for f in out.splitlines() if (repo / f).is_file()]


def is_record(path: str) -> bool:
    """A path whose text is a record or prose, not code that reads the format."""
    return path.startswith(RECORD_PREFIXES) or path.endswith(RECORD_SUFFIXES)


def literal_pattern(active: ActiveRegulation) -> re.Pattern[str]:
    """The live format ids (closed and open sheet), whole-token."""
    ids = sorted({active["format_id"], active["open_format_id"]}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(i) for i in ids) + r")(?![a-z0-9])")


def literal_sites(
    files: Iterable[str], active: ActiveRegulation, repo: Path = REPO
) -> list[tuple[str, int, str]]:
    """Every (file, line number, line) outside the records that spells a live format id."""
    pattern = literal_pattern(active)
    sites: list[tuple[str, int, str]] = []
    for path in files:
        if is_record(path):
            continue
        try:
            text = (repo / path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                sites.append((path, number, line.strip()[:120]))
    return sites


def next_regulation(active: ActiveRegulation, next_format: str) -> ActiveRegulation:
    """The hypothetical next record (open id keeps its suffix), checked like the real one."""
    suffix = active["open_format_id"].removeprefix(active["format_id"])
    record = {
        "schema_version": 1,
        "format_id": next_format,
        "open_format_id": next_format + suffix,
        "regulation": active["regulation"],
    }
    return parse_active_regulation(json.dumps(record))


def keyed_paths(
    files: list[str], active: ActiveRegulation, nxt: ActiveRegulation
) -> list[tuple[str, str, bool]]:
    """Each path keyed by a live format id, the path the next format needs, and if it exists."""
    tracked = set(files)
    pairs = (
        (active["open_format_id"], nxt["open_format_id"]),
        (active["format_id"], nxt["format_id"]),
    )
    out: list[tuple[str, str, bool]] = []
    for path in files:
        for old, new in pairs:
            if re.search(r"(?<![a-z0-9])" + re.escape(old) + r"(?![a-z0-9])", path):
                needed = re.sub(r"(?<![a-z0-9])" + re.escape(old) + r"(?![a-z0-9])", new, path)
                out.append((path, needed, needed in tracked))
                break
    return out


def report(
    sites: list[tuple[str, int, str]], paths: list[tuple[str, str, bool]], show_paths: bool
) -> str:
    lines = [f"{len(sites)} line(s) outside the records still spell the live format id:"]
    by_file: dict[str, int] = {}
    for path, _, _ in sites:
        by_file[path] = by_file.get(path, 0) + 1
    lines += [f"  {n:4d}  {path}" for path, n in sorted(by_file.items())]
    missing = [p for p in paths if not p[2]]
    lines.append(
        f"{len(paths)} tracked path(s) are keyed by the live format id; "
        f"{len(missing)} have no counterpart for the next format yet (the switch adds them)."
    )
    if show_paths:
        lines += [f"  needs {needed}  (from {path})" for path, needed, _ in missing]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--next", dest="next_format", default=None, help="the hypothetical next format id"
    )
    parser.add_argument(
        "--max", type=int, default=None, help="fail when more lines than this spell the format"
    )
    parser.add_argument(
        "--paths", action="store_true", help="list the format-keyed paths the next format needs"
    )
    args = parser.parse_args(argv)
    active = active_regulation(ACTIVE_REGULATION_FILE)
    current = active["format_id"]
    next_format = args.next_format or current[:-1] + chr(ord(current[-1]) + 1)
    files = tracked_files()
    sites = literal_sites(files, active)
    paths = keyed_paths(files, active, next_regulation(active, next_format))
    print(report(sites, paths, args.paths))
    if args.max is not None and len(sites) > args.max:
        print(
            f"more than the allowed {args.max} line(s): a new literal must read the active "
            "regulation",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
