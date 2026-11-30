"""Per-file line coverage floor for the root Cargo workspace (ADR-033 section 1: 90% per file).

``cargo llvm-cov --fail-under-lines`` checks the total; this reads the JSON summary
(``cargo llvm-cov --json --summary-only --output-path FILE``) and fails when any source
file of ``crates/`` is below the floor, so a well-covered crate cannot hide an uncovered
file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def below_floor(summary: dict[str, Any], floor: float, marker: str = "/crates/") -> list[str]:
    """Files of ``crates/`` under ``floor`` percent of lines (a file with no lines is fine)."""
    out = []
    for data in summary["data"]:
        for entry in data["files"]:
            name: str = entry["filename"]
            lines = entry["summary"]["lines"]
            if marker not in name or lines["count"] == 0:
                continue
            if lines["percent"] < floor:
                out.append(f"{name.split(marker, 1)[1]}: {lines['percent']:.2f}% < {floor}%")
    return sorted(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--min", type=float, default=90.0)
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    bad = below_floor(summary, args.min)
    for line in bad:
        print(f"coverage: {line}", file=sys.stderr)
    if bad:
        return 1
    files = sum(len(d["files"]) for d in summary["data"])
    print(f"coverage: {files} files, each at least {args.min}% of lines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
