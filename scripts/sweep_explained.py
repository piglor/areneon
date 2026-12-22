"""Classifies the differences of a sweep over fresh random battles against the explained classes.

Every line of the differences file must match the pattern of one class of
``config/sweep/explained-classes.json`` (each class carries the reason it is explained). A line
that matches none is unexplained and fails the run (exit status 1); the counts per class and the
unexplained lines are printed.

    uv run python scripts/sweep_explained.py DIFFERENCES.txt [CLASSES.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_CLASSES = (
    Path(__file__).resolve().parent.parent / "config" / "sweep" / "explained-classes.json"
)


def load_classes(path: Path) -> list[tuple[str, re.Pattern[str]]]:
    """The (id, compiled pattern) of every class; a class without a reason is refused."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    classes: list[tuple[str, re.Pattern[str]]] = []
    for entry in document["classes"]:
        if not str(entry.get("reason", "")).strip():
            raise ValueError(f"class {entry.get('id')!r} has no reason")
        classes.append((str(entry["id"]), re.compile(str(entry["pattern"]))))
    return classes


def classify(
    lines: list[str], classes: list[tuple[str, re.Pattern[str]]]
) -> tuple[Counter[str], list[str]]:
    """The count of lines per class and the lines no class matches."""
    counts: Counter[str] = Counter()
    unexplained: list[str] = []
    for line in lines:
        for name, pattern in classes:
            if pattern.search(line):
                counts[name] += 1
                break
        else:
            unexplained.append(line)
    return counts, unexplained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("differences", type=Path)
    parser.add_argument("classes", type=Path, nargs="?", default=DEFAULT_CLASSES)
    args = parser.parse_args(argv)
    lines = [
        line for line in args.differences.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    counts, unexplained = classify(lines, load_classes(args.classes))
    for name, count in sorted(counts.items()):
        print(f"explained {name}: {count}")
    print(f"unexplained: {len(unexplained)}")
    for line in unexplained[:50]:
        print(line[:400])
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
