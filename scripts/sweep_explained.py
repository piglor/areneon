"""Classifies the differences of a sweep over fresh random battles against the explained classes.

Every line of the differences file must match the pattern of one class of
``config/sweep/explained-classes.json`` (each class carries the reason it is explained). A line
that matches none is unexplained and fails the run (exit status 1); the counts per class and the
unexplained lines are printed. A class also has a ceiling per 1,000 battles (set from a sweep,
with room): a class that occurs more often fails the run, so a new bug of an explained shape
cannot hide behind its class.

    uv run python scripts/sweep_explained.py --battles N DIFFERENCES.txt [CLASSES.json]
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
    return [(name, pattern) for name, pattern, _ in load_entries(path)]


def load_entries(path: Path) -> list[tuple[str, re.Pattern[str], int]]:
    """The (id, pattern, ceiling in battles per 1,000) of every class (a reason, a ceiling each)."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    entries: list[tuple[str, re.Pattern[str], int]] = []
    for entry in document["classes"]:
        if not str(entry.get("reason", "")).strip():
            raise ValueError(f"class {entry.get('id')!r} has no reason")
        ceiling = entry.get("max_battles_per_1000")
        if not isinstance(ceiling, int) or isinstance(ceiling, bool) or ceiling < 0:
            raise ValueError(f"class {entry.get('id')!r} has no ceiling")
        entries.append((str(entry["id"]), re.compile(str(entry["pattern"])), ceiling))
    return entries


def over_ceiling(
    counts: Counter[str], entries: list[tuple[str, re.Pattern[str], int]], battles: int
) -> list[str]:
    """The classes that occur more often over ``battles`` battles than their ceiling allows."""
    return [
        f"{name}: {counts[name]} (ceiling {ceiling} per 1,000 = {ceiling * battles / 1000:g})"
        for name, _, ceiling in entries
        if counts[name] > ceiling * battles / 1000
    ]


BATTLE = re.compile(r"\bs\d{6}\b")


def classify(
    lines: list[str], classes: list[tuple[str, re.Pattern[str]]]
) -> tuple[Counter[str], list[str]]:
    """The number of battles per class (a battle counts once, however many lines it leaves) and
    the lines no class matches."""
    seen: dict[str, set[str]] = {}
    unexplained: list[str] = []
    for line in lines:
        battle = BATTLE.search(line)
        for name, pattern in classes:
            if pattern.search(line):
                seen.setdefault(name, set()).add(battle.group(0) if battle else line)
                break
        else:
            unexplained.append(line)
    return Counter({name: len(battles) for name, battles in seen.items()}), unexplained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("differences", type=Path)
    parser.add_argument("classes", type=Path, nargs="?", default=DEFAULT_CLASSES)
    parser.add_argument("--battles", type=int, required=True, help="battles the sweep played")
    args = parser.parse_args(argv)
    lines = [
        line for line in args.differences.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    entries = load_entries(args.classes)
    counts, unexplained = classify(lines, [(name, pattern) for name, pattern, _ in entries])
    for name, _, ceiling in entries:
        rate = 1000 * counts[name] / args.battles
        print(f"explained {name}: {counts[name]} ({rate:.2f} per 1,000 battles, ceiling {ceiling})")
    print(f"unexplained: {len(unexplained)}")
    for line in unexplained[:50]:
        print(line[:400])
    exceeded = over_ceiling(counts, entries, args.battles)
    for line in exceeded:
        print(f"over its ceiling: {line}")
    return 1 if unexplained or exceeded else 0


if __name__ == "__main__":
    sys.exit(main())
