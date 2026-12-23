"""Classifies the differences of a sweep over fresh random battles against the explained classes.

Every line of the differences file must match the pattern of one class of
``config/sweep/explained-classes.json`` (each class carries the reason it is explained). A line
that matches none is unexplained and fails the run (exit status 1); the counts per class and the
unexplained lines are printed.

A class is held to its rate in one of two ways, so that a new bug of an explained shape cannot
hide behind its class:

* a ceiling per 1,000 battles (``max_battles_per_1000``, set from a sweep, with room): a class that
  occurs more often fails the run. A class without pooled numbers has one;
* the evidence its rate was set from (``pooled_battles`` and ``pooled_count``: reviewed numbers
  that change only by a commit, never by a sweep; the largest count any run of a battle range
  showed, each range counted once, the ranges listed in ``pooled_ranges``; counts are battles).
  Two tests of a Poisson count read them, replace the ceiling, and fail at p < 0.001 against the
  pooled rate ((count + 1) over battles, so that a class never seen is not taken for impossible):

  * every sweep: the class count of the sweep against the rate over the sweep's battles;
  * drift: the counts of the last ``DRIFT_SWEEPS`` sweeps (the ones of ``--history``, a file with
    one ``sweep-record`` line each, and this one) pooled against the rate over their battles,
    which sees a rate that rose a little in every sweep and never enough in one. A battle is read
    once: of the sweeps that played the same battles only the newest counts, and a sweep that
    overlaps the battle ranges of the pooled evidence (``pooled_ranges``) is left out.

Both tests count battles, not lines: the lines of one battle come together, so a class counts a
battle once however many lines it leaves.

A sweep prints its own ``sweep-record`` line (the first battle, the battles, the reader commit and
the counts per class; ``--first`` and ``--commit`` give the first and the commit). In CI the merge
job of ``sweep-random.yml`` builds the history file from the ``sweep-random`` artifacts of the last
successful runs of that workflow (artifacts are kept for 30 days); run by hand, put the
``sweep-record`` lines of earlier sweeps into a file, oldest first. A run with no history tests
the sweep alone.
``tests/scripts/test_sweep_statistics.py`` shows with simulated counts what the tests let through
and catch.

    uv run python scripts/sweep_explained.py --battles N DIFFERENCES.txt [CLASSES.json] \\
        --first N [--commit SHA] [--history H.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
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


def load_entries(path: Path) -> list[tuple[str, re.Pattern[str], int | None]]:
    """The (id, pattern, ceiling in battles per 1,000) of every class (a reason each). A class with
    pooled numbers is held to its pooled rate by the statistical tests and has no ceiling (None);
    a class without them has a fixed one."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    entries: list[tuple[str, re.Pattern[str], int | None]] = []
    for entry in document["classes"]:
        if not str(entry.get("reason", "")).strip():
            raise ValueError(f"class {entry.get('id')!r} has no reason")
        ceiling = entry.get("max_battles_per_1000")
        if pooled_rate(entry) is not None:
            if ceiling is not None:
                raise ValueError(f"class {entry.get('id')!r} has pooled numbers and a ceiling")
            entries.append((str(entry["id"]), re.compile(str(entry["pattern"])), None))
            continue
        if not isinstance(ceiling, int) or isinstance(ceiling, bool) or ceiling < 0:
            raise ValueError(f"class {entry.get('id')!r} has no ceiling")
        entries.append((str(entry["id"]), re.compile(str(entry["pattern"])), ceiling))
    return entries


#: The level of both tests: a check of a class at its pooled rate fails one time in a thousand.
ALPHA = 0.001
#: The sweeps the drift test pools (this one and the ones before it in the history).
DRIFT_SWEEPS = 16


def poisson_upper_tail(count: int, mean: float) -> float:
    """P(X >= count) for a Poisson variable with the given mean (exact, by the lower terms)."""
    if count <= 0:
        return 1.0
    term = math.exp(-mean)
    below = 0.0
    for i in range(count):
        below += term
        term *= mean / (i + 1)
    return max(0.0, 1.0 - below)


def pooled_rate(entry: dict[str, Any]) -> float | None:
    """The class's pooled rate per battle: (count + 1) / battles of its evidence, or None."""
    battles, count = entry.get("pooled_battles"), entry.get("pooled_count")
    if battles is None and count is None:
        return None
    if not (isinstance(battles, int) and isinstance(count, int)) or battles <= 0 or count < 0:
        raise ValueError(f"class {entry.get('id')!r}: pooled_battles and pooled_count are needed")
    return (count + 1) / battles


def load_pooled(path: Path) -> dict[str, float]:
    """The pooled rate of every class that carries evidence."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    rates = {str(e["id"]): pooled_rate(e) for e in document["classes"]}
    return {name: rate for name, rate in rates.items() if rate is not None}


def rate_above_pooled(
    counts: Counter[str] | dict[str, int], battles: int, rates: dict[str, float]
) -> list[str]:
    """The classes whose count over ``battles`` battles is above the pooled rate at ALPHA."""
    out: list[str] = []
    for name, rate in sorted(rates.items()):
        tail = poisson_upper_tail(counts.get(name, 0), battles * rate)
        if tail < ALPHA:
            out.append(f"{name}: {counts.get(name, 0)} in {battles} battles, p = {tail:.2g}")
    return out


def read_history(path: Path | None) -> list[dict[str, Any]]:
    """The sweep records of a history file (``sweep-record {json}`` lines or bare JSON lines)."""
    if path is None:
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip().removeprefix("sweep-record").strip()
        if text:
            records.append(json.loads(text))
    return records


def load_pooled_ranges(path: Path) -> list[tuple[int, int]]:
    """The battle ranges (first, end) the pooled numbers were read from, end excluded."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    ranges = document.get("pooled_ranges", [])
    out = [(int(first), int(end)) for first, end in ranges]
    if any(first < 0 or end <= first for first, end in out):
        raise ValueError("pooled_ranges: each range needs 0 <= first < end")
    return out


def _overlaps(first: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(first < other_end and other < end for other, other_end in ranges)


def distinct_sweeps(
    records: list[dict[str, Any]], pooled_ranges: list[tuple[int, int]]
) -> list[dict[str, Any]]:
    """The records (oldest first, newest last) that read battles nobody else read: from the newest
    back, a record is kept only if its range overlaps neither the pooled ranges nor a record kept
    before it, so a range played again counts once (its newest run). A record without ``first`` is
    left out: nothing says which battles it read."""
    taken = list(pooled_ranges)
    kept: list[dict[str, Any]] = []
    for record in reversed(records):
        if "first" not in record:
            continue
        first, end = int(record["first"]), int(record["first"]) + int(record["battles"])
        if _overlaps(first, end, taken):
            continue
        taken.append((first, end))
        kept.append(record)
    return kept[::-1]


def drift(
    history: list[dict[str, Any]],
    current: dict[str, Any],
    rates: dict[str, float],
    pooled_ranges: list[tuple[int, int]] | None = None,
) -> list[str]:
    """The classes whose counts over the last DRIFT_SWEEPS distinct sweeps (this one included, if it
    read battles of its own) are above the pooled rate at ALPHA; with fewer past sweeps than that
    the test pools the ones there are. Records are ``{first, battles, counts}``."""
    window = distinct_sweeps([*history, current], pooled_ranges or [])[-DRIFT_SWEEPS:]
    total = sum(int(r["battles"]) for r in window)
    pooled: Counter[str] = Counter()
    for record in window:
        pooled.update({k: int(v) for k, v in record["counts"].items()})
    return [f"drift {line}" for line in rate_above_pooled(pooled, total, rates)] if window else []


def over_ceiling(
    counts: Counter[str], entries: list[tuple[str, re.Pattern[str], int | None]], battles: int
) -> list[str]:
    """The classes that occur more often over ``battles`` battles than their ceiling allows."""
    return [
        f"{name}: {counts[name]} (ceiling {ceiling} per 1,000 = {ceiling * battles / 1000:g})"
        for name, _, ceiling in entries
        if ceiling is not None and counts[name] > ceiling * battles / 1000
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
    parser.add_argument("--first", type=int, required=True, help="the first battle of the sweep")
    parser.add_argument("--commit", default="", help="the reader commit the sweep ran on")
    parser.add_argument(
        "--history", type=Path, default=None, help="the sweep records before this one"
    )
    args = parser.parse_args(argv)
    lines = [
        line for line in args.differences.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    entries = load_entries(args.classes)
    counts, unexplained = classify(lines, [(name, pattern) for name, pattern, _ in entries])
    for name, _, ceiling in entries:
        rate = 1000 * counts[name] / args.battles
        held = "pooled rate" if ceiling is None else f"ceiling {ceiling}"
        print(f"explained {name}: {counts[name]} ({rate:.2f} per 1,000 battles, {held})")
    print(f"unexplained: {len(unexplained)}")
    for line in unexplained[:50]:
        print(line[:400])
    exceeded = over_ceiling(counts, entries, args.battles)
    for line in exceeded:
        print(f"over its ceiling: {line}")
    rates = load_pooled(args.classes)
    above = rate_above_pooled(counts, args.battles, rates)
    record = {
        "first": args.first,
        "battles": args.battles,
        "commit": args.commit,
        "counts": dict(sorted(counts.items())),
    }
    above += drift(read_history(args.history), record, rates, load_pooled_ranges(args.classes))
    for line in above:
        print(f"above the pooled rate: {line}")
    print("sweep-record " + json.dumps(record))
    return 1 if unexplained or exceeded or above else 0


if __name__ == "__main__":
    sys.exit(main())
