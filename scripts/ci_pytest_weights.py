"""Rebuild `scripts/ci_pytest_weights.json`, the measured seconds the pytest shards balance by.

Every python-test shard of CI uploads its junit file (`ci-out/junit-N.xml` in the artifact
`python-shard-N`) from a run of the whole suite. To refresh the weights after the shards drift
apart, download those artifacts of several recent runs of the whole suite, each run into its own
folder, and run, from the repository root:

    gh run download RUN_ID --pattern 'python-shard-*' --dir junit-in/RUN_ID   # for each run
    python3 scripts/ci_pytest_weights.py junit-in/*

A test weighs its median over the runs. One run is not enough: a slow runner makes every test of
its shard look long, and the split then balances the runners of that day instead of the tests.

(`--output PATH` writes elsewhere; `--item-seconds N` sets the cut below.) The file holds:

- `files`: seconds per test file, without its scheduled items;
- `items`: node ids of parametrized tests of at least `--item-seconds` (default 60) seconds,
  which `scripts/ci_shard.py` may schedule on their own shard.

A test that shares a module or session fixture with other tests of its file stays in the file
(only parametrized tests are scheduled alone), because scheduling it apart would build the
fixture once more. Seconds are whole numbers, at least 1. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "scripts" / "ci_pytest_weights.json"
ITEM_SECONDS = 60


def node_id(classname: str, name: str, root: Path = ROOT) -> tuple[str, str]:
    """(test file, node id) of a junit testcase: `tests.a.test_b.Class` + `name`."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        path = "/".join(parts[:end]) + ".py"
        if (root / path).is_file():
            return path, "::".join([path, *parts[end:], name])
    raise ValueError(f"no test file for {classname}")


def junit_files(run: Path) -> list[Path]:
    """The junit files of one run's folder, at any depth."""
    found = sorted(run.rglob("junit-*.xml"))
    if not found:
        raise ValueError(f"no junit file in {run}")
    return found


def weights(
    runs: list[list[Path]], item_seconds: int = ITEM_SECONDS, root: Path = ROOT
) -> dict[str, dict[str, int]]:
    """The weights from the junit files of each run."""
    measured: dict[tuple[str, str], list[float]] = {}
    for run in runs:
        for junit in run:
            for case in ET.parse(junit).getroot().iter("testcase"):
                test = node_id(case.get("classname", ""), case.get("name", ""), root)
                measured.setdefault(test, []).append(float(case.get("time", "0")))
    files: dict[str, float] = {}
    items: dict[str, float] = {}
    for (path, ident), times in measured.items():
        seconds = statistics.median(times)
        if "[" in ident and seconds >= item_seconds:
            items[ident] = seconds
        else:
            files[path] = files.get(path, 0.0) + seconds
    for item in items:
        files.setdefault(item.split("::", 1)[0], 0.0)
    return {
        "files": {k: max(1, round(v)) for k, v in sorted(files.items())},
        "items": {k: max(1, round(v)) for k, v in sorted(items.items())},
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("runs", nargs="+", type=Path, help="one folder per CI run")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--item-seconds", type=int, default=ITEM_SECONDS)
    args = parser.parse_args(argv[1:])
    try:
        found = weights([junit_files(run) for run in args.runs], args.item_seconds)
    except (ValueError, OSError, ET.ParseError) as error:
        print(f"ci_pytest_weights: {error}", file=sys.stderr)
        return 2
    args.output.write_text(json.dumps(found, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
