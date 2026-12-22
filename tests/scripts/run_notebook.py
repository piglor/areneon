"""Runs a notebook's code cells in order in one namespace, as Runtime > Run all does.

    python3 tests/scripts/run_notebook.py NOTEBOOK [NAME=JSON ...]

The cells run in the current directory. Each NAME=JSON replaces a parameter the first cell sets; a
name the first cell does not set is refused. The first cell that raises stops the run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def run_notebook(path: Path, overrides: dict[str, Any]) -> dict[str, Any]:
    """Runs every code cell and returns the namespace they leave."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for index, source in enumerate(sources):
        print(f"---- cell {index + 1} of {len(sources)}", flush=True)
        exec(compile(source, f"{path.name}, code cell {index + 1}", "exec"), namespace)
        if index == 0:
            unknown = sorted(set(overrides) - set(namespace))
            if unknown:
                raise SystemExit(f"the first cell sets no {', '.join(unknown)}")
            namespace |= overrides
    return namespace


if __name__ == "__main__":
    given = dict(pair.split("=", 1) for pair in sys.argv[2:])
    run_notebook(Path(sys.argv[1]).resolve(), {k: json.loads(v) for k, v in given.items()})
