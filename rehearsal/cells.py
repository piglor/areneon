"""Runs a notebook's code cells in order in one namespace; the first cell that raises stops it.
The same way of running them as the repository's tests/scripts/run_notebook.py, which CI uses."""

import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
namespace = {"__name__": "__main__"}
for index, source in enumerate(sources):
    print(f"---- cell {index + 1} of {len(sources)}", flush=True)
    exec(compile(source, f"{path.name}, code cell {index + 1}", "exec"), namespace)
print("---- every cell ended", flush=True)
