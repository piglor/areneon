"""The training loop, except that the learner measures its input and then stops the run.

Throwaway. It answers whether the load phase passes at the real size, and what the learner would
need. It is run in place
of `python -m areneon_ml.loop`, so all before the first step is the real code.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
from areneon_ml.learner import trainer
from areneon_ml.loop.__main__ import main
from areneon_ml.model.batch import ResidentQueries, collate

MIB = 1 << 20
ROWS = 16


def step_bytes(network: Any, queries: list[Any]) -> int:
    """The bytes autograd keeps for the backward pass of one forward pass, every storage once."""
    kept: dict[int, int] = {}
    held = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        storage = tensor.untyped_storage()
        kept[storage.data_ptr()] = storage.nbytes()
        held.append(tensor)
        return tensor

    network.train()
    own = {p.untyped_storage().data_ptr() for p in network.parameters()}
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = network(collate(queries))
        out.logits.sum()
    return sum(size for at, size in kept.items() if at not in own)


def measure(self: Any, trajectories: Any, _labels: Any = None, _teacher: Any = None) -> Any:
    found: dict[str, Any] = {}
    for role in ("battle", "preview"):
        queries = [s.query for t in trajectories if t.role == role for s in t.steps]
        widths = sorted(int(q.pending.shape[0]) for q in queries)
        rows = [int(q.mon_cat.shape[0]) for q in queries]
        widest = sorted(queries, key=lambda q: int(q.pending.shape[0]))[-1]
        middle = sorted(queries, key=lambda q: int(q.pending.shape[0]))[len(queries) // 2]
        network = self.networks[role]
        entry = {
            "decisions": len(queries),
            "candidates": {
                "median": statistics.median(widths),
                "p99": widths[len(widths) * 99 // 100],
                "p999": widths[len(widths) * 999 // 1000],
                "max": widths[-1],
            },
            "token_rows_max": max(rows),
            "store_mib": round(ResidentQueries.estimate(queries) / MIB),
        }
        for name, query in (("widest", widest), ("median", middle)):
            per = step_bytes(network, [query] * ROWS) / ROWS
            entry[f"kept_for_backward_mib_a_decision_{name}"] = round(per / MIB, 2)
            entry[f"kept_for_backward_mib_256_{name}"] = round(per * 256 / MIB)
        entry["parameters_mib"] = round(
            sum(p.numel() * p.element_size() for p in network.parameters()) / MIB, 1
        )
        found[role] = entry
        print(json.dumps({role: entry}), flush=True)
    Path(os.environ["MEASURED"]).write_text(json.dumps(found, indent=1))
    raise trainer.LearnerError("REHEARSAL: the load phase passed; stopped before the first step")


if __name__ == "__main__":
    trainer.Learner.train = measure  # type: ignore[method-assign]
    raise SystemExit(main(sys.argv[1:]))
