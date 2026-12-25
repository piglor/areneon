"""The training loop's own command, with a check at its end: does the learner's largest minibatch fit on this GPU?

    python scripts/learner_memory_check.py OUT.json run --config ... (the arguments of `python -m areneon_ml.loop`)

After the first generation this run trains, with its inference service still on the card and the weights and the optimiser in
place, the learner takes more updates for each size of the parts it can take a minibatch in, the smallest first: one on the
generation's own decisions, for its speed, and one on decisions as wide as a decision can be, beside as much memory as its
store may hold. The updates are the learner's own code. What each size needed is written to OUT.json; a size that runs out of
memory is an answer too. The run then goes on with the weights the updates left, so it is a run to throw away.
"""

# ruff: noqa: E501  (prose reads better unwrapped)
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from areneon_ml.learner.data import Trajectory
from areneon_ml.learner.trainer import Learner, TrainReport
from areneon_ml.loop import driver
from areneon_ml.loop.__main__ import main as loop_main
from areneon_ml.model.batch import _BY_CANDIDATES
from areneon_ml.model.encoder import EncodedQuery

#: The actions a slot can have: 4 moves with 3 targets each, those with Mega Evolution too, and 2 switches.
PLAIN, SWITCHES = 4 * 3, 2
SLOT_ACTIONS = 2 * PLAIN + SWITCHES
#: The candidates of the widest turn, as the action of each slot: not twice Mega Evolution, nor twice the same switch.
WIDEST = [
    (one, two)
    for one in range(SLOT_ACTIONS)
    for two in range(SLOT_ACTIONS)
    if not (PLAIN <= one < 2 * PLAIN and PLAIN <= two < 2 * PLAIN)
    and not (one == two and one >= 2 * PLAIN)
]
MOST_CANDIDATES = len(WIDEST)
#: The column of `cand_cat` that holds the move, in every layout.
MOVE = 1
MIB = 1 << 20
#: The decisions in a part of a minibatch, the size that needs most memory last.
SIZES = (64, 128, 256)


def widened(query: EncodedQuery, candidates: int) -> EncodedQuery:
    """The query with this many candidates. More than it has are, in a battle, those of the widest turn, with as many different
    actions in each slot: the learner's shared parts compute an action once, so repeated ones would need less memory than a
    real wide turn. The actions are the query's own with other moves; they mean nothing, and only their shapes count."""
    count = int(query.pending.shape[0])
    index = torch.arange(candidates) % count
    wide = {
        field.name: getattr(query, field.name)[index]
        for field in dataclasses.fields(query)
        if field.name in _BY_CANDIDATES and getattr(query, field.name) is not None
    }
    if candidates > count and query.kind == "battle":
        pairs = torch.tensor(WIDEST)[torch.arange(candidates) % len(WIDEST)]
        for name in {"cand_cat", "cand_tok", "cand_num"} & set(wide):
            actions = getattr(query, name)
            wide[name] = torch.stack([actions[pairs[:, s] % count, s] for s in range(2)], 1)
        # the first moves of the vocabulary, each action another one
        wide["cand_cat"][:, :, MOVE] = 1 + pairs
    return dataclasses.replace(query, **wide)


def widest_minibatch(found: Sequence[Trajectory], size: int) -> list[Trajectory]:
    """`size` turns of the played games, each as wide as a turn can be."""
    turns = [(t, step) for t in found if t.role == "battle" for step in t.steps]
    out = []
    for n in range(size):
        game, step = turns[n % len(turns)]
        wide = dataclasses.replace(step, query=widened(step.query, MOST_CANDIDATES))
        out.append(dataclasses.replace(game, steps=(wide,)))
    return out


class Checked(Learner):
    """A learner that checks its memory once, after its first update."""

    out: Path
    checked = False

    def train(
        self, trajectories: Sequence[Trajectory], labels: Any = None, teacher: Any = None
    ) -> TrainReport:
        report = super().train(trajectories, labels, teacher)
        if not Checked.checked:
            Checked.checked = True
            # the measured updates replace what the learner says of its last one, and that is written with the run's state
            kept, drawn = dict(vars(self)), self.generator.get_state()
            Checked.out.write_text(json.dumps([self.measure(trajectories, n) for n in SIZES]))
            vars(self).update(kept)
            self.generator.set_state(drawn)
        return report

    def measure(self, trajectories: Sequence[Trajectory], size: int) -> dict[str, Any]:
        """The learner's speed and its largest need with parts of `size` decisions."""
        self.micro_batch = size
        cuda = self.device.type == "cuda"
        store = (self.resident_bytes or 0) // MIB if cuda else 0
        ppo = self.config.ppo
        facts: dict[str, Any] = {
            "micro_batch": size,
            "minibatch": ppo.minibatch_size,
            "candidates": MOST_CANDIDATES,
            "store_mib": store,
            "fits": True,
        }
        try:
            started = time.monotonic()
            super().train(trajectories)
            passes = ppo.epochs * sum(len(t.steps) for t in trajectories)
            facts["decisions_per_second"] = round(passes / (time.monotonic() - started))
            if cuda:  # pragma: no cover - needs a GPU
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(self.device)
            # all the store may hold, beside the small one of the update itself
            held = torch.empty(store * MIB, dtype=torch.uint8, device=self.device)
            super().train(widest_minibatch(trajectories, ppo.minibatch_size))
            del held
        except torch.cuda.OutOfMemoryError:
            facts["fits"] = False
        if cuda:  # pragma: no cover - needs a GPU
            facts |= self.gpu_facts()
        print("learner memory:", json.dumps(facts), flush=True)
        # what a failed update left goes too, so that the next size starts from the same place
        for optimiser in self.optimisers.values():
            optimiser.zero_grad()
        if cuda:  # pragma: no cover - needs a GPU
            torch.cuda.empty_cache()
        return facts

    def gpu_facts(self) -> dict[str, int]:
        """The learner's own peaks, and what others hold on the card (its own context counts as theirs)."""
        free, total = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        return {
            "allocated_mib": torch.cuda.max_memory_allocated(self.device) // MIB,
            "reserved_mib": torch.cuda.max_memory_reserved(self.device) // MIB,
            "free_mib": free // MIB,
            "total_mib": total // MIB,
            "others_mib": (total - free - reserved) // MIB,
        }


def main(argv: Sequence[str]) -> int:
    Checked.out, Checked.checked = Path(argv[0]), False
    vars(driver)["Learner"] = Checked
    return loop_main(list(argv[1:]))


if __name__ == "__main__":
    # the loop starts its own helpers by module name from here, as `python -m areneon_ml.loop` does
    sys.path[0] = os.getcwd()
    raise SystemExit(main(sys.argv[1:]))
