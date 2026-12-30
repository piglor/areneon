"""Did a change of the training loop change what a run computes? Two runs, before and after it, printed as one JSON line.

    python -m scripts.compare_rounds BEFORE_RUN AFTER_RUN [--least 2] [--rounding SHARE] [--usage BEFORE.json AFTER.json]

Both runs began with the same weights and settings. Every round that both finished gets one word:

- `equal`: the same games, weights and learner state (the optimiser's too), by their hashes: equal in every byte;
- `within_rounding`: the same games, and each network's weights are at most `--rounding` apart. That is the distance
  between the two as a share of the way the network moved since the start. Without the option there is no such word:
  a limit is chosen before the numbers are seen;
- `different`: anything else. `other` names the hashes that differ.

The answer for the runs is the worst word of their rounds. In place of a good one it is `not_all_rounds` when a run has
rounds that the other has not (`only_one_run`), or `too_few_rounds` with fewer than `--least` of them. The
exit code is 0 only for `equal` and `within_rounding`.

`--usage` puts two usage records beside each other (`speed_test.PhaseWatch.generations`: the seconds of each phase and
the use of the GPU and the processors in it). It only reads the runs.
"""

# ruff: noqa: E501  (prose reads better unwrapped)
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import deserialize

WORDS = ("equal", "within_rounding", "different")
HASHES = ("training_set_hash", "checkpoints", "learner_state_hash")


def rounds_of(run: Path) -> dict[int, dict[str, Any]]:
    """The manifest of every finished round."""
    found = (run / "generations").glob("g*/manifest.json")
    return {int(path.parent.name[1:]): json.loads(path.read_text()) for path in found}


def weights(run: Path, facts: dict[str, Any], role: str) -> torch.Tensor:
    """A network's numbers after a round, one after the other (a checkpoint holds float32 only)."""
    path = run / "checkpoints" / f"{facts['checkpoints'][role]}.safetensors"
    held = dict(deserialize(path.read_bytes()))  # type: ignore[no-untyped-call]
    parts = [bytearray(held[name]["data"]) for name in sorted(held)]
    return torch.cat([torch.frombuffer(part, dtype=torch.float32) for part in parts]).double()


def compare(before: Path, after: Path, rounding: float | None = None) -> dict[str, Any]:
    old, new = rounds_of(before), rounds_of(after)
    first = min(old)
    if first not in new or old[first]["checkpoints"] != new[first]["checkpoints"]:
        raise SystemExit("the runs began with other weights: nothing to compare")
    both = sorted((old.keys() & new.keys()) - {first})
    if not both:
        raise SystemExit("there is no round that both runs finished")
    rounds: list[dict[str, Any]] = []
    for number in both:
        a, b = old[number], new[number]
        other = [name for name in HASHES if a[name] != b[name]]
        found: dict[str, Any] = {"round": number, "verdict": "different" if other else "equal"}
        if other:
            found["other"] = other
        if "checkpoints" in other:
            apart = {}
            for role in sorted(a["checkpoints"]):
                start, one, two = (
                    weights(run, facts, role)
                    for run, facts in ((before, old[first]), (before, a), (after, b))
                )
                apart[role] = float((two - one).norm() / (one - start).norm())
            found["weights_apart"] = apart
            near = rounding is not None and all(far <= rounding for far in apart.values())
            if near and "training_set_hash" not in other:
                found["verdict"] = "within_rounding"
        rounds.append(found)
    return {
        "verdict": max((r["verdict"] for r in rounds), key=WORDS.index),
        "rounds": rounds,
        "rounding": rounding,
        "only_one_run": sorted(old.keys() ^ new.keys()),
    }


def beside(before: Path, after: Path) -> list[dict[str, Any]]:
    """Per round, each phase's seconds and use before and after (None where it did not run)."""
    old, new = (json.loads(path.read_text()) for path in (before, after))
    return [
        {name: {"before": a.get(name), "after": b.get(name)} for name in sorted(a.keys() | b.keys())}
        for a, b in zip(old, new, strict=False)
    ]  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--least", type=int, default=2, help="rounds a proof needs")
    parser.add_argument("--rounding", type=float, help="largest distance that counts as rounding")
    parser.add_argument("--usage", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args(argv)
    found = compare(args.before, args.after, args.rounding)
    good = found["verdict"] != "different"
    if good and found["only_one_run"]:
        found["verdict"], good = "not_all_rounds", False
    elif good and len(found["rounds"]) < args.least:
        found["verdict"], good = "too_few_rounds", False
    if args.usage is not None:
        found["usage"] = beside(*args.usage)
    print(json.dumps(found), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
