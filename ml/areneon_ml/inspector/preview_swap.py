"""``python -m areneon_ml.inspector.preview_swap``: does the Team Preview network read the teams?

A read-only report on one stored generation of a single-lineage run. It asks the generation's
Preview network about a seeded sample of stored Team Preview decisions, then asks again with the
opponent's six of another decision, and with another own six, and says how far the answer moves.

It is the swap of :mod:`areneon_ml.inspector.checkpoint_health` on its own, for the Preview network
alone, with two numbers more (the share of new first choices, and how far the value moves), and it
can take the decisions of another generation when the generation's own were deleted. That check
stays what the training loop uses; this report judges nothing.

It prints numbers only: no team, species, checkpoint or path. See ``docs/preview-swap.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from areneon_ml.inspector.checkpoint_health import (
    DEFAULT_SEED,
    EXIT_ERROR,
    EXIT_OK,
    SAMPLE_SIZE,
    HealthError,
    Scored,
    _checkpoint,
    _encode,
    _format_id,
    _require_swaps,
    _swapped,
    read_decisions,
    score,
    sensitivity,
)
from areneon_ml.inspector.population_model import run_is_population
from areneon_ml.loop import layout
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.private.own_paths import OwnPathError, assert_own_path
from areneon_ml.private.owner_session import agent_refusal_code
from areneon_ml.regulation import engine_data_path

ROLE = "preview"
#: A checkpoint is named by its hash, and a refusal of the checkpoint reader repeats it.
_HASH = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Swap:
    """How far the answers move, as means over the decisions."""

    #: The probability that moves to other choices: 0 is no change, 1 is a complete one.
    total_variation: float
    #: The share of decisions whose most likely choice is another one after the swap.
    top_changed: float
    #: The distance the network's value moves.
    value_moved: float


def measure(before: Scored, after: Scored) -> Swap:
    """The change between two scorings of the same decisions."""
    pairs = zip(before.logits, after.logits, strict=True)
    changed = [int(a.argmax()) != int(b.argmax()) for a, b in pairs]
    return Swap(
        sensitivity(before, after).total_variation,
        sum(changed) / len(changed),
        float((before.value - after.value).abs().mean()),
    )


def _finite(scored: Scored) -> bool:
    return all(bool(torch.isfinite(part).all()) for part in (*scored.logits, scored.value))


def swap_report(
    run_dir: Path,
    generation: int,
    *,
    decisions_of: int | None = None,
    seed: int = DEFAULT_SEED,
    size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """The report on ``generation``'s Preview network; the run directory is only read.

    ``decisions_of`` names the generation whose stored decisions are asked. Default: its own, and
    for generation 0, which has none, those of generation 1.
    """
    if run_is_population(run_dir):
        raise HealthError("a population run is not supported")
    asked = max(generation, 1) if decisions_of is None else decisions_of
    if generation < 0 or asked < 1:
        raise HealthError("a generation is a number from 0, one with decisions is a number from 1")
    table = engine_data_path(_format_id(run_dir, generation))
    game = GameData.from_table(json.loads(table.read_text(encoding="utf-8")))
    net = _checkpoint(run_dir, generation, ROLE, game)
    stream = layout.generation_dir(run_dir, asked) / "stream.jsonl"
    decisions = read_decisions(stream, ROLE, size, seed)
    encoder = Encoder(game, net.config.encoder)
    kept, theirs, ours = _swapped(encoder, decisions)
    _require_swaps(decisions, kept)
    if not kept:
        raise HealthError("no two decisions of the sample differ in both teams")
    before = score(net, _encode(encoder, [decisions[i] for i in kept]))
    opponent, own = score(net, theirs), score(net, ours)
    if not all(map(_finite, (before, opponent, own))):
        raise HealthError("the network's answers are not finite numbers: it has diverged")
    value_sd = float(before.value.std()) if len(kept) > 1 else 0.0
    return {
        "generation": generation,
        "decisions_of": asked,
        "seed": seed,
        "decisions": len(kept),
        "left_out": len(decisions) - len(kept),
        "value_sd": value_sd,
        "opponent": asdict(measure(before, opponent)),
        "own": asdict(measure(before, own)),
    }


def text(report: dict[str, Any]) -> str:
    left_out = f", {report['left_out']} left out" if report["left_out"] else ""
    lines = [
        f"generation {report['generation']}, Team Preview: {report['decisions']} decisions of"
        f" generation {report['decisions_of']}{left_out}, seed {report['seed']}",
        f"value standard deviation {report['value_sd']:.4f}",
    ]
    for name, key in (("opponent's six", "opponent"), ("own six", "own")):
        found = report[key]
        lines.append(
            f"{name} swapped: {found['total_variation']:.2%} of the probability moves,"
            f" another first choice in {found['top_changed']:.2%},"
            f" value moves by {found['value_moved']:.4f}"
        )
    return "\n".join(lines)


def _refuse_private_ancestry(run_dir: Path, generation: int) -> None:
    """In an agent's session, a network whose record says it learned on private teams, wherever the
    run lies. A record that cannot be read is refused by the report itself, in its own words."""
    if agent_refusal_code(os.environ) is None:
        return
    folder = layout.generation_dir(run_dir, generation) / "records"
    try:
        record = layout.read_json(folder / f"{ROLE}.json")
    except (layout.RunDirError, OSError):
        return
    if isinstance(record, dict) and record.get("data_class") == "private":
        raise OwnPathError(
            "the network learned on private teams: it is for the owner's own terminal only"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m areneon_ml.inspector.preview_swap",
        description="Report how far the Team Preview network's answers move with the teams.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument(
        "--decisions-of", type=int, help="the generation whose stored decisions are asked"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sample seed")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    try:
        assert_own_path("--run-dir", args.run_dir, os.environ)
        _refuse_private_ancestry(args.run_dir, args.generation)
        report = swap_report(
            args.run_dir, args.generation, decisions_of=args.decisions_of, seed=args.seed
        )
    except (HealthError, OwnPathError) as error:
        print(f"error: {_HASH.sub('(id)', str(error))}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as error:  # its words can hold a path or a line of a stored game
        print(f"error: the report cannot be made ({type(error).__name__})", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(report, sort_keys=True) if args.json else text(report))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
