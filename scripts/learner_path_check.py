"""Today's learner against `--learner-shared-parts` on one played generation, printed as one JSON line.

    python scripts/learner_path_check.py --run-dir RUN --engine-data ENGINE_DATA.json [--generation 1]

Each learner starts from the run's first weights. The answer holds:

- `agreement`: the loss and each parameter's gradient of the first Battle step of both paths, on the generation's widest
  decisions and on its narrowest ones (decisions with a single candidate, when there are enough);
- `repeat`: whether the same step twice, and the same whole update twice, gives the same bits;
- `updates`: seconds and peak memory of whole updates, in the order they ran, and how far apart the weights ended. Each
  learner takes two on the same games, as a run's learner lives on: the second one is the lasting speed. On a GPU today's
  learner is also timed with CUDA graphs, its fastest setting, or the answer says why it cannot have them;
- `not_repeatable`: the operations PyTorch warned about because it has no repeatable form of them.

It writes nothing to the run.
"""

# ruff: noqa: E501  (prose reads better unwrapped)
from __future__ import annotations

import argparse
import dataclasses
import json
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import Trajectory, trajectories
from areneon_ml.learner.ppo import LossParts
from areneon_ml.learner.trainer import Learner, LearnerError, configure_learner
from areneon_ml.loop import layout
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, init_network

MIB = 1 << 20


class Stop(Exception):
    """Ends an update after the step that was asked for."""


class Watched(Learner):
    """A learner that keeps its first Battle step's loss and gradients, and stops there."""

    first: tuple[torch.Tensor, dict[str, torch.Tensor]]

    def _accumulate(self, role: str, *args: Any) -> tuple[LossParts, torch.Tensor | None]:
        found = super()._accumulate(role, *args)
        if role != "battle":
            return found
        named = self.networks[role].named_parameters()
        self.first = (
            found[0].total.detach().clone(),
            {name: p.grad.detach().clone() for name, p in named if p.grad is not None},
        )
        raise Stop


@dataclasses.dataclass(frozen=True)
class Setting:
    config: RunConfig
    game: GameData
    device: torch.device
    micro_batch: int
    resident_mb: int | None

    def learner(
        self, kind: type[Learner], path: str = "today", micro_batch: int | None = None
    ) -> Learner:
        seeds = {"preview": self.config.init_preview, "battle": self.config.init_battle}
        return kind(
            self.config,
            {r: init_network(r, self.game, self.config.model, seeds[r]) for r in ROLES},
            self.device,
            micro_batch=micro_batch or self.micro_batch,
            resident_bytes=None if self.resident_mb is None else self.resident_mb * MIB,
            shared_parts=path == "shared",
            cuda_graphs=path == "graphs",
        )


def by_width(found: Sequence[Trajectory], size: int, widest: bool) -> list[Trajectory]:
    """The `size` widest or narrowest Battle decisions, each as a game of one turn."""
    turns = [(t, step) for t in found if t.role == "battle" for step in t.steps]
    turns.sort(key=lambda turn: turn[1].query.pending.shape[0], reverse=widest)
    return [dataclasses.replace(t, steps=(step,)) for t, step in turns[:size]]


def first_step(
    setting: Setting, games: Sequence[Trajectory], path: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    learner = setting.learner(Watched, path)
    assert isinstance(learner, Watched)
    try:
        learner.train(games)
    except Stop:
        return learner.first
    raise SystemExit("the generation holds no Battle decision")


def agreement(setting: Setting, games: Sequence[Trajectory]) -> dict[str, Any]:
    """The first step of both paths on `games`, and of today's in other micro-batches as the measure of plain rounding."""
    loss, grads = first_step(setting, games, "today")
    other = dataclasses.replace(setting, micro_batch=max(1, setting.micro_batch // 2))
    widths = [t.steps[0].query.pending.shape[0] for t in games]
    facts: dict[str, Any] = {
        "decisions": len(games),
        "candidates": [min(widths), max(widths)],
        "loss": float(loss),
    }
    for name, (loss_b, grads_b) in (
        ("shared", first_step(setting, games, "shared")),
        ("other_micro_batch", first_step(other, games, "today")),
    ):
        if grads.keys() != grads_b.keys():
            raise SystemExit(f"{name}: another set of parameters has a gradient")
        whole = float(torch.stack([g.norm() for g in grads.values()]).norm())
        # each parameter's difference beside its own gradient, and beside the whole one for those that are almost zero
        apart = {n: float((grads_b[n] - g).norm()) for n, g in grads.items()}
        own = {n: apart[n] / max(float(g.norm()), 1e-12) for n, g in grads.items()}
        facts[name] = {
            "loss_apart": abs(float(loss_b) - float(loss)),
            "gradient_apart": float(torch.tensor(list(apart.values())).norm()) / max(whole, 1e-12),
            "worst_parameters": [
                {
                    "name": n,
                    "apart": own[n],
                    "share_of_whole": float(grads[n].norm()) / max(whole, 1e-12),
                }
                for n in sorted(own, key=own.__getitem__, reverse=True)[:5]
            ],
        }
    return facts


def weights(learner: Learner) -> torch.Tensor:
    return torch.cat(
        [p.detach().flatten() for r in ROLES for p in learner.networks[r].parameters()]
    )


def update(
    setting: Setting, games: Sequence[Trajectory], path: str, micro_batch: int | None = None
) -> tuple[dict[str, Any], torch.Tensor]:
    """Two whole updates of one learner, timed, with their peak memory; and the weights they end with."""
    learner = setting.learner(Learner, path, micro_batch)
    cuda = setting.device.type == "cuda"
    if cuda:  # pragma: no cover - needs a GPU
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(setting.device)
    seconds = []
    for _ in range(2):
        started = time.monotonic()
        learner.train(games)
        after = weights(learner).cpu()  # waits for the device
        seconds.append(round(time.monotonic() - started, 3))
    facts: dict[str, Any] = {
        "path": path,
        "micro_batch": learner.micro_batch,
        "seconds": seconds,
        "passes": learner.last_passes(),
    }
    if cuda:  # pragma: no cover - needs a GPU
        facts["allocated_mib"] = torch.cuda.max_memory_allocated(setting.device) // MIB
        facts["reserved_mib"] = torch.cuda.max_memory_reserved(setting.device) // MIB
    return facts, after


def compare(setting: Setting, games: Sequence[Trajectory]) -> dict[str, Any]:
    size = setting.config.ppo.minibatch_size
    wide, narrow = by_width(games, size, True), by_width(games, size, False)
    facts: dict[str, Any] = {
        "format": "learner-path-check/1",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if setting.device.type == "cuda" else "cpu",
        "agreement": {
            "widest": agreement(setting, wide),
            "narrowest": agreement(setting, narrow),
        },
    }
    (loss, grads), (loss_b, grads_b) = (first_step(setting, wide, "shared") for _ in range(2))
    same_step = torch.equal(loss, loss_b) and all(
        torch.equal(g, grads_b[n]) for n, g in grads.items()
    )
    before = weights(setting.learner(Learner)).cpu()
    graphs: dict[str, Any] = {"used": True}
    try:
        setting.learner(Learner, "graphs")
    except LearnerError as error:
        graphs = {"used": False, "reason": str(error)}
    fastest = ["graphs"] if graphs["used"] else []
    # each path once before it is timed, then in turns and back, so that a machine that slows down slows all of them
    turn = ["today", *fastest, "shared"]
    for path in turn:
        update(setting, wide, path)
    ran = [update(setting, games, path) for path in (*turn, *reversed(turn))]
    after = {path: [w for facts_, w in ran if facts_["path"] == path] for path in turn}
    today, one = after["today"][0], after["shared"][0]
    halved, other = update(setting, games, "today", setting.micro_batch // 2 or 1)
    moved = float((today - before).norm())
    facts["repeat"] = {
        "step": same_step,
        **{f"update_{path}": torch.equal(*pair) for path, pair in after.items()},
    }
    facts["updates"] = {
        "ran": [*(found for found, _ in ran), halved],
        "graphs": graphs,
        "weights_moved": moved,
        "apart_shared": float((one - today).norm()) / moved,
        "apart_other_micro_batch": float((other - today).norm()) / moved,
    }
    return facts


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--engine-data", type=Path, required=True)
    parser.add_argument("--generation", type=int, default=1)
    parser.add_argument("--micro-batch", type=int, default=64)
    parser.add_argument("--resident-mb", type=int, help="as the run's --learner-resident-mb")
    parser.add_argument("--load-processes", type=int, default=1)
    args = parser.parse_args(argv)
    config = read_run_config(json.loads((args.run_dir / "run-config.json").read_text()))
    if config.warm_start is not None or config.ppo.anchor is not None:
        raise SystemExit("a run with a warm start or an anchor is not compared here")
    game = GameData.from_table(json.loads(args.engine_data.read_text()))
    played = layout.generation_dir(args.run_dir, args.generation)
    training_set = layout.read_json(played / "training-set.json")
    ppo = config.ppo
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        setting = Setting(
            config, game, configure_learner(config), args.micro_batch, args.resident_mb
        )
        games = trajectories(
            played / "stream.jsonl",
            training_set,
            {role: Encoder(game, config.model.encoder) for role in ROLES},
            training_set["behaviour_policy_id"],
            args.load_processes,
            routed_behaviour_policy_id=training_set.get("routed_behaviour_policy_id"),
            shaping=ppo.shaping is not None,
            aux_moves=ppo.aux_moves is not None,
            aux_opponent=ppo.aux_opponent.heads if ppo.aux_opponent is not None else (),
        )
        facts = compare(setting, games)
    said = {str(w.message).split("\n", 1)[0][:200] for w in warned}
    facts["not_repeatable"] = sorted(text for text in said if "deterministic" in text)
    print(json.dumps(facts), flush=True)
    return facts


if __name__ == "__main__":
    main()
