"""Today's learner against `--learner-shared-parts` on one played generation, printed as one JSON line.

    python scripts/learner_path_check.py --run-dir RUN --engine-data ENGINE_DATA.json [--generation 1]

Each learner starts from the run's first weights. The answer holds:

- `agreement`: the loss and each parameter's gradient of the first Battle step of both paths, on the generation's widest
  decisions and on its narrowest ones (decisions with a single candidate, when there are enough);
- `screening`: each path at each of `--micro-batches`, on a quarter of the games, after an update on the widest
  decisions. A setting that needs more GPU memory than there is says `out_of_memory`. On a GPU today's learner runs
  without and with CUDA graphs, or `graphs` says why it cannot have them. `weights_apart` is how far the weights ended
  from those of today's learner at the first size, as a share of the way they moved;
- `finals`: the fastest setting of each side on all games, in the order A, B, B, A. Each learner takes two updates on the
  same games, as a run's learner lives on: the second one is the lasting speed;
- `repeat`: whether the same step twice, and the same whole update twice, gives the same bits;
- `not_repeatable`: the operations PyTorch warned about because it has no repeatable form of them;
- `left_out`: what did not fit in `--seconds`; sizes are left out of the screening before the finals are.

Compare `reserved_mib`, not `allocated_mib`: the memory a CUDA graph keeps for itself is only in the first. A line on
stderr says when each part is done. The answer is also printed when the program is ended early by SIGTERM or an error.
It writes nothing to the run.
"""

# ruff: noqa: E501  (prose reads better unwrapped)
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import signal
import sys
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
#: The settings are first timed on one game in this many, and only the fastest of each side on all of them.
SCREEN_SHARE = 4
#: How often each finalist runs.
TURNS = 2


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


def let_go(device: torch.device) -> None:
    """Give back the memory of learners that are no longer used."""
    gc.collect()
    if device.type == "cuda":  # pragma: no cover - needs a GPU
        torch.cuda.empty_cache()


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
        let_go(self.device)  # every learner starts without the memory of the one before it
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
    setting: Setting, games: Sequence[Trajectory], path: str, warm: Sequence[Trajectory] = ()
) -> tuple[dict[str, Any], torch.Tensor]:
    """Two whole updates of one learner, timed, with their peak memory; and the weights they end with."""
    cuda = setting.device.type == "cuda"
    let_go(setting.device)
    if cuda:  # pragma: no cover - needs a GPU
        torch.cuda.reset_peak_memory_stats(setting.device)
    facts: dict[str, Any] = {"path": path, "micro_batch": setting.micro_batch}
    if cuda:  # pragma: no cover - needs a GPU
        facts["reserved_before_mib"] = torch.cuda.memory_reserved(setting.device) // MIB
    if warm:
        setting.learner(Learner, path).train(warm)
    learner = setting.learner(Learner, path)
    seconds = []
    for _ in range(2):
        started = time.monotonic()
        learner.train(games)
        after = weights(learner).cpu()  # waits for the device
        seconds.append(round(time.monotonic() - started, 3))
    facts |= {"seconds": seconds, "passes": learner.last_passes()}
    if cuda:  # pragma: no cover - needs a GPU
        facts["allocated_mib"] = torch.cuda.max_memory_allocated(setting.device) // MIB
        facts["reserved_mib"] = torch.cuda.max_memory_reserved(setting.device) // MIB
    return facts, after


class Clock:
    """What still fits in the time that was given, and what was left out because it did not."""

    def __init__(self, seconds: float | None) -> None:
        self.started = time.monotonic()
        self.seconds = seconds
        self.left_out: list[str] = []

    def fits(self, name: str, needs: float) -> bool:
        spent = time.monotonic() - self.started
        fits = self.seconds is None or spent + needs <= self.seconds
        if not fits:
            self.left_out.append(name)
            self.say(f"{name}: left out, it needs about {needs:.0f} s")
        return fits

    def say(self, text: str) -> None:
        print(f"[{time.monotonic() - self.started:.0f} s] {text}", file=sys.stderr, flush=True)


def tried(
    clock: Clock, name: str, setting: Setting, games: Sequence[Trajectory], path: str, **more: Any
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """`update`, with too little GPU memory as an answer."""
    found: tuple[dict[str, Any], torch.Tensor | None]
    try:
        found = update(setting, games, path, **more)
    except torch.OutOfMemoryError:
        found = ({"path": path, "micro_batch": setting.micro_batch, "out_of_memory": True}, None)
    clock.say(f"{name}: {found[0].get('seconds', 'out of memory')}")
    return found


def fastest(ran: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fastest setting so far of today's learner, plain or with graphs, and of the shared parts."""
    best = []
    for ours in (False, True):
        done = [r for r in ran if (r["path"] == "shared") is ours and "seconds" in r]
        if done:
            best.append(min(done, key=lambda r: r["seconds"][1]))
    return best


def forecast(one: dict[str, Any]) -> float:
    """Seconds of one final of a screened setting."""
    return float(SCREEN_SHARE * sum(one["seconds"]))


def screen(
    facts: dict[str, Any],
    clock: Clock,
    setting: Setting,
    games: Sequence[Trajectory],
    sizes: Sequence[int],
) -> list[dict[str, Any]]:
    """Each path at each size on a part of the games, and the fastest setting of each side."""
    part = [t for role in ROLES for t in [g for g in games if g.role == role][::SCREEN_SHARE]]
    try:
        setting.learner(Learner, "graphs")
        paths, facts["graphs"] = ["shared", "today", "graphs"], {"used": True}
    except LearnerError as error:
        paths, facts["graphs"] = ["shared", "today"], {"used": False, "reason": str(error)}
    # today's at the first size is what the weights are compared with
    plans = [("today", sizes[0]), *((path, size) for size in sizes for path in paths)]
    wide = by_width(games, setting.config.ppo.minibatch_size, True)
    ran: list[dict[str, Any]] = []
    facts["screening"] = {"share_of_games": f"1/{SCREEN_SHARE}", "ran": ran}
    before = weights(setting.learner(Learner)).cpu()
    first: torch.Tensor | None = None
    longest = 0.0
    for path, size in dict.fromkeys(plans):
        name = f"screening {path} at {size}"
        # the finals decide, so their time is kept free: sizes are left out before they are
        if not clock.fits(name, longest + TURNS * sum(map(forecast, fastest(ran)))):
            continue
        started = time.monotonic()
        at = dataclasses.replace(setting, micro_batch=size)
        found, after = tried(clock, name, at, part, path, warm=wide)
        longest = max(longest, time.monotonic() - started)
        ran.append(found)
        if after is None:
            continue
        first = after if first is None else first
        found["weights_apart"] = float((after - first).norm() / (first - before).norm())
    return fastest(ran)


def finals(
    facts: dict[str, Any],
    clock: Clock,
    setting: Setting,
    games: Sequence[Trajectory],
    best: Sequence[dict[str, Any]],
) -> None:
    """The two fastest settings on all games, in turns and back, so that a machine that slows down slows both."""
    ran: list[dict[str, Any]] = []
    facts["finals"] = {"ran": ran}
    after: dict[str, list[torch.Tensor]] = {}
    for one in (*best, *reversed(best)):
        path, size = one["path"], one["micro_batch"]
        name = f"all games, {path} at {size}"
        known = [sum(r["seconds"]) for r in ran if "seconds" in r and r["path"] == path]
        if not clock.fits(name, max(known, default=forecast(one))):
            continue
        at = dataclasses.replace(setting, micro_batch=size)
        found, end = tried(clock, name, at, games, path)
        ran.append(found)
        if end is not None:
            after.setdefault(path, []).append(end)
    facts["repeat"] |= {
        f"update_{path}": torch.equal(*pair) for path, pair in after.items() if len(pair) == TURNS
    }


def compare(
    facts: dict[str, Any],
    clock: Clock,
    setting: Setting,
    games: Sequence[Trajectory],
    sizes: Sequence[int],
) -> None:
    size = setting.config.ppo.minibatch_size
    wide, narrow = by_width(games, size, True), by_width(games, size, False)
    facts["agreement"] = {}
    for name, some in (("widest", wide), ("narrowest", narrow)):
        facts["agreement"][name] = agreement(setting, some)
    (loss, grads), (loss_b, grads_b) = (first_step(setting, wide, "shared") for _ in range(2))
    same = torch.equal(loss, loss_b) and all(torch.equal(g, grads_b[n]) for n, g in grads.items())
    facts["repeat"] = {"step": same}
    clock.say(f"one step of both paths compared; the same step twice gives the same bits: {same}")
    finals(facts, clock, setting, games, screen(facts, clock, setting, games, sizes))


def _sizes(text: str) -> list[int]:
    found = sorted({int(part) for part in text.split(",")})
    if found[0] < 1:
        raise ValueError
    return found


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--engine-data", type=Path, required=True)
    parser.add_argument("--generation", type=int, default=1)
    parser.add_argument(
        "--micro-batches", type=_sizes, default=[64], help="sizes to try, such as 64,128,256"
    )
    parser.add_argument("--resident-mb", type=int, help="as the run's --learner-resident-mb")
    parser.add_argument("--load-processes", type=int, default=1)
    parser.add_argument(
        "--seconds", type=float, help="leave out what would not end within this time"
    )
    args = parser.parse_args(argv)
    config = read_run_config(json.loads((args.run_dir / "run-config.json").read_text()))
    if config.warm_start is not None or config.ppo.anchor is not None:
        raise SystemExit("a run with a warm start or an anchor is not compared here")
    game = GameData.from_table(json.loads(args.engine_data.read_text()))
    played = layout.generation_dir(args.run_dir, args.generation)
    training_set = layout.read_json(played / "training-set.json")
    ppo = config.ppo
    clock = Clock(args.seconds)
    facts: dict[str, Any] = {"format": "learner-path-check/2", "complete": False}
    # a time limit around this program ends it with SIGTERM: what was measured is still printed
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("ended from outside"))
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        try:
            setting = Setting(
                config, game, configure_learner(config), args.micro_batches[0], args.resident_mb
            )
            cuda = setting.device.type == "cuda"
            facts["torch"] = torch.__version__
            facts["device"] = torch.cuda.get_device_name() if cuda else "cpu"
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
            clock.say(f"{len(games)} trajectories loaded")
            compare(facts, clock, setting, games, args.micro_batches)
            facts["complete"] = not clock.left_out
        finally:
            said = {str(w.message).split("\n", 1)[0][:200] for w in warned}
            facts["not_repeatable"] = sorted(text for text in said if "deterministic" in text)
            facts["left_out"] = clock.left_out
            print(json.dumps(facts), flush=True)
    return facts


if __name__ == "__main__":
    main()
