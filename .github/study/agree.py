# ruff: noqa
"""THROWAWAY (study branch only): today's learner against the shared parts on real games, at the real network size, on a CPU.

python agree.py CONFIG ENGINE_DATA GENERATION_DIR...
"""

import dataclasses, json, random, sys, time, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
import torch

from areneon_ml.learner.config import read_run_config
from areneon_ml.learner.data import trajectories
from areneon_ml.learner.trainer import Learner, configure_learner
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES
from scripts import learner_path_check as check

torch.set_num_threads(4)
raw = json.loads(Path(sys.argv[1]).read_text())
raw["learner"]["device"] = "cpu"
config = read_run_config(raw)
game = GameData.from_table(json.loads(Path(sys.argv[2]).read_text()))
encoders = {r: Encoder(game, config.model.encoder) for r in ROLES}
ppo = config.ppo
found = []
for d in map(Path, sys.argv[3:]):
    ts = json.loads((d / "training-set.json").read_text())
    found += trajectories(
        d / "stream.jsonl",
        ts,
        encoders,
        ts["behaviour_policy_id"],
        4,
        routed_behaviour_policy_id=ts.get("routed_behaviour_policy_id"),
        shaping=ppo.shaping is not None,
        aux_moves=ppo.aux_moves is not None,
        aux_opponent=ppo.aux_opponent.heads if ppo.aux_opponent is not None else (),
    )
    break  # one generation is enough
setting = check.Setting(config, game, configure_learner(config), 32, None)
size = ppo.minibatch_size
turns = [(t, s) for t in found if t.role == "battle" for s in t.steps]
print(
    "GAMES",
    len(turns),
    "Battle decisions; minibatch",
    size,
    "d_model",
    config.model.d_model,
    flush=True,
)


def alone(picked):
    return [dataclasses.replace(t, steps=(s,)) for t, s in picked]


rng = random.Random(7)
batches = {
    "widest": check.by_width(found, size, True),
    "narrowest": check.by_width(found, size, False),
    **{f"random {n}": alone(rng.sample(turns, size)) for n in (1, 2, 3)},
}


def group(name):
    head = name.split(".")
    return ".".join(head[:2]) if head[0] in ("blocks", "slot_parts", "embeddings") else head[0]


for name, games in batches.items():
    widths = sorted(t.steps[0].query.pending.shape[0] for t in games)
    t0 = time.time()
    loss, grads = check.first_step(setting, games, "today")
    t1 = time.time()
    loss_c, grads_c = check.first_step(setting, games, "shared")
    t2 = time.time()
    loss_m, grads_m = check.first_step(dataclasses.replace(setting, micro_batch=16), games, "today")
    again = check.first_step(setting, games, "shared")
    assert grads.keys() == grads_c.keys() == grads_m.keys()
    rows = defaultdict(lambda: [0.0, 0.0, 0.0])
    for n, g in grads.items():
        r = rows[group(n)]
        r[0] += float(g.double().norm()) ** 2
        r[1] += float((grads_c[n].double() - g.double()).norm()) ** 2
        r[2] += float((grads_m[n].double() - g.double()).norm()) ** 2
    print(
        "AGREE",
        json.dumps(
            {
                "batch": name,
                "candidates": [widths[0], widths[len(widths) // 2], widths[-1]],
                "single": sum(w == 1 for w in widths),
                "loss": float(loss),
                "loss_apart_shared": abs(float(loss_c - loss)),
                "loss_apart_micro": abs(float(loss_m - loss)),
                "seconds": [round(t1 - t0, 1), round(t2 - t1, 1)],
                "same_bits_twice": torch.equal(again[0], loss_c)
                and all(torch.equal(again[1][n], g) for n, g in grads_c.items()),
                "groups": {
                    k: [
                        f"{(b / a) ** 0.5:.1e}" if a else "0",
                        f"{(c / a) ** 0.5:.1e}" if a else "0",
                        f"{a**0.5:.1e}",
                    ]
                    for k, (a, b, c) in sorted(rows.items())
                },
            }
        ),
        flush=True,
    )


def drift(config, work, encoders_game, seed, micro, updates):
    """Weights of today, today in half the micro-batch, and shared parts after the same updates; and the way they moved."""
    own = dataclasses.replace(
        config, init_battle=1000 + seed, init_preview=2000 + seed, learner_seed=3000 + seed
    )
    s = check.Setting(own, encoders_game, torch.device("cpu"), micro, None)
    start = check.weights(s.learner(Learner))
    steps = [0]
    out, marks = {}, {}
    for path, m in (
        ("today", micro),
        ("other", micro // 2),
        ("quarter", max(1, micro // 4)),
        ("shared", micro),
    ):
        learner = s.learner(Learner, "shared" if path == "shared" else "today", m)
        steps[0] = 0
        for o in {id(o): o for o in learner.optimisers.values()}.values():
            o.register_step_post_hook(lambda *_: steps.__setitem__(0, steps[0] + 1))
        marks[path] = []
        for _ in range(updates):
            learner.train(work)
            marks[path].append(check.weights(learner).clone())
        out[path] = marks[path][-1]
    line = []
    for k in range(updates):
        base = marks["today"][k]
        moved = float((base - start).norm())
        line.append(
            [
                round(float((marks[p][k] - base).norm()) / moved, 5)
                for p in ("shared", "other", "quarter")
            ]
        )
    return {"seed": seed, "steps": steps[0], "moved": moved, "shared_other_quarter_by_update": line}


# the real network and games, a small minibatch so that 300 steps fit a CPU
battle = [t for t in found if t.role == "battle"]
small = dataclasses.replace(config, ppo=dataclasses.replace(ppo, minibatch_size=32))
work, held = [], 0
for t in battle:
    if held * ppo.epochs >= 32 * 100:
        break
    work.append(t)
    held += len(t.steps)
for seed in range(4):
    t0 = time.time()
    print(
        "DRIFT real",
        json.dumps(drift(small, work, game, seed, 16, 3)),
        round(time.time() - t0),
        "s",
        flush=True,
    )
