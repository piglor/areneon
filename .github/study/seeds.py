# ruff: noqa
"""THROWAWAY (study branch only): how far rounding carries the weights of a tiny network in 300 steps, over many seeds.

Every way to run the same minibatches (three micro-batch sizes of today's code, two of the shared parts) is compared with every other one, so
the shared parts are held to the spread that today's code has within itself.
"""

import dataclasses, itertools, json, statistics as S, sys, time, warnings

warnings.filterwarnings("ignore")
import torch

from areneon_ml.learner.trainer import Learner
from scripts import learner_path_check as check
from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_trainer import trajs
from tests.ml.model.support import game

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
part, parts = int(sys.argv[1]), int(sys.argv[2])
base = tiny_config()
print(
    "CONFIG target_kl",
    base.ppo.target_kl,
    "epochs",
    base.ppo.epochs,
    "minibatch",
    base.ppo.minibatch_size,
)
games = trajs(base)
WAYS = {
    "today 5": ("today", 5),
    "today 7": ("today", 7),
    "today 3": ("today", 3),
    "shared 5": ("shared", 5),
    "shared 7": ("shared", 7),
}
for seed in range(part, 40, parts):
    config = dataclasses.replace(
        base, init_battle=100 + seed, init_preview=200 + seed, learner_seed=300 + seed
    )
    setting = check.Setting(config, game(), torch.device("cpu"), 5, None)
    start = check.weights(setting.learner(Learner))
    after, steps = {}, {}
    for name, (path, micro) in WAYS.items():
        learner = setting.learner(Learner, path, micro)
        count = [0]
        for o in {id(o): o for o in learner.optimisers.values()}.values():
            o.register_step_post_hook(lambda *_, c=count: c.__setitem__(0, c[0] + 1))
        while count[0] < 300:
            learner.train(games)
        after[name], steps[name] = check.weights(learner).double(), count[0]
    moved = float((after["today 5"] - start.double()).norm())
    print(
        "SEED",
        json.dumps(
            {
                "seed": seed,
                "steps": sorted(set(steps.values())),
                "apart": {
                    f"{a} | {b}": round(float((after[a] - after[b]).norm()) / moved, 5)
                    for a, b in itertools.combinations(WAYS, 2)
                },
            }
        ),
        flush=True,
    )
