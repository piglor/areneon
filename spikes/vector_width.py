"""Does the learner's `normalise` give other bytes with another vector width of the processor?

    python vector_width.py        the processor, then the real function at each width, compared
    python vector_width.py one    (started by the first form, with ATEN_CPU_CAPABILITY set)

Made-up advantages only: game results less made-up values, through the learner's own `gae`. The
inputs are made with Python's own numbers, so they are the same at every width; that is compared
too."""

import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

PPO = Path(__file__).resolve().parents[1] / "ml/areneon_ml/learner/ppo.py"
ROUNDS = 100
# Trained seats a round, and the mean and spread of their decisions (None: one each).
KINDS = {"preview": (3840, None), "battle": (3840, (8.8, 3.0))}
WIDTHS = ("default", "avx2", "avx512")


def ppo():
    spec = importlib.util.spec_from_file_location("ppo", PPO)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ppo"] = module
    spec.loader.exec_module(module)
    return module


def digest(tensor):
    return hashlib.sha256(json.dumps(tensor.view(torch.int32).tolist()).encode()).hexdigest()[:16]


def advantages(of, kind, number):
    """One round's advantages before they are normalised."""
    games, lengths = KINDS[kind]
    draw = random.Random(f"{kind}-{number}")
    found = []
    for _ in range(games):
        steps = 1 if lengths is None else max(1, round(draw.gauss(*lengths)))
        score = float(draw.getrandbits(1))
        values = [
            min(1.0, max(0.0, 0.2 + 0.6 * score * (t / steps) + draw.gauss(0.1, 0.12)))
            for t in range(steps)
        ]
        found.append(of.gae(of.terminal_rewards(steps, score), torch.tensor(values), 1.0, 0.8)[0])
    return torch.cat(found)


def exact(values):
    """A proposal: correctly rounded sums in float64, so no width, thread or order can matter."""
    given = values.tolist()
    mean = math.fsum(given) / len(given)
    centred = [v - mean for v in given]
    scale = math.sqrt(math.fsum(c * c for c in centred) / len(given)) + 1e-8
    return torch.tensor([c / scale for c in centred], dtype=values.dtype)


def one():
    torch.set_num_threads(1)  # as the learner
    of, out = (
        ppo(),
        {"capability": torch.backends.cpu.get_cpu_capability(), "torch": torch.__version__},
    )
    for kind in KINDS:
        rows = []
        for number in range(ROUNDS):
            given = advantages(of, kind, number)
            now, new = of.normalise(given), exact(given)
            far = float((now.double() - new.double()).abs().max())
            rows.append([digest(given), digest(now), digest(new), far, given.numel()])
        out[kind] = rows
    print(json.dumps(out))


def main():
    info = Path("/proc/cpuinfo").read_text().splitlines()
    flags = next((line.split(":", 1)[1].split() for line in info if line.startswith("flags")), [])
    print(
        "processor:",
        next(
            (line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), "?"
        ),
    )
    print(
        "vector instructions:", " ".join(sorted(f for f in flags if f.startswith(("avx", "fma"))))
    )
    found = {}
    for width in WIDTHS:
        if (
            width == "avx512" and "avx512f" not in flags
        ):  # torch does not check: it would end with an illegal instruction
            continue
        done = subprocess.run(
            [sys.executable, "-W", "ignore", __file__, "one"],
            env=os.environ | {"ATEN_CPU_CAPABILITY": width},
            capture_output=True,
            text=True,
            check=True,
        )
        found[width] = json.loads(done.stdout)
        print(f"asked for {width}: torch {found[width]['torch']} uses {found[width]['capability']}")
    print(
        "exact sums equal at every width tried:",
        all(
            one[kind][n][2] == found["avx2"][kind][n][2]
            for one in found.values()
            for kind in KINDS
            for n in range(ROUNDS)
        ),
    )
    if found.get("avx512", {}).get("capability") != "AVX512":
        print("NO ANSWER: this processor has no AVX512")
        return 3
    a, b = found["avx2"], found["avx512"]
    for kind in KINDS:
        rows = list(zip(a[kind], b[kind], strict=True))
        same = [sum(x[i] == y[i] for x, y in rows) for i in range(3)]
        print(
            f"{kind} ({rows[0][0][4]} advantages), of {len(rows)} rounds equal with AVX2 and "
            f"AVX512: input {same[0]}, normalise {same[1]}, exact sums {same[2]}; farthest "
            f"from exact: {max(r[3] for r in a[kind] + b[kind]):.2e}"
        )
    either = sum(
        x[1] == y[1] and p[1] != q[1]
        for (x, y), (p, q) in zip(
            zip(a["battle"], b["battle"], strict=False),
            zip(a["preview"], b["preview"], strict=False),
            strict=False,
        )
    )
    print(f"battle equal and preview not: {either} of {ROUNDS}")
    return 0


if __name__ == "__main__":
    sys.exit(one() if sys.argv[1:] == ["one"] else main())
