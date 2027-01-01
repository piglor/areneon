"""Does the learner's `normalise` give other bytes on another maker's processor?

Each run prints the same made-up rounds' results as one line a round; the logs of an Intel and an
AMD machine are then compared. Every step of `normalise` is printed, so the first that differs is
seen: the mean, the mean square, its square root, and the whole result."""

import math
import random
import struct
import sys
from pathlib import Path

import torch
from vector_width import KINDS, ROUNDS, advantages, digest, exact, ppo


def bits(value):
    return struct.pack(">f", value).hex()


def main():
    torch.set_num_threads(1)  # as the learner
    info = Path("/proc/cpuinfo").read_text().splitlines()
    for name in ("vendor_id", "model name"):
        print("MACHINE", next((line for line in info if line.startswith(name)), "?"))
    print("MACHINE torch", torch.__version__, torch.backends.cpu.get_cpu_capability())
    draw = random.Random(1)
    some = torch.tensor([draw.uniform(0.001, 0.25) for _ in range(200_000)])
    right = torch.tensor([math.sqrt(v) for v in some.tolist()])
    alone = torch.stack([v.sqrt() for v in some[:20_000]])
    print(
        f"ROOTS not correctly rounded: {int((some.sqrt() != right).sum())} of 200000 together, "
        f"{int((alone != right[:20_000]).sum())} of 20000 one by one"
    )
    of = ppo()
    for kind in KINDS:
        for number in range(ROUNDS):
            given = advantages(of, kind, number)
            mean = given.mean()
            square = (given - mean).pow(2).mean()
            steps = [bits(float(v)) for v in (mean, square, square.sqrt())]
            print("ROW", kind, number, digest(given), *steps, digest(of.normalise(given)),
                  digest(exact(given)))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
