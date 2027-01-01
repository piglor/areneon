"""Synthetic teams over everything the engine supports, for CI: teams.py OUT COUNT SEED"""

import random
import sys

from ninjask import supported_test_team

F = "gen9championsvgc2026regmd"
rng = random.Random(f"fast-check/{sys.argv[3]}")
out = set()
while len(out) < int(sys.argv[2]):
    t = supported_test_team(F, rng, size=6)
    if all(len(set(m)) == len(m) for m in (s.split("|")[4].split(",") for s in t.split("]"))):
        out.add(t)
open(sys.argv[1], "w").write("\n".join(sorted(out)) + "\n")  # noqa: SIM115
