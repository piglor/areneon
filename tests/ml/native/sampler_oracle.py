"""Prints the Python worker's choices for the splitmix-driven cases (the Rust 10^6 test).

usage: sampler_oracle.py N SEED

The sampler module is loaded by path: it imports only the standard library.
Output: one chosen index per line; truncation is set when the case's third draw is even.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from tests.ml.native.sampler_reference import SplitMix, case_probabilities

SAMPLER = Path(__file__).resolve().parents[3] / "ml" / "areneon_ml" / "worker" / "sampler.py"


def load_sampler() -> ModuleType:
    spec = importlib.util.spec_from_file_location("areneon_sampler_under_test", SAMPLER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    count, seed = int(sys.argv[1]), int(sys.argv[2])
    sampler = load_sampler()
    rng = SplitMix(seed)
    out: list[str] = []
    for _ in range(count):
        probabilities = case_probabilities(rng)
        u = rng.next() >> 11
        draw = rng.next()
        sampling: dict[str, object] = {"kind": "sample", "u": u}
        if draw % 2 == 0:
            sampling["truncation"] = {"kind": "threshold", "min_ppm": 1 + (draw >> 1) % 999_999}
        out.append(f"{sampler.select(probabilities, sampling)}")
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
