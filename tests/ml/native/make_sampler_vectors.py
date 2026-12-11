"""Golden vectors of the native loop's sampler and policy identity (ADR-032 section 4, step L0).

Python is the reference: run `python tests/ml/native/make_sampler_vectors.py` to rewrite
`fixtures/native-loop/sampler-vectors.json`. The Rust crate (`crates/areneon-loop`) and the
TypeScript `sampleU` / `policyId` are pinned to the same file; a Python test requires it fresh.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from areneon_ml.loop.records import policy_id
from areneon_ml.worker import sampler

from tests.ml.native.sampler_reference import (
    SplitMix,
    case_probabilities,
    draw_u,
    f32_bits,
    f32_from_bits,
)

OUT = Path(__file__).resolve().parents[3] / "fixtures" / "native-loop" / "sampler-vectors.json"

FEATURES = "c0ba6961fb75fcca35b5c090cfb46de400bcecf7557b0a1b65f6b1945f489512"
BUCKETS = [
    *({"max_candidates": m, "rows": 512} for m in (16, 32, 64, 128, 384)),
    {"max_candidates": 1024, "rows": 128},  # the default buckets (ADR-032 erratum A1, #1602)
]


def native_wave(buckets: list[dict[str, int]] = BUCKETS) -> dict[str, Any]:
    return {
        "kind": "native-wave",
        "device": "cuda",
        "precision": "fp32",
        "tf32": False,
        "buckets": buckets,
        "native_observation": {"commit": "d" * 40, "corpus_sha256": "e" * 64},
    }


def u_cases() -> list[dict[str, Any]]:
    labels = [
        ("sodium,00000000000000000000000000000000", 0, "p1", "policy:" + "0" * 64, 1),
        ("sodium,0123456789abcdef0123456789abcdef", 7, "p2", "random-legal@v1", 12),
        ("sodium,ffffffffffffffffffffffffffffffff", 767, "p1", "damage-aware@v3", 40),
        ("sodium,deadbeefdeadbeefdeadbeefdeadbeef", 12345, "p2", "policy:" + "ab" * 32, 3),
    ]
    return [
        {
            "seed": s,
            "game": g,
            "player": p,
            "policy_id": i,
            "request_seq": r,
            "u": draw_u(s, g, p, i, r),
        }
        for s, g, p, i, r in labels
    ]


def select_case(raw: list[float], u: int, min_ppm: int | None) -> dict[str, Any]:
    probabilities = [f32_from_bits(f32_bits(p)) for p in raw]
    spec: dict[str, Any] = {"kind": "sample", "u": u}
    if min_ppm is not None:
        spec["truncation"] = {"kind": "threshold", "min_ppm": min_ppm}
    case: dict[str, Any] = {
        "probabilities_f32_bits": [f32_bits(p) for p in probabilities],
        "u": u,
        "min_ppm": min_ppm,
        "chosen": sampler.select(probabilities, spec),
        "argmax": sampler.select(probabilities, {"kind": "argmax"}),
    }
    if min_ppm is not None:
        case["truncated_f32_bits"] = [f32_bits(p) for p in sampler.truncate(probabilities, min_ppm)]
    return case


def select_cases() -> list[dict[str, Any]]:
    top = 2**53 - 1
    hand: list[tuple[list[float], int, int | None]] = [
        ([1.0], 0, None),
        ([1.0], top, None),
        ([0.5, 0.5], 2**52 - 1, None),
        ([0.5, 0.5], 2**52, None),  # the sum 0.5 does not exceed 0.5: the second
        ([0.25, 0.25, 0.25, 0.25], top, None),
        ([0.0, 0.0, 1.0, 0.0], 0, None),  # zeros never chosen; the padding stays unpicked
        ([0.0, 0.0, 1.0, 0.0], top, None),
        ([0.1, 0.4, 0.4, 0.1], 0, 150_000),  # a tie at the top: the first highest is kept
        ([0.05, 0.9, 0.05], 0, 100_000),
        ([0.05, 0.9, 0.05], top, 100_000),
        ([0.02, 0.01, 0.01], top, 999_999),  # nothing but the top survives
    ]
    cases = [select_case(p, u, m) for p, u, m in hand]
    rng = SplitMix(20261130)
    for _ in range(200):
        probabilities = case_probabilities(rng)
        u = rng.next() >> 11
        draw = rng.next()
        min_ppm = 1 + (draw >> 1) % 999_999 if draw % 2 == 0 else None
        cases.append(select_case(probabilities, u, min_ppm))
    return cases


def policy_id_cases() -> list[dict[str, Any]]:
    a, b = "a" * 64, "b" * 64
    spec: list[dict[str, Any]] = [
        {"features": FEATURES, "inference": native_wave()},  # the ADR-032 section 4 vector
        {"inference": native_wave()},
        {"features": FEATURES, "inference": native_wave([{"max_candidates": 8, "rows": 64}])},
        {"features": FEATURES, "inference": native_wave(), "temperature_ppm": 700_000},
        {"inference": native_wave(), "truncation": {"kind": "threshold", "min_ppm": 20_000}},
        {
            "features": FEATURES,
            "inference": native_wave(),
            "temperature_ppm": 500_000,
            "truncation": {"kind": "threshold", "min_ppm": 1_000},
        },
    ]
    return [
        {
            "preview": a,
            "battle": b,
            "mode": "sample",
            **kwargs,
            "id": policy_id(a, b, "sample", **kwargs),
        }
        for kwargs in spec
    ]


def build() -> dict[str, Any]:
    return {
        "u": u_cases(),
        "select": select_cases(),
        "policy_ids": policy_id_cases(),
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
