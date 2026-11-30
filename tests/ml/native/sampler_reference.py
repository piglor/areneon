"""The Python reference of the native loop's sampler (ADR-032 section 4, step L0).

`areneon_ml.worker.sampler` decides the choice; `draw_u` is `sampleU` of the TypeScript harness
(first 53 bits of SHA-256 over the JCS of the stream label; for these ASCII and integer values the
compact sorted-key JSON text is the JCS). The vectors and the 10^6-draw oracle both use this module.
"""

from __future__ import annotations

import hashlib
import json
import struct

M64 = 2**64 - 1


def draw_u(seed: str, game: int, player: str, policy_id: str, request_seq: int) -> int:
    label = {
        "seed": seed,
        "game": game,
        "player": player,
        "policy_id": policy_id,
        "request_seq": request_seq,
    }
    text = json.dumps(label, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 11


def f32_bits(value: float) -> int:
    bits: int = struct.unpack("<I", struct.pack("<f", value))[0]
    return bits


def f32_from_bits(bits: int) -> float:
    value: float = struct.unpack("<f", struct.pack("<I", bits))[0]
    return value


class SplitMix:
    """splitmix64, written the same way in the Rust test, so both sides draw the same cases."""

    def __init__(self, seed: int) -> None:
        self.state = seed & M64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & M64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)


def case_probabilities(rng: SplitMix) -> list[float]:
    """1 to 24 candidates, integer weights (some zero), float32 shares of their sum."""
    count = 1 + rng.next() % 24
    weights = [0 if rng.next() % 5 == 0 else 1 + rng.next() % 1000 for _ in range(count)]
    if rng.next() % 7 == 0:  # a tie at the top
        weights[rng.next() % count] = 1000
        weights[rng.next() % count] = 1000
    if not any(weights):
        weights[rng.next() % count] = 1
    total = sum(weights)
    return [f32_from_bits(f32_bits(w / total)) for w in weights]
