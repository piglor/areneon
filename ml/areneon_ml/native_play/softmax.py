"""The tempered masked softmax of the native inference (ADR-032 §4).

``softmax(logits * (10^6 / temperature_ppm))`` in float32, the factor computed once in float64 as
``NetworkScorer.probabilities`` does (and skipped at the default temperature, so the default
path is the untempered softmax). Padded candidates are masked out; for a row with no padding the
result is the very computation the worker does for a batch of one.
"""

from __future__ import annotations

import torch

FULL_TEMPERATURE_PPM = 1_000_000


def temperature_factor(temperature_ppm: int) -> float | None:
    """The logit scale as a float64, or None at the default temperature (no product at all)."""
    if not 1 <= temperature_ppm <= FULL_TEMPERATURE_PPM:
        raise ValueError("temperature_ppm must be between 1 and 1,000,000")
    if temperature_ppm == FULL_TEMPERATURE_PPM:
        return None
    return 1_000_000 / temperature_ppm


def tempered_masked_softmax(
    logits: torch.Tensor, cand_mask: torch.Tensor, temperature_ppm: int = FULL_TEMPERATURE_PPM
) -> torch.Tensor:
    """Probabilities [.., N] over the real candidates; padded candidates get exactly 0."""
    factor = temperature_factor(temperature_ppm)
    scaled = logits if factor is None else logits * factor
    return torch.softmax(scaled.masked_fill(~cand_mask, float("-inf")), dim=-1)
