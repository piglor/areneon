"""The tempered masked softmax equals ``NetworkScorer.probabilities`` (ADR-032 §4)."""

from __future__ import annotations

import pytest
import torch
from areneon_ml.model.batch import collate
from areneon_ml.model.runtime import configure_cpu_inference
from areneon_ml.model.scorer import NetworkScorer
from areneon_ml.native_play.softmax import temperature_factor, tempered_masked_softmax
from areneon_ml.worker.view import encoder_input

from tests.ml.model.support import game

from .support import ROLES, networks, views


def test_the_factor_is_a_float64_and_absent_at_the_default() -> None:
    assert temperature_factor(1_000_000) is None
    assert temperature_factor(500_000) == 2.0
    assert temperature_factor(300_000) == 1_000_000 / 300_000
    for bad in (0, -5, 1_000_001):
        with pytest.raises(ValueError, match="between 1 and 1,000,000"):
            temperature_factor(bad)


@pytest.mark.parametrize("temperature_ppm", [1_000_000, 500_000, 123_456, 1_000])
def test_every_committed_query_gives_the_scorers_probabilities_exactly(
    temperature_ppm: int,
) -> None:
    configure_cpu_inference()
    scorer = NetworkScorer(game(), networks())
    encoders = {role: scorer._encoders[role] for role in ROLES}
    checked = 0
    for view in views():
        role = view["observation"]["kind"]
        expected = scorer.probabilities(encoder_input_of(view), temperature_ppm)
        batch = collate([encoders[role].encode(view)])
        with torch.inference_mode():
            logits = networks()[role](batch).logits
            got = tempered_masked_softmax(logits, batch.cand_mask, temperature_ppm)[0]
        assert got.tolist() == expected
        checked += 1
    assert checked >= 20


def encoder_input_of(view: dict) -> dict:  # type: ignore[type-arg]
    return view if "identity" not in view["observation"] else encoder_input(view)


def test_padded_candidates_get_exactly_zero_and_the_rest_sum_to_one() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0, 9.0], [0.5, 0.25, 7.0, 7.0]])
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    for temperature_ppm in (1_000_000, 200_000):
        probabilities = tempered_masked_softmax(logits, mask, temperature_ppm)
        assert probabilities[0, 3].item() == 0.0
        assert probabilities[1, 2:].tolist() == [0.0, 0.0]
        assert torch.allclose(probabilities.sum(dim=-1), torch.ones(2))


def test_a_cooler_temperature_sharpens_the_top_candidate() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    plain = tempered_masked_softmax(logits, mask, 1_000_000)
    cool = tempered_masked_softmax(logits, mask, 250_000)
    assert cool[0, 2] > plain[0, 2]
