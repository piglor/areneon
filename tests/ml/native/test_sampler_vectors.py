"""The native loop's golden vectors (ADR-032 section 4, step L0): fresh, and the worker's."""

from __future__ import annotations

import json
from typing import Any

import pytest
from areneon_ml.loop.records import policy_id
from areneon_ml.worker import sampler

from tests.ml.native import make_sampler_vectors as vectors
from tests.ml.native.sampler_reference import draw_u, f32_from_bits

ADR_VECTOR = "policy:ad6d6706fe4b94540e8d5c24fb4b53b9e5ca5b97d71983e3b6f25bdae98a660f"
H = "a" * 64


def test_the_fixture_is_fresh() -> None:
    assert json.loads(vectors.OUT.read_text()) == json.loads(json.dumps(vectors.build()))


def test_the_adr_policy_id_vector() -> None:
    first = vectors.policy_id_cases()[0]
    assert first["id"] == ADR_VECTOR
    assert (
        policy_id(H, "b" * 64, "sample", features=vectors.FEATURES, inference=vectors.native_wave())
        == ADR_VECTOR
    )


def test_draws_equal_the_ts_stream_label_rule() -> None:
    # `sampleU`: the first 53 bits of SHA-256 over the compact sorted-key JSON of the label.
    for case in vectors.u_cases():
        label = (case["seed"], case["game"], case["player"], case["policy_id"], case["request_seq"])
        assert draw_u(*label) == case["u"]
        assert 0 <= case["u"] < 2**53


@pytest.mark.parametrize("case", vectors.select_cases())
def test_select_cases_equal_the_workers_sampler(case: dict[str, Any]) -> None:
    probabilities = [f32_from_bits(b) for b in case["probabilities_f32_bits"]]
    spec: dict[str, Any] = {"kind": "sample", "u": case["u"]}
    if case["min_ppm"] is not None:
        spec["truncation"] = {"kind": "threshold", "min_ppm": case["min_ppm"]}
    assert sampler.select(probabilities, spec) == case["chosen"]
    assert sampler.select(probabilities, {"kind": "argmax"}) == case["argmax"]


def test_existing_ids_do_not_change_and_native_wave_is_only_when_set() -> None:
    plain = policy_id(H, "b" * 64, "sample")
    assert plain != policy_id(H, "b" * 64, "sample", inference=vectors.native_wave())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda i: i.update(device="cpu"),
        lambda i: i.update(tf32=True),
        lambda i: i.update(precision="bf16"),
        lambda i: i.update(extra=1),
        lambda i: i.update(buckets=[]),
        lambda i: i.update(
            buckets=[{"max_candidates": 8, "rows": 1}, {"max_candidates": 8, "rows": 1}]
        ),
        lambda i: i.update(buckets=[{"max_candidates": 0, "rows": 1}]),
        lambda i: i.update(buckets=[{"max_candidates": 8}]),
        lambda i: i.update(buckets="x"),
        lambda i: i.update(native_observation={"commit": "d" * 39, "corpus_sha256": "e" * 64}),
        lambda i: i.update(native_observation={"commit": "d" * 40, "corpus_sha256": "E" * 64}),
        lambda i: i.update(native_observation="x"),
    ],
)
def test_native_wave_refusals(mutate: Any) -> None:
    inference = vectors.native_wave()
    mutate(inference)
    with pytest.raises(ValueError, match=r"inference|native"):
        policy_id(H, "b" * 64, "sample", inference=inference)
