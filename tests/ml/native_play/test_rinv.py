"""R-inv on the CPU twin: the check's logic, its negative controls and the report (ADR-032 §4)."""

from __future__ import annotations

import pytest
import torch
from areneon_ml.native_play import rinv
from areneon_ml.native_play.inference import BucketedInference

from .support import inference, pool


def test_the_cpu_twin_passes_over_the_committed_and_fresh_queries() -> None:
    # One row: the CPU's matmul kernels differ for the tail rows of a larger batch (R-inv itself
    # finds that on this machine for 2, 5, 8 and 16 rows), so the twin shows the check's logic,
    # not the GPU claim.
    inf = inference(rows=1)
    report = rinv.run_rinv(inf, pool(), checks=1500, seed=11)
    assert report.passed, report.mismatches
    assert report.queries >= 1500
    assert set(report.modes) == set(rinv.MODES)
    assert report.distinct > 40
    assert 0 < len(report.digests) <= report.distinct  # equal queries share a digest
    assert report.replays > 0


def test_the_report_is_a_function_of_the_seed() -> None:
    first = rinv.run_rinv(inference(rows=1), pool(), checks=300, seed=5)
    again = rinv.run_rinv(inference(rows=1), pool(), checks=300, seed=5)
    other = rinv.run_rinv(inference(rows=1), pool(), checks=300, seed=6)
    assert first.sha256() == again.sha256()
    assert first.sha256() != other.sha256()
    assert rinv.compare_reports(first.as_dict(), again.as_dict()) == []


def test_a_row_dependent_forward_is_caught() -> None:
    """Negative control: a forward whose result depends on the row fails R-inv."""
    inf = inference(rows=4)
    real = inf._forward

    def leaky(role: str, batch: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, probabilities = real(role, batch)  # type: ignore[arg-type]
        bias = torch.arange(logits.shape[0], dtype=logits.dtype).unsqueeze(-1) * 1e-4
        return logits + bias, value, probabilities

    inf._forward = leaky  # type: ignore[method-assign]
    report = rinv.run_rinv(inf, pool(), checks=200, seed=2)
    assert not report.passed
    assert report.mismatch_count > 0
    assert 0 < len(report.mismatches) <= rinv.MAX_MISMATCHES_KEPT


def test_a_neighbour_dependent_forward_is_caught() -> None:
    inf = inference(rows=4)
    real = inf._forward

    def leaky(role: str, batch: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, probabilities = real(role, batch)  # type: ignore[arg-type]
        return logits + logits.mean() * 1e-3, value, probabilities

    inf._forward = leaky  # type: ignore[method-assign]
    assert not rinv.run_rinv(inf, pool(), checks=200, seed=2).passed


def test_no_queries_is_refused() -> None:
    with pytest.raises(ValueError, match="needs queries"):
        rinv.run_rinv(inference(rows=2), [], checks=10, seed=1)


def test_two_runs_must_agree_per_query() -> None:
    a = rinv.run_rinv(inference(rows=1), pool(), checks=100, seed=1).as_dict()
    b = rinv.run_rinv(inference(rows=1), pool(), checks=100, seed=1).as_dict()
    assert rinv.compare_reports(a, b) == []
    key = next(iter(b["digests"]))
    b["digests"][key] = "0" * 64
    assert "differs across the two runs" in rinv.compare_reports(a, b)[0]
    assert rinv.compare_reports(a, {"passed": True, "digests": {}}) == [
        "the two runs share no query"
    ]
    assert "did not pass" in rinv.compare_reports({"passed": False, "digests": {}}, a)[0]


def test_the_query_key_is_a_content_hash() -> None:
    first, second = pool()[0], pool()[1]
    assert rinv.query_key(first) == rinv.query_key(first)
    assert rinv.query_key(first) != rinv.query_key(second)
    assert isinstance(inference(rows=2), BucketedInference)
