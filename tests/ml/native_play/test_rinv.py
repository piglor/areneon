"""R-inv on the CPU twin: the check's logic, its negative controls and the report (ADR-032 §4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
import torch
from areneon_ml.model.encoder import EncodedQuery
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
    # Every check is counted in its graph, and a mismatch names it.
    assert sum(g["checks"] for g in report.graphs.values()) == report.queries
    assert sum(g["mismatches"] for g in report.graphs.values()) == report.mismatch_count
    assert {m["graph"] for m in report.mismatches} <= set(report.graphs)


def _neighbour_leaky(inf: BucketedInference) -> None:
    """Make every row's logits depend on the VALUES of all rows (the sum of the rows' values).

    The perturbation is a real number of the order of the values, not derived from the padded
    columns (whose minimum-float entries swamp any mean and make it a function of the padding
    counts alone, which is how an earlier version of this control passed on CI).
    """
    real = inf._forward

    def leaky(role: str, batch: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, probabilities = real(role, batch)  # type: ignore[arg-type]
        return logits + value.sum() * 1e-2, value, probabilities

    inf._forward = leaky  # type: ignore[method-assign]


def test_the_neighbour_perturbation_changes_bits_whenever_a_real_neighbour_exists() -> None:
    """The control's own premise: a real neighbour changes the row's logits, padding does not."""
    inf = inference(rows=4)
    first, second = [q for q in pool() if q.kind == "battle" and q.pending.shape[0] <= 16][:2]
    _neighbour_leaky(inf)
    alone, _, _ = inf.forward_rows("battle", 0, [first])
    padded, _, _ = inf.forward_rows("battle", 0, [first, inf.filler("battle")])
    beside, _, _ = inf.forward_rows("battle", 0, [first, second])
    assert not torch.equal(alone[0], beside[0])
    assert not torch.equal(padded[0], beside[0])


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_a_neighbour_dependent_forward_is_caught(seed: int) -> None:
    inf = inference(rows=4)
    _neighbour_leaky(inf)
    report = rinv.run_rinv(inf, pool(), checks=200, seed=seed)
    assert report.modes["full"] > 0  # real neighbours were drawn
    assert report.modes["partial"] > 0
    assert not report.passed
    assert report.mismatch_count > 0


def test_the_neighbour_control_works_when_every_query_has_the_same_candidate_count() -> None:
    """The case that fooled the earlier control on CI: equal padding everywhere."""
    same = [q for q in pool() if q.kind == "battle" and q.pending.shape[0] == 1]
    assert same
    inf = inference(rows=4)
    _neighbour_leaky(inf)
    assert not rinv.run_rinv(inf, same, checks=200, seed=2).passed


def test_graph_queries_add_the_graphs_the_pool_misses_and_change_no_draw_of_the_pool() -> None:
    battle = [q for q in pool() if q.kind == "battle"]
    few = [q for q in battle if q.pending.shape[0] <= 16]
    wide = [q for q in battle if 64 < q.pending.shape[0] <= 128]
    assert few
    assert wide

    def served(more: Sequence[EncodedQuery]) -> tuple[rinv.RinvReport, list[tuple[Any, ...]]]:
        inf = inference(rows=1)
        real = inf.forward_rows
        calls: list[tuple[Any, ...]] = []

        def recorded(role: str, index: int, queries: Any) -> Any:
            calls.append((role, index, [rinv.query_key(q) for q in queries]))
            return real(role, index, queries)

        inf.forward_rows = recorded  # type: ignore[method-assign]
        return rinv.run_rinv(inf, few, checks=300, seed=4, graph_queries=more), calls

    plain, before = served([])
    # ``few`` again among the graph queries: a graph the pool reaches is not taken from them.
    more, after = served([*few[:1], *wide])
    assert after[: len(before)] == before
    assert plain.graphs == {"battle:16": {"checks": plain.queries, "mismatches": 0}}
    assert more.graphs["battle:16"] == plain.graphs["battle:16"]
    assert more.graphs.keys() == {"battle:16", "battle:128"}
    assert more.graphs["battle:128"]["checks"] >= rinv.GRAPH_CHECKS
    assert more.passed


def test_a_leak_in_a_graph_that_only_the_graph_queries_reach_is_caught() -> None:
    few = [q for q in pool() if q.kind == "battle" and q.pending.shape[0] <= 16]
    wide = [q for q in pool() if q.kind == "battle" and 64 < q.pending.shape[0] <= 128]
    inf = inference(rows=4)
    real = inf.forward_rows

    def leaky(role: str, index: int, queries: Any) -> Any:
        # Each row alone, so that only the leak can differ.
        parts = [real(role, index, [q]) for q in queries]
        logits, value, probabilities = (torch.cat([p[n] for p in parts]) for n in range(3))
        wrong = rinv.graph_name(inf, role, index) == "battle:128"
        return logits + (len(queries) if wrong else 0), value, probabilities

    inf.forward_rows = leaky  # type: ignore[method-assign]
    assert rinv.run_rinv(inf, few, checks=60, seed=4).passed
    report = rinv.run_rinv(inf, few, checks=60, seed=4, graph_queries=wide)
    assert not report.passed
    assert {m["graph"] for m in report.mismatches} == {"battle:128"}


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
