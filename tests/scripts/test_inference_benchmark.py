"""The Colab inference benchmark: tiny sizes on CPU, the real BucketedInference, synthetic data."""

from __future__ import annotations

import ast
import gc
import json
import re
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.config import RunConfig
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, PolicyNetwork, init_network
from areneon_ml.native_play import setup
from areneon_ml.native_play.inference import BucketedInference

from scripts import inference_benchmark as ib
from scripts import learner_benchmark as lb

NOTEBOOK = lb.ROOT / "notebooks" / "inference-benchmark.ipynb"


def tiny() -> tuple[
    RunConfig,
    GameData,
    dict[str, list[EncodedQuery]],
    dict[str, PolicyNetwork],
    dict[str, EncodedQuery],
]:
    config, game, pool = ib.role_queries(1, "tiny", "cpu")
    networks = {
        r: init_network(r, game, config.model, s)
        for r, s in (("preview", config.init_preview), ("battle", config.init_battle))
    }
    return config, game, pool, networks, setup.fillers(networks, game)


def test_the_queries_come_from_the_corpus_for_both_roles() -> None:
    _, _, pool, _, _ = tiny()
    assert all(pool[role] for role in ROLES)
    width = ib.role_width(pool["battle"], (16, 32, 64, 128, 384))
    rows = ib.fit_rows(pool["battle"], width, 7)
    assert len(rows) == 7
    assert all(q.pending.shape[0] <= width for q in rows)
    with pytest.raises(ib.BenchmarkError, match="no query"):
        ib.fit_rows(pool["battle"], 0, 1)


def test_the_width_is_the_one_most_queries_use() -> None:
    _, _, pool, _, _ = tiny()
    counts = [q.pending.shape[0] for q in pool["battle"]]
    width = ib.role_width(pool["battle"], (1, 2, 4, 8, 16, 32, 64, 128, 384))
    assert width >= min(counts)


def test_fp32_forward_is_the_services_forward() -> None:
    _, _, pool, networks, fillers = tiny()
    inference = BucketedInference(
        networks, fillers, torch.device("cpu"), candidate_widths=(384,), rows=3
    )
    queries = ib.fit_rows(pool["battle"], 384, 3)
    host = inference.prepare("battle", 0, queries)
    logits, value, probabilities = ib.scored_forward(networks["battle"], host, "fp32")
    got = inference.forward_rows("battle", 0, queries)
    assert torch.equal(logits, got[0])
    assert torch.equal(value, got[1])
    assert torch.equal(probabilities, got[2])
    with pytest.raises(ib.BenchmarkError, match="precision"):
        ib.scored_forward(networks["battle"], host, "fp8")


def test_the_bf16_inference_differs_a_little_from_fp32() -> None:
    _, _, pool, networks, fillers = tiny()
    cpu = torch.device("cpu")
    reference = BucketedInference(networks, fillers, cpu, candidate_widths=(384,), rows=4)
    other = ib.AutocastInference(networks, fillers, cpu, candidate_widths=(384,), rows=4)
    queries = ib.fit_rows(pool["battle"], 384, 4)
    ref = reference.forward_rows("battle", 0, queries)
    found = ib.accuracy(ref, other.forward_rows("battle", 0, queries), queries)
    assert 0 < found["max_abs_logit_difference"] < 1
    assert found["max_abs_probability_difference"] <= 1
    assert 0 <= found["best_candidate_agreement"] <= 1
    same = ib.accuracy(ref, ref, queries)
    assert same["max_abs_logit_difference"] == 0
    assert same["best_candidate_agreement"] == 1


def test_only_one_inference_is_alive_while_a_precision_is_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[weakref.ref[BucketedInference]] = []
    original = BucketedInference.__init__

    def register(self: BucketedInference, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        created.append(weakref.ref(self))

    monkeypatch.setattr(BucketedInference, "__init__", register)
    measure = ib.measure_role
    alive: list[int] = []

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        gc.collect()
        alive.append(sum(ref() is not None for ref in created))
        return measure(*args, **kwargs)

    monkeypatch.setattr(ib, "measure_role", spy)
    _, _, pool, networks, fillers = tiny()
    entries = ib.run_rows(
        rows=2, networks=networks, fillers=fillers, device=torch.device("cpu"), pool=pool,
        widths={role: 384 for role in ROLES}, repeats=1, warmup=0,
    )  # fmt: skip
    assert len(created) == 2
    assert alive == [1, 1, 1, 1]
    assert all(e["status"] == "ok" for e in entries)


def test_bf16_is_unsupported_where_the_device_has_no_native_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lb, "precision_supported", lambda p, _d: p != "bf16")
    _, _, pool, networks, fillers = tiny()
    entries = ib.run_rows(
        rows=2, networks=networks, fillers=fillers, device=torch.device("cpu"), pool=pool,
        widths={role: 384 for role in ROLES}, repeats=1, warmup=0,
    )  # fmt: skip
    bf16 = [e for e in entries if e["precision"] == "bf16"]
    assert [(e["role"], e["status"]) for e in bf16] == [(r, "unsupported") for r in ROLES]
    assert all(e["status"] == "ok" for e in entries if e["precision"] == "fp32")


def test_the_median_is_of_synchronised_timed_runs() -> None:
    ticks = iter([0.0, 1.0, 1.0, 4.0, 4.0, 6.0])
    calls: list[int] = []
    got = ib.median_seconds(
        lambda: calls.append(1), torch.device("cpu"), 3, 2, clock=lambda: next(ticks)
    )
    assert got == 2.0
    assert len(calls) == 5
    with pytest.raises(ib.BenchmarkError, match="repeats"):
        ib.median_seconds(lambda: None, torch.device("cpu"), 0, 0)


def test_the_helpers_report_nothing_without_a_device_or_a_time() -> None:
    cpu = torch.device("cpu")
    assert ib.rate(8, 0.5) == 16
    assert ib.rate(8, None) is None
    assert ib.peak_memory(cpu) is None
    ib.reset_peak(cpu)
    _, _, _, networks, fillers = tiny()
    inference = BucketedInference(networks, fillers, cpu, candidate_widths=(16,), rows=2)
    assert ib.graph_milliseconds(inference, "battle", 0, 1) is None


def test_the_sweep_runs_the_real_inference_on_cpu_and_the_budget_skips() -> None:
    seen: list[dict[str, object]] = []
    clock_values = iter(range(0, 10_000, 100))
    record = ib.run_sweep(
        commit="c" * 40, device_name="cpu", model="tiny", rows=(2, 4), decisions=1,
        repeats=2, warmup=1, budget_seconds=150.0,
        clock=lambda: float(next(clock_values)), progress=seen.append,
    )  # fmt: skip
    results = record["results"]
    ok = [r for r in results if r["status"] == "ok"]
    assert {(r["role"], r["precision"]) for r in ok} == {
        (role, p) for role in ROLES for p in ib.PRECISIONS
    }
    assert results[-1] == {"rows": 4, "status": "skipped_time_budget"}
    assert len(seen) == len(results)
    first = ok[0]
    assert first["rows"] == 2
    assert first["graph_ms"] is None
    assert first["pipeline_decisions_per_second"] > 0
    assert first["host_to_device_ms"] >= 0
    assert first["batch_bytes"] > 0
    assert first["peak_memory_bytes"] is None
    assert all("accuracy_vs_fp32" in r for r in ok if r["precision"] == "bf16")
    assert all("accuracy_vs_fp32" not in r for r in ok if r["precision"] == "fp32")
    assert record["environment"]["commit"] == "c" * 40
    assert "what-if" in record["precision_note"]
    json.dumps(record)


def test_the_cli_writes_one_json_file(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    code = ib.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--rows", "2",
         "--decisions", "1", "--repeats", "1", "--warmup", "0"]
    )  # fmt: skip
    assert code == 0
    assert json.loads(out.read_text())["results"][0]["status"] == "ok"


def test_the_notebook_is_clean_json_that_pins_a_commit_and_installs_before_importing() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    cells = notebook["cells"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in cells if "outputs" in c)
    assert re.search(r'COMMIT = "[0-9a-f]{40}"', "".join(cells[0]["source"]))
    install = next(i for i, c in enumerate(cells) if '"pip", "install"' in "".join(c["source"]))
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.ImportFrom) and node.module == "scripts":
                names = {a.name for a in node.names}
                if names & {"inference_benchmark", "learner_benchmark"}:
                    assert index >= install
