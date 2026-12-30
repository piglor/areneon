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
from areneon_ml.checkpoint.files import checkpoint_bytes, checkpoint_id
from areneon_ml.learner.config import RunConfig
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES, PolicyNetwork, init_network
from areneon_ml.native_play import setup
from areneon_ml.native_play.inference import BucketedInference, InferenceError, token_rows_of

from scripts import inference_benchmark as ib
from scripts import learner_benchmark as lb
from tests.ml.loop.support import make_loop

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


def test_a_decision_with_more_pokemon_rows_than_the_fixed_shape_is_left_out_and_counted() -> None:
    _, _, pool, networks, fillers = tiny()
    token_rows = token_rows_of(networks)
    long = [q for q in pool["battle"] if q.mon_cat.shape[0] > token_rows]
    assert long, "the corpus holds decisions that the service refuses"
    kept, left_out = ib.servable(pool, token_rows)
    assert left_out == {"battle": len(long), "preview": 0}
    assert len(kept["battle"]) == len(pool["battle"]) - len(long)
    inference = BucketedInference(
        networks, fillers, torch.device("cpu"), candidate_widths=(1024,), rows=1
    )
    with pytest.raises(InferenceError, match="more Pok"):
        inference.prepare("battle", 0, long[:1])
    assert all(q.mon_cat.shape[0] <= token_rows for q in kept["battle"])


def shapes(rows: tuple[int, ...], none_of: str = "", **more: Any) -> list[dict[str, Any]]:
    _, _, pool, networks, fillers = tiny()
    kept, _ = ib.servable({**pool, none_of: []} if none_of else pool, token_rows_of(networks))
    return ib.compare_rows(
        rows=rows, networks=networks, fillers=fillers, device=torch.device("cpu"), pool=kept,
        widths=(16, 1024), most=5, served=2, repeats=1, warmup=0, **more,
    )  # fmt: skip


def test_each_row_count_is_compared_with_the_first_on_the_same_decisions() -> None:
    seen: list[dict[str, Any]] = []
    entries = shapes((4, 2), progress=seen.append)
    assert seen == entries
    battle = [e for e in entries if e["role"] == "battle" and e["candidate_width"] == 16]
    assert [(e["rows"], e["against_rows"]) for e in battle] == [(4, None), (4, 4), (2, 4)]
    assert all(e["served_ms"] > 0 and e["graph_ms"] is None for e in battle)
    # The first row count again, in a new set-up: what the machine does without any change.
    assert battle[1]["bit_equal"] is True
    assert battle[1]["max_action_change"] == 0
    assert all(1 <= e["compared"] <= 5 for e in battle[1:])


def test_a_width_no_decision_uses_is_timed_and_says_that_nothing_was_compared() -> None:
    found = shapes((2, 1), none_of="preview")
    entries = [e for e in found if e["role"] == "preview" and e["candidate_width"] == 16]
    assert [e["compared"] for e in entries] == [0, 0, 0]
    assert all("bit_equal" not in e and e["served_ms"] > 0 for e in entries)


def test_the_widest_bucket_never_gets_more_rows_than_the_service_gives_it() -> None:
    assert ib.shape_rows((512, 256, 128, 64), 384) == (512, 256, 128, 64)
    assert ib.shape_rows((512, 256, 128, 64), 1024) == (128, 64)


def test_a_difference_is_found_and_measured() -> None:
    _, _, pool, _, _ = tiny()
    queries = ib.fit_rows(pool["battle"], 16, 2)
    probs = torch.zeros(2, 16)
    probs[:, 0] = 1.0
    same = (torch.zeros(2, 16), torch.zeros(2), probs)
    moved = probs.clone()
    moved[0, 0], moved[0, 1] = 0.75, 0.25
    found = ib.difference(same, (same[0], same[1], moved), queries)
    assert found["bit_equal"] is False
    assert found["max_action_change"] == 0.25
    assert found["mean_action_change"] == 0.125
    assert ib.difference(same, same, queries)["bit_equal"] is True


def test_a_larger_row_count_is_never_answered_with_the_repeat_of_a_smaller_one(
    tmp_path: Path,
) -> None:
    with pytest.raises(ib.BenchmarkError, match="largest row count comes first"):
        shapes((2, 4))
    out = tmp_path / "r.json"
    ib.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--rows", "1", "2",
         "--decisions", "1", "--repeats", "1", "--warmup", "0", "--compare-rows",
         "--widths", "16"]
    )  # fmt: skip
    record = json.loads(out.read_text())
    assert [entry["rows"] for entry in record["whole"]] == [2, 1]
    assert {e["against_rows"] for e in record["results"]} == {None, 2}


def test_a_number_that_is_none_is_the_worst() -> None:
    assert ib.worst([0.0, 2.0]) == 2.0
    assert ib.worst([0.0, float("nan"), 2.0]) != ib.worst([0.0, float("nan"), 2.0])


def test_the_cli_compares_row_counts(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    code = ib.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--rows", "2", "1",
         "--decisions", "1", "--repeats", "1", "--warmup", "0", "--compare-rows",
         "--widths", "16"]
    )  # fmt: skip
    assert code == 0
    record = json.loads(out.read_text())
    assert {e["candidate_width"] for e in record["results"]} == {16}
    assert record["queries_left_out_per_role"]["battle"] > 0


def test_a_changed_best_candidate_counts_apart_when_the_two_were_almost_equal() -> None:
    _, _, pool, _, _ = tiny()
    queries = ib.fit_rows(pool["battle"], 16, 2)
    probs = torch.zeros(2, 16)
    probs[0, :2] = torch.tensor([0.6, 0.4])
    probs[1, :2] = torch.tensor([0.500001, 0.499999])
    found = ib.difference(
        (torch.zeros(2, 16), torch.zeros(2), probs),
        (torch.zeros(2, 16), torch.zeros(2), probs[:, [1, 0, *range(2, 16)]]),
        queries,
    )
    assert (found["best_changed"], found["best_changed_close"]) == (1, 1)


def test_the_cpu_comparison_finds_a_moved_probability_and_another_draw() -> None:
    alone = [torch.tensor([0.5, 0.5]), torch.tensor([1.0, 0.0])]
    probs = torch.zeros(ib.RESCORED_EVERY + 1, 4)
    probs[0, :2] = torch.tensor([0.5, 0.5])
    probs[ib.RESCORED_EVERY, :2] = torch.tensor([1.0, 0.0])
    same = (probs, torch.zeros(len(probs)), probs)
    assert ib.against_the_cpu(alone, same) == {
        "cpu_compared": 2, "cpu_max_ppm": 0, "cpu_differing": 0,
    }  # fmt: skip
    moved = probs.clone()
    moved[ib.RESCORED_EVERY, :2] = torch.tensor([0.0, 1.0])
    found = ib.against_the_cpu(alone, (moved, same[1], moved))
    assert (found["cpu_max_ppm"], found["cpu_differing"]) == (1_000_000, 1)


def test_the_whole_adds_the_widths_up_and_keeps_the_worst() -> None:
    def entry(rows: int, against: int | None, compared: int, change: float) -> dict[str, Any]:
        measured = {
            "bit_equal": change == 0, "mean_action_change": change, "best_changed": 1,
            "best_changed_close": 0, "max_abs_probability_difference": change,
            "max_abs_value_difference": change,
        }  # fmt: skip
        facts = {"rows": rows, "against_rows": against, "compared": compared}
        return facts | (measured if against and compared else {})

    entries = [
        entry(512, None, 30, 0), entry(512, 512, 30, 0), entry(64, 512, 30, 0.1),
        entry(128, None, 10, 0), entry(128, 128, 10, 0), entry(64, 128, 10, 0.5),
        entry(64, 512, 0, 0),
    ]  # fmt: skip
    first, small, unseen = ib.whole(entries, (512, 64, 32))
    assert (first["compared"], first["bit_equal"]) == (40, True)
    assert (small["compared"], small["bit_equal"], small["best_changed"]) == (40, False, 2)
    assert small["expected_changed_actions"] == pytest.approx(8.0)
    assert small["mean_action_change"] == pytest.approx(0.2)
    assert small["max_abs_value_difference"] == 0.5
    assert unseen == {"rows": 32, "compared": 0}


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Path:
    found = tmp_path_factory.mktemp("run")
    make_loop(found).run(1)
    return found


def compare_the_round(played: Path, out: Path, *widths: str) -> dict[str, Any]:
    ib.main(
        ["--out", str(out), "--device", "cpu", "--rows", "4", "2", "--repeats", "1",
         "--warmup", "0", "--compare-rows", "--run-dir", str(played), "--widths", *widths]
    )  # fmt: skip
    found: dict[str, Any] = json.loads(out.read_text())
    return found


def test_every_decision_of_a_played_generation_is_compared_with_the_networks_that_played_it(
    played: Path, tmp_path: Path
) -> None:
    record = compare_the_round(played, tmp_path / "r.json", "16", "1024")
    _, _, pool, networks = ib.round_queries(played, 1, "cpu")
    left_out = sum(record["queries_left_out_per_role"].values())
    decisions = sum(record["synthetic_queries_per_role"].values())
    assert decisions + left_out == sum(map(len, pool.values()))
    first = json.loads((played / "generations/g000000/manifest.json").read_text())["checkpoints"]
    game = setup.load_game()
    assert {r: checkpoint_id(checkpoint_bytes(networks[r], game)) for r in ROLES} == first
    same, fewer = record["whole"]
    assert same["compared"] == fewer["compared"] == decisions > 0
    assert same["bit_equal"] is True
    assert same["expected_changed_actions"] == 0
    assert same["cpu_compared"] > 0
    assert same["cpu_max_ppm"] <= 5


def test_a_decision_that_no_width_holds_is_an_error(played: Path, tmp_path: Path) -> None:
    with pytest.raises(ib.BenchmarkError, match="every decision"):
        compare_the_round(played, tmp_path / "r.json", "1")
    with pytest.raises(SystemExit):
        ib.main(["--run-dir", str(played)])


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
