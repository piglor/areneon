"""The production-step learner benchmark: tiny sizes on CPU, the real learner, synthetic data."""

from __future__ import annotations

import dataclasses
import functools
import gc
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner import graphs
from areneon_ml.learner.trainer import Learner, TrainReport, configure_learner
from areneon_ml.model.batch import collate
from areneon_ml.model.network import ROLES, PolicyNetwork

from scripts import learner_benchmark as base
from scripts import learner_benchmark as lb
from scripts import learner_benchmark_matrix as matrix
from scripts import learner_production_benchmark as lp
from tests.ml.learner.support import networks as support_networks
from tests.ml.learner.test_cuda_graphs import EagerBackend
from tests.ml.model.support import RANDOM

CPU = torch.device("cpu")


#: Encoding the committed corpus takes most of a minute on a CI runner, so the module does it once
#: per network and recipe. The first of each is the real builder's work.
TEACHER_EXAMPLES = 400
EXAMPLES = ("--teacher-examples", str(TEACHER_EXAMPLES))
BUILD = lp.build_inputs


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Callable[..., lp.Inputs]:
    @functools.cache
    def build(*arguments: Any) -> lp.Inputs:
        model, decisions, *rest = arguments
        return BUILD(model, decisions, tmp_path_factory.mktemp("teacher"), *rest)

    return build


@pytest.fixture(scope="module")
def inputs(built: Callable[..., lp.Inputs]) -> lp.Inputs:
    return built("tiny", 1, TEACHER_EXAMPLES, "lineage")


@pytest.fixture
def shared_inputs(monkeypatch: pytest.MonkeyPatch, built: Callable[..., lp.Inputs]) -> None:
    """The commands get the module's inputs for what they ask, not a build of their own. The
    stream file still appears in the directory they name, so that they must clear it away."""

    def build_inputs(
        model: str, decisions: int, directory: Path, examples: int, recipe: str = "lineage"
    ) -> lp.Inputs:
        (directory / "teacher.jsonl").write_text("")
        return built(model, decisions, examples, recipe)

    monkeypatch.setattr(lp, "build_inputs", build_inputs)


def config(found: lp.Inputs) -> Any:
    """The tiny production config, after the learner's own thread and determinism settings."""
    cfg = lp.production_config("tiny", 256, 2, "cpu", found.teacher_hash)
    configure_learner(cfg)
    return cfg


def weights(learner: Learner) -> dict[str, torch.Tensor]:
    return {
        f"{role}.{name}": tensor.clone()
        for role in ROLES
        for name, tensor in learner.networks[role].state_dict().items()
    }


def assert_same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


# -- the synthetic-only guard -------------------------------------------------------------------


def test_private_paths_are_refused_with_a_rule_not_a_value(tmp_path: Path) -> None:
    lp.refuse_private_path(tmp_path)
    for path in (lp.ROOT / "private-data" / "x", tmp_path / "private-data" / "secret-name"):
        with pytest.raises(
            lp.BenchmarkError, match="never reads or writes under private-data"
        ) as e:
            lp.refuse_private_path(path)
        assert "secret-name" not in str(e.value)


def test_only_a_synthetic_teacher_manifest_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "RANDOM", RANDOM[:1])  # the manifest says the same of one battle
    _, manifest, files = lp.teacher_stream(1)
    lp.refuse_unless_synthetic(manifest)
    assert manifest["data_class"] == "synthetic"
    assert files
    for edit in ({"data_class": "private"}, {"learner_ready": False}):
        with pytest.raises(lp.BenchmarkError, match="must be synthetic"):
            lp.refuse_unless_synthetic({**manifest, **edit})


def test_the_corpus_is_the_committed_fixtures_only(tmp_path: Path) -> None:
    lp.refuse_unless_corpus(RANDOM)
    stranger = tmp_path / "b0.json"
    stranger.write_text("{}")
    for paths in ([stranger], []):
        with pytest.raises(lp.BenchmarkError, match="committed fixtures only"):
            lp.refuse_unless_corpus(paths)


def test_the_inputs_and_the_sweep_refuse_a_private_directory(tmp_path: Path) -> None:
    private = tmp_path / "private-data"
    private.mkdir()
    with pytest.raises(lp.BenchmarkError, match="private-data"):
        lp.build_inputs("tiny", 1, private)
    with pytest.raises(lp.BenchmarkError, match="private-data"):
        lp.run_sweep(commit="a" * 40, device_name="cpu", model="tiny", work_dir=private)


# -- the inputs ---------------------------------------------------------------------------------


def test_the_teacher_is_a_synthetic_stream_of_the_asked_size(inputs: lp.Inputs) -> None:
    assert inputs.teacher_examples >= 400
    assert len(inputs.teacher) == inputs.teacher_examples
    assert set(inputs.per_role) == {"preview", "battle"}
    battle = inputs.per_role["battle"]
    # twice what one update draws, by default
    assert lp.teacher_examples_for(inputs.steps, 250_000) == 2 * (battle // 4)
    assert lp.teacher_examples_for(inputs.steps, 250_000, 7) == 7
    assert lp.teacher_examples_for([], 250_000) == 1


def test_an_empty_corpus_gives_no_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "episode_lines", lambda *_a: [])
    with pytest.raises(lp.BenchmarkError, match="no Battle decisions"):
        lp.teacher_stream(1)


def test_the_production_config_is_the_lineage_settings(inputs: lp.Inputs) -> None:
    found = lp.production_config("public", 256, 2, "cuda", inputs.teacher_hash)
    assert (found.model.d_model, found.model.n_layers) == (256, 6)
    ppo = found.ppo
    assert (ppo.epochs, ppo.minibatch_size, ppo.value_warmup) == (2, 256, 2)
    assert ppo.anchor is not None
    assert ppo.target_kl is not None
    assert ppo.imitation is not None
    assert ppo.imitation.training_set_hash == inputs.teacher_hash
    assert found.raw["warm_start"] == lp.WARM_START
    assert found.raw["learner"]["device"] == "cuda"
    assert lp.production_config("public", 1024, 1, "cuda", "0" * 64).ppo.minibatch_size == 1024
    with pytest.raises(lp.BenchmarkError, match="the model is one of"):
        lp.production_config("huge", 256, 2, "cpu", "0" * 64)
    sheet = lp.production_config("production-md", 256, 2, "cuda", inputs.teacher_hash)
    assert sheet.raw["model"]["encoder"]["options"]["opponent_sheet"]
    assert sheet.raw["model"]["options"] == {"shared_trunk": True}
    assert sheet.ppo == found.ppo


def test_the_learner_is_built_as_the_loop_builds_it(inputs: lp.Inputs) -> None:
    learner = lp.build_learner(config(inputs), inputs.game, CPU, 64, 1 << 20)
    assert set(learner.anchors) == {"battle"}
    assert learner.shared_trunk
    assert (learner.micro_batch, learner.resident_bytes) == (64, 1 << 20)
    assert learner.generation == lp.PRODUCTION_GENERATION


# -- the phase split ----------------------------------------------------------------------------


def test_phases_nest_exclusively_and_sum_to_the_time_inside() -> None:
    ticks = iter([0.0, 1.0, 4.0, 6.0, 7.0, 10.0])
    timer = lp.PhaseTimer(CPU, lambda: next(ticks))
    timer.enter("outer")  # 0
    timer.enter("inner")  # 1: outer ran 1 s
    timer.leave()  # 4: inner 3 s
    timer.leave()  # 6: outer 2 s more
    timer.enter("outer")  # 7
    timer.leave()  # 10
    assert dict(timer.totals) == {"outer": 6.0, "inner": 3.0}


def test_the_timer_waits_for_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d: calls.append("sync"))
    timer = lp.PhaseTimer(torch.device("cuda"), lambda: 0.0)
    timer.enter("a")
    timer.leave()
    assert calls == ["sync", "sync"]


def test_a_wrapped_call_is_timed_even_when_it_raises() -> None:
    ticks = iter([0.0, 2.0])
    timer = lp.PhaseTimer(CPU, lambda: next(ticks))

    def boom() -> None:
        raise ValueError("x")

    with pytest.raises(ValueError, match="x"):
        timer.wrap("p", boom)()
    assert timer.totals["p"] == 2.0


def test_the_phase_wrappers_are_removed_after_the_block_and_after_an_error() -> None:
    before = {(o, a): getattr(o, a) for o, a, _ in lp._targets()}
    timer = lp.PhaseTimer(CPU)
    with lp.timed_phases(timer):
        assert all(getattr(o, a) is not before[(o, a)] for o, a, _ in lp._targets())
    assert all(getattr(o, a) is before[(o, a)] for o, a, _ in lp._targets())
    with pytest.raises(RuntimeError, match="stop"), lp.timed_phases(timer):
        raise RuntimeError("stop")
    assert all(getattr(o, a) is before[(o, a)] for o, a, _ in lp._targets())


def test_the_split_covers_the_step_and_sums_to_its_total(inputs: lp.Inputs) -> None:
    learner = lp.build_learner(config(inputs), inputs.game, CPU, 64, 1 << 30)
    learner.train(inputs.steps, None, inputs.teacher)  # warm
    found = lp.profile_step(
        lambda teacher: learner.train(inputs.steps, None, teacher), inputs.teacher, CPU
    )
    seconds = found["phase_seconds"]
    assert list(seconds) == [*lp.PHASES, "other"]
    assert all(v >= 0 for v in seconds.values())
    assert sum(seconds.values()) == pytest.approx(found["total_seconds"])
    assert sum(found["phase_share"].values()) == pytest.approx(1.0)
    # every phase of the production step ran, and the named phases are nearly all of it
    assert all(seconds[name] > 0 for name in lp.PHASES)
    assert seconds["other"] < 0.25 * found["total_seconds"]


def test_a_zero_length_profile_has_zero_shares() -> None:
    clock = iter([0.0, 0.0])
    found = lp.profile_step(lambda _t: TrainReport({}), None, CPU, lambda: next(clock))  # type: ignore[arg-type]
    assert set(found["phase_share"].values()) == {0.0}


def test_the_timed_teacher_says_what_its_fetch_time_went_to() -> None:
    class Source:
        def __len__(self) -> int:
            return 3

        def fetch(self, indices: Any) -> tuple[Any, ...]:
            gc.collect()  # one full collection, inside the fetch
            return tuple(indices)

    timer = lp.PhaseTimer(CPU)
    timed = lp.TimedTeacher(Source(), timer)  # type: ignore[arg-type]
    gc.collect()  # outside the fetch: not counted
    assert len(timed) == 3
    assert len(timed.fetch([1, 2])) == 2
    assert timed.detail["gc_collections"][2] == 1
    assert timed.detail["gc_seconds"] > 0.0
    assert timed.detail["cpu_seconds"] > 0.0
    assert timed.detail["tracked_objects"] > 0
    assert timer.totals["teacher_fetch"] > 0.0
    seconds = {name: 1.0 for name in lp.PHASES} | {"other": 0.0}
    profiled = {"total_seconds": 9.0, "phase_seconds": seconds}
    profiled["teacher_fetch_detail"] = timed.detail
    assert lp.median_split([profiled])["teacher_fetch_detail"] == timed.detail


def test_the_median_split_takes_each_phase_median() -> None:
    def profile(total: float, other: float) -> dict[str, Any]:
        seconds = {name: 1.0 for name in lp.PHASES} | {"other": other}
        return {"total_seconds": total, "phase_seconds": seconds}

    found = lp.median_split([profile(10.0, 3.0), profile(20.0, 1.0), profile(30.0, 2.0)])
    assert found["profile_runs"] == 3
    assert found["profile_total_seconds"] == 20.0
    assert found["phase_seconds"]["other"] == 2.0
    assert found["phase_share"]["backward"] == pytest.approx(0.05)
    assert lp.median_split([profile(0.0, 0.0)])["phase_share"]["other"] == 0.0


# -- the same step as the normal learner path ---------------------------------------------------


def test_the_benchmark_learner_trains_bit_identically_to_a_hand_built_one(
    inputs: lp.Inputs,
) -> None:
    cfg = config(inputs)
    mine = lp.build_learner(cfg, inputs.game, CPU, 64, None)
    plain = Learner(
        cfg,
        support_networks(cfg),
        CPU,
        {"battle": support_networks(cfg)["battle"]},
        64,
    )
    plain.generation = lp.PRODUCTION_GENERATION
    assert mine.train(inputs.steps, None, inputs.teacher) == plain.train(
        inputs.steps, None, inputs.teacher
    )
    assert_same_weights(weights(mine), weights(plain))


def test_the_phase_timers_and_the_resident_store_change_no_bit(inputs: lp.Inputs) -> None:
    cfg = config(inputs)
    plain = lp.build_learner(cfg, inputs.game, CPU, 64, None)
    reference = plain.train(inputs.steps, None, inputs.teacher)
    resident = lp.build_learner(cfg, inputs.game, CPU, 64, 1 << 30)
    assert resident.train(inputs.steps, None, inputs.teacher) == reference
    assert resident._resident_used > 0
    timed = lp.build_learner(cfg, inputs.game, CPU, 64, None)
    seen: list[TrainReport] = []

    def train(teacher: Any) -> TrainReport:
        seen.append(timed.train(inputs.steps, None, teacher))
        return seen[-1]

    lp.profile_step(train, inputs.teacher, CPU)
    assert seen[0] == reference
    assert_same_weights(weights(timed), weights(plain))
    assert_same_weights(weights(resident), weights(plain))


def test_the_teacher_draw_is_in_the_step(inputs: lp.Inputs) -> None:
    report = lp.build_learner(config(inputs), inputs.game, CPU, 64, None).train(
        inputs.steps, None, inputs.teacher
    )
    battle = report.roles["battle"]
    assert battle.imitation_steps == inputs.per_role["battle"] // 4
    assert battle.anchor_kl is not None


# -- measuring ----------------------------------------------------------------------------------


def run(inputs: lp.Inputs, **overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "inputs": inputs, "model": "tiny", "minibatch": 256, "epochs": 1,
        "placement_name": "host", "load_processes": 1, "micro_batch": 64, "resident_mb": 64,
        "device_name": "cpu", "iterations": 1, "warmup": 0, "profile_runs": 1,
    }  # fmt: skip
    return lp.measure(**{**arguments, **overrides})


def test_a_host_configuration_is_timed_and_split(inputs: lp.Inputs) -> None:
    entry = run(inputs)
    assert entry["status"] == "ok"
    assert entry["precision"] == "fp32"
    assert entry["resident_budget_bytes"] is None
    assert entry["resident_bytes_used"] is None
    assert entry["optimiser_steps_per_iteration"] > 0
    assert entry["samples_per_second"] > 0
    assert set(entry["phase_seconds"]) == {*lp.PHASES, "other"}
    json.dumps(entry)


def test_a_resident_configuration_uses_the_store_or_says_it_did_not(
    inputs: lp.Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = run(inputs, placement_name="resident")
    assert fits["status"] == "ok"
    assert fits["resident_bytes_used"] > 0
    assert fits["resident_budget_bytes"] == 64 << 20
    monkeypatch.setattr(Learner, "_resident", lambda *_a: None)  # nothing fits the budget
    over = run(inputs, placement_name="resident", resident_mb=1)
    assert over["status"] == "resident_over_budget"
    assert over["resident_bytes_used"] == 0


def test_the_fetch_workers_are_set_and_change_no_result(inputs: lp.Inputs) -> None:
    one = run(inputs)
    assert inputs.teacher.processes == 1
    four = run(inputs, load_processes=4)
    assert inputs.teacher.processes == 4
    assert four["first_iteration_losses"] == one["first_iteration_losses"]


def test_a_configuration_without_profile_runs_has_no_split(inputs: lp.Inputs) -> None:
    assert "phase_seconds" not in run(inputs, profile_runs=0)


def test_a_bad_configuration_is_refused(inputs: lp.Inputs) -> None:
    with pytest.raises(lp.BenchmarkError, match="placement"):
        run(inputs, placement_name="gpu")
    with pytest.raises(lp.BenchmarkError, match="load_processes"):
        run(inputs, load_processes=0)


def test_an_out_of_memory_is_a_result(inputs: lp.Inputs, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(base, "time_iterations", boom)
    assert run(inputs)["status"] == "out_of_memory"


def test_the_environment_records_the_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = lp.environment(CPU, "e" * 40)
    assert facts["commit"] == "e" * 40
    assert facts["cpu_count"] == os.cpu_count()
    assert facts["cpu_affinity_count"] >= 1
    assert facts["torch_threads"] >= 1
    monkeypatch.delattr(os, "sched_getaffinity")
    assert lp.environment(CPU, "e" * 40)["cpu_affinity_count"] is None


# -- the sweep and the command line -------------------------------------------------------------


def test_the_sweep_runs_every_configuration_and_the_budget_skips(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    ticks = iter(range(0, 100_000, 100))
    record = lp.run_sweep(
        commit="c" * 40, device_name="cpu", model="tiny", load_processes=(1, 2), decisions=1,
        teacher_examples=300, epochs=1, iterations=1, warmup=0, profile_runs=0,
        budget_seconds=250.0, work_dir=tmp_path, clock=lambda: float(next(ticks)),
        progress=seen.append,
    )  # fmt: skip
    found = [(r["placement"], r["load_processes"], r["status"]) for r in record["results"]]
    assert found[:2] == [("host", 1, "ok"), ("host", 2, "ok")] or found[0] == ("host", 1, "ok")
    assert [f[:2] for f in found] == [("host", 1), ("host", 2), ("resident", 1), ("resident", 2)]
    assert "skipped_time_budget" in {f[2] for f in found}
    assert len(seen) == 4
    assert record["environment"]["commit"] == "c" * 40
    assert record["settings"]["micro_batch"] == lp.MICRO_BATCH
    assert record["settings"]["shared_trunk"] is True
    assert "synthetic" in record["data"]
    assert record["teacher_battle_examples"] >= 300
    assert not list(tmp_path.iterdir())  # the temporary stream is gone
    json.dumps(record)


@pytest.mark.usefixtures("shared_inputs")
def test_the_cli_writes_one_json_file(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    code = lp.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--placements", "host",
         "--load-processes", "1", "--decisions", "1", *EXAMPLES,
         "--epochs", "1", "--iterations", "1", "--warmup", "0", "--profile-runs", "1"]
    )  # fmt: skip
    assert code == 0
    results = json.loads(out.read_text())["results"]
    assert [r["status"] for r in results] == ["ok"]
    assert "phase_seconds" in results[0]


# -- the equivalence mode -----------------------------------------------------------------------


def test_a_variant_is_parsed_and_a_bad_one_refused() -> None:
    assert lp.parse_variant("64") == lp.Variant(64, None)
    assert lp.parse_variant("none:512") == lp.Variant(None, 512)
    assert lp.parse_variant("256:1024") == lp.Variant(256, 1024)
    assert lp.parse_variant("64:256+prefetch") == lp.Variant(64, 256, "fp32", True, False)
    assert lp.parse_variant("64+fused+prefetch") == lp.Variant(64, None, "fp32", True, True)
    for bad in ("1:2:3", "x", "64:y", "64+turbo"):
        with pytest.raises(lp.BenchmarkError, match="variant"):
            lp.parse_variant(bad)


def test_a_variant_may_ask_for_cuda_graphs() -> None:
    assert lp.parse_variant("256+graphs") == lp.Variant(256, None, cuda_graphs=True)
    assert not lp.parse_variant("256").cuda_graphs
    steps_only = lp.parse_variant("256+stepgraphs")
    assert steps_only == lp.Variant(256, None, cuda_graphs=True, graph_scoring=False)
    with pytest.raises(lp.BenchmarkError, match="one of"):
        lp.parse_variant("256+graphs+stepgraphs")


def equivalent(inputs: lp.Inputs, first: str, second: str) -> dict[str, Any]:
    return lp.equivalence(
        inputs=inputs,
        model="tiny",
        minibatch=256,
        epochs=2,
        device_name="cpu",
        first=lp.parse_variant(first),
        second=lp.parse_variant(second),
        probe=40,
    )


def test_the_same_variant_twice_is_zero_apart_and_the_update_moves_the_policy(
    inputs: lp.Inputs,
) -> None:
    found = equivalent(inputs, "64", "64")
    json.dumps(found)
    assert found["bit_identical"] is True
    assert found["parameters"]["relative_max"] == 0.0
    assert found["parameters"]["max_abs_element"] == 0.0
    assert found["policy_between_variants"] == {
        "kl_mean": 0.0,
        "kl_max": 0.0,
        "top1_agreement": 1.0,
    }
    assert found["value_mse_between_variants"] == 0.0
    assert 0 < found["probe_decisions"] <= 40
    assert found["policy_start_to_end"]["first"] == found["policy_start_to_end"]["second"]
    assert found["policy_start_to_end"]["first"]["kl_mean"] > 0.0  # the update moved the policy
    assert found["value_mse_start_to_end"]["first"] > 0.0


def test_another_micro_batch_is_close_and_far_closer_than_the_update_moved(
    inputs: lp.Inputs,
) -> None:
    found = equivalent(inputs, "64", "256:1024")
    assert found["bit_identical"] is False
    moved = found["policy_start_to_end"]["first"]["kl_mean"]
    assert found["policy_between_variants"]["kl_mean"] <= moved
    assert found["parameters"]["relative_max"] < 1e-2
    assert found["policy_between_variants"]["top1_agreement"] >= 0.9


@pytest.mark.usefixtures("shared_inputs")
def test_the_equivalence_cli_writes_one_json_file(tmp_path: Path) -> None:
    out = tmp_path / "eq.json"
    code = lp.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--decisions", "1",
         *EXAMPLES, "--epochs", "1", "--equivalence", "64,128", "--probe", "20"]
    )  # fmt: skip
    assert code == 0
    assert json.loads(out.read_text())["variants"][1]["micro_batch"] == 128
    with pytest.raises(lp.BenchmarkError, match="two variants"):
        lp.main(["--out", str(out), "--device", "cpu", "--model", "tiny", "--equivalence", "64"])


# -- precision, the teacher cache and the matrix -------------------------------------------------


def test_a_precision_is_known_and_a_context_leaves_the_flags_as_they_were() -> None:
    assert lp.PRECISIONS == ("fp32", "tf32", "bf16")
    before = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    with lp.precision_context("tf32", CPU):
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    assert (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()) == before
    with lp.precision_context("fp32", CPU):
        assert torch.backends.cuda.matmul.allow_tf32 is False
    with lp.precision_context("bf16", CPU):
        assert torch.is_autocast_enabled("cpu")
    with pytest.raises(lp.BenchmarkError, match="precision"):
        lp.precision_context("fp8", CPU).__enter__()


def test_the_flags_come_back_after_an_error_inside_the_context() -> None:
    before = torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(RuntimeError), lp.precision_context("tf32", CPU):
        raise RuntimeError("boom")
    assert torch.backends.cuda.matmul.allow_tf32 == before


def test_tf32_needs_an_ampere_gpu_and_bf16_the_device_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert lp.precision_supported("fp32", CPU)
    assert not lp.precision_supported("tf32", CPU)
    assert lp.precision_supported("bf16", CPU)
    cuda = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 0))
    assert lp.precision_supported("tf32", cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
    assert not lp.precision_supported("tf32", cuda)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_k: False)
    assert not lp.precision_supported("bf16", cuda)


def test_a_precision_the_device_cannot_run_is_a_status_not_a_crash(inputs: lp.Inputs) -> None:
    entry = run(inputs, precision="tf32")
    assert entry["status"] == "unsupported"
    assert entry["precision"] == "tf32"


def test_a_bf16_configuration_is_timed_and_says_its_precision(inputs: lp.Inputs) -> None:
    entry = run(inputs, precision="bf16")
    assert entry["status"] == "ok"
    assert entry["precision"] == "bf16"
    assert entry["samples_per_second"] > 0
    assert set(entry["phase_seconds"]) == {*lp.PHASES, "other"}


def test_a_tf32_configuration_runs_where_the_device_supports_it(
    inputs: lp.Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lp, "precision_supported", lambda *_a: True)
    entry = run(inputs, precision="tf32")
    assert entry["status"] == "ok"
    assert entry["precision"] == "tf32"


def same(a: Any, b: Any) -> bool:
    """Equality that looks into tensors and dataclasses (``==`` on a tensor is not a bool)."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
        )
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def test_the_tensor_aware_comparison_tells_equal_from_different() -> None:
    one, two = torch.ones(3), torch.zeros(3)
    assert same((one, 1), (one.clone(), 1))
    assert not same(one, two)
    assert not same(one, 1)
    assert not same([one], [one, one])
    assert not same([one, 2], [one, 3])


def test_the_cache_off_teacher_shares_the_stream_but_reads_no_cache(inputs: lp.Inputs) -> None:
    plain = lp.uncached_teacher(inputs.teacher)
    assert len(plain) == len(inputs.teacher)
    assert plain._cache_key is None
    assert same(plain.fetch([0, 1]), inputs.teacher.fetch([0, 1]))
    assert plain._cache is None
    assert inputs.teacher._cache is not None  # the original still has (and built) its cache


def test_a_configuration_says_whether_the_teacher_cache_was_on(inputs: lp.Inputs) -> None:
    cached = run(inputs, teacher_cache=True)
    plain = run(inputs, teacher_cache=False)
    assert (cached["teacher_cache"], cached["teacher_cache_active"]) == (True, True)
    assert (plain["teacher_cache"], plain["teacher_cache_active"]) == (False, False)
    assert plain["first_iteration_losses"] == cached["first_iteration_losses"]


def test_a_variant_may_name_a_precision() -> None:
    assert lp.parse_variant("64@bf16") == lp.Variant(64, None, "bf16")
    assert lp.parse_variant("64:1024@tf32") == lp.Variant(64, 1024, "tf32")
    assert lp.parse_variant("64@bf16+prefetch+fused") == lp.Variant(64, None, "bf16", True, True)
    for bad in ("64@fp8", "64@", "64@bf16@fp32"):
        with pytest.raises(lp.BenchmarkError, match="variant"):
            lp.parse_variant(bad)


def test_bf16_against_fp32_is_measured_and_not_assumed(inputs: lp.Inputs) -> None:
    found = equivalent(inputs, "64", "64@bf16")
    assert found["variants"][1]["precision"] == "bf16"
    assert found["parameters"]["relative_max"] > 0.0  # bf16 is not bit-equal
    assert found["policy_between_variants"]["kl_mean"] >= 0.0


MATRIX_ARGS: dict[str, Any] = {
    "commit": "c" * 40, "device_name": "cpu", "model": "tiny", "decisions": 1,
    "teacher_examples": TEACHER_EXAMPLES, "epochs": 1, "iterations": 1, "warmup": 0,
    "profile_runs": 0, "placement": "host", "probe": 20,
}  # fmt: skip


def small_cases() -> list[Any]:
    return [matrix.Case(64, 1, False, "fp32"), matrix.Case(128, 2, True, "bf16")]


def test_the_matrix_runs_every_case_and_every_equivalence_on_one_set_of_inputs(
    tmp_path: Path,
) -> None:
    seen: list[dict[str, Any]] = []
    record = lp.run_matrix(
        cases=small_cases(), equivalences=[("64", "128")], work_dir=tmp_path,
        progress=seen.append, **MATRIX_ARGS,
    )  # fmt: skip
    json.dumps(record)
    assert [r["case"] for r in record["results"]] == [c.name for c in small_cases()]
    assert [r["status"] for r in record["results"]] == ["ok", "ok"]
    assert [r["load_processes"] for r in record["results"]] == [1, 2]
    assert record["results"][1]["precision"] == "bf16"
    assert [entry.get("case") or entry["pair"] for entry in seen][2:] == ["64,128"]
    assert record["teacher_cache_build_seconds"] >= 0.0
    assert record["equivalence"][0]["pair"] == "64,128"
    assert record["equivalence"][0]["status"] == "ok"
    assert record["environment"]["commit"] == "c" * 40
    assert "synthetic" in record["data"]
    assert not list(tmp_path.iterdir())


@pytest.mark.usefixtures("shared_inputs")
def test_the_matrix_budget_skips_the_tail_and_unsupported_or_full_equivalences_are_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter(range(0, 100_000, 100))
    record = lp.run_matrix(
        cases=small_cases(), equivalences=[("64", "64@tf32")], work_dir=tmp_path,
        budget_seconds=150.0, clock=lambda: float(next(ticks)), **MATRIX_ARGS,
    )  # fmt: skip
    assert [r["status"] for r in record["results"]] == ["ok", "skipped_time_budget"]
    assert record["equivalence"] == [{"pair": "64,64@tf32", "status": "unsupported"}]

    def boom(**_k: object) -> None:
        raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(lp, "equivalence", boom)
    full = lp.run_matrix(
        cases=[], equivalences=[("64", "256")], work_dir=tmp_path, **MATRIX_ARGS
    )  # fmt: skip
    (pair,) = full["equivalence"]  # in a clean checkout it is also stamped with its settings
    assert (pair["pair"], pair["status"]) == ("64,256", "out_of_memory")


@pytest.mark.usefixtures("shared_inputs")
def test_the_graphs_cases_carry_the_flag_the_minibatch_and_what_the_graphs_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = [
        matrix.Case(8, 1, True, "fp32"),
        matrix.Case(8, 1, True, "fp32", True),
        matrix.Case(16, 1, True, "fp32", False, 16),
        matrix.Case(8, 1, True, "fp32", True, None, "tiny-sheet"),
        matrix.Case(8, 1, True, "fp32", True, graph_scoring=False),
    ]
    # on a CPU the graphs flag is refused: the case is an error result, not a crash
    refused = lp.run_matrix(cases=cases[1:2], equivalences=[], work_dir=tmp_path, **MATRIX_ARGS)
    (row,) = refused["results"]
    assert row["status"] == "error"
    assert row["error_type"] == "LearnerError"
    assert row["cuda_graphs"] is True
    assert row["minibatch_size"] == 256
    # with the capture emulated the graphs case runs and says what the graphs did
    # and the graphs profile measures its production network, here the tiny one with the sheet
    monkeypatch.setattr(graphs, "backend_for", lambda device: EagerBackend())
    monkeypatch.setattr(matrix, "PRODUCTION_MODEL", "tiny-sheet")
    record = lp.run_matrix(
        cases=cases,
        equivalences=[("8", "8+graphs")],
        work_dir=tmp_path,
        profile="graphs",
        **{**MATRIX_ARGS, "profile_runs": 1},
    )
    plain, graphed, larger, sheet, steps_only = record["results"]
    assert [r["status"] for r in record["results"]] == ["ok"] * 5
    # the steps alone: no scoring pass is captured; with them, the scoring passes are
    assert steps_only["graph_scoring"] is False
    assert steps_only["graph_stats"]["score_captures"] == 0
    assert graphed["graph_scoring"] is True
    assert graphed["graph_stats"]["score_eager"] > 0
    # what the teacher fetch's time went to is reported, graphs off and on
    for row in (plain, graphed):
        detail = row["teacher_fetch_detail"]
        assert set(detail) == {"gc_collections", "gc_seconds", "cpu_seconds", "tracked_objects"}
        assert len(detail["gc_collections"]) == 3
        assert detail["tracked_objects"] > 0
    assert sheet["model"] == "tiny-sheet"
    assert sheet["graph_stats"]["captures"] > 0
    assert plain["model"] == "tiny"
    assert plain["cuda_graphs"] is False
    assert plain["graph_stats"] is None
    assert graphed["cuda_graphs"] is True
    assert graphed["graph_stats"]["captures"] > 0
    assert graphed["graph_stats"]["failure"] is None
    assert graphed["optimiser_steps_per_iteration"] == plain["optimiser_steps_per_iteration"]
    assert larger["minibatch_size"] == 16
    assert plain["minibatch_size"] == 256
    (pair,) = record["equivalence"]
    assert pair["status"] == "ok"
    assert pair["bit_identical"] is True
    assert pair["variants"][1]["cuda_graphs"] is True
    assert record["environment"] is not None
    summary = matrix.summarise(record)
    assert summary["cases"][2]["minibatch_size"] == 16
    assert summary["equivalence"][0]["bit_identical"] is True


def test_the_md_recipe_is_the_committed_run_config_s_training_settings(inputs: lp.Inputs) -> None:
    committed = json.loads((lp.ROOT / lp.MD_CONFIG).read_text())
    ppo = committed["ppo"]
    assert ppo["learning_rate_micro"] == 30
    assert lp.recipe_ppo("md") == ppo
    assert lp.recipe_config("lineage") == lb.PUBLIC_CONFIG
    cfg = lp.production_config(
        "tiny-sheet", ppo["minibatch_size"], ppo["epochs"], "cpu", "0" * 64, recipe="md"
    )
    assert cfg.ppo.anchor is None
    assert cfg.ppo.imitation is None
    learner = lp.build_learner(cfg, inputs.game, CPU, 64, None)
    assert not learner.anchors
    preview, battle = (learner.networks[role].state_dict() for role in ("preview", "battle"))
    assert any(not torch.equal(preview[k], battle[k]) for k in preview), "two networks of their own"
    with pytest.raises(lp.BenchmarkError, match="recipe is one of"):
        lp.production_config("tiny", 256, 2, "cpu", "0" * 64, recipe="other")


@pytest.mark.usefixtures("shared_inputs")
def test_the_production_profile_runs_without_a_teacher_and_goes_on_from_what_is_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lb, "checkout_state", lambda: "clean")
    monkeypatch.setattr(graphs, "backend_for", lambda device: EagerBackend())
    cases = [
        matrix.Case(n, 1, False, "fp32", g, None, "tiny-sheet") for n, g in ((8, False), (8, True))
    ]
    seen: list[dict[str, Any]] = []
    arguments = {
        **MATRIX_ARGS,
        "cases": cases,
        "equivalences": [("8", "8+graphs")],
        "work_dir": tmp_path,
        "profile": "production",
        "pair_model": "tiny-sheet",
        "progress": seen.append,
        "profile_runs": 1,
    }
    record = lp.run_matrix(**arguments)
    assert [r["status"] for r in record["results"]] == ["ok", "ok"]
    assert {r["recipe"] for r in record["results"]} == {record["recipe"]} == {"md"}
    assert record["results"][0]["phase_seconds"]["teacher_fetch"] == 0.0
    assert record["equivalence"][0]["bit_identical"] is True
    assert matrix.summarise(record)["cases"][0]["recipe"] == "md"
    # the values used are recorded, not the config's own
    used = record["settings"]["ppo"]
    assert (used["minibatch_size"], used["epochs"]) == (256, 1)
    assert used["learning_rate_micro"] == 30
    # a second run measures only what is missing
    done = {entry.get("case") or entry["pair"]: json.loads(json.dumps(entry)) for entry in seen}
    assert len(done) == 3
    del done[cases[1].name]
    seen.clear()
    again = lp.run_matrix(**arguments, done=done)
    assert again["results"][0] is done[cases[0].name]
    assert [entry.get("case") for entry in seen] == [cases[1].name]


@pytest.fixture
def resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inputs: lp.Inputs) -> Any:
    """Runs one case and one pair with stand-ins; gives what was measured and the record."""
    monkeypatch.setattr(lp, "build_inputs", lambda *_: inputs)
    monkeypatch.setattr(lb, "checkout_state", lambda: "clean")
    ran: list[str] = []
    status = {"case": "ok"}

    def measured(**arguments: Any) -> dict[str, Any]:
        ran.append(arguments["model"])
        return {"status": status["case"]}

    def compared(**_: Any) -> dict[str, Any]:
        ran.append("pair")
        return {}

    monkeypatch.setattr(lp, "measure", measured)
    monkeypatch.setattr(lp, "equivalence", compared)

    def run(done: dict[str, Any] | None = None, **changed: Any) -> tuple[list[str], dict[str, Any]]:
        ran.clear()
        status["case"] = changed.pop("status", "ok")
        arguments: dict[str, Any] = {
            **MATRIX_ARGS,
            "cases": [matrix.Case(8, 1, False, "fp32")],
            "equivalences": [("8", "16")],
            "work_dir": tmp_path,
            **changed,
        }
        record = lp.run_matrix(**arguments, done=done)
        entries = record["results"] + record["equivalence"]
        by_name = {e.get("case") or e["pair"]: json.loads(json.dumps(e)) for e in entries}
        return list(ran), by_name

    return run


BOTH = ["tiny", "pair"]


def test_a_result_measured_under_anything_else_is_measured_again(
    resumed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran, done = resumed()
    assert ran == BOTH
    assert resumed(done)[0] == [], "the same commit, machine and settings: nothing is repeated"
    assert resumed(done, commit="d" * 40)[0] == BOTH
    assert resumed(done, minibatch=128)[0] == BOTH
    assert resumed(done, iterations=2)[0] == BOTH
    assert resumed(done, profile="production", pair_model="tiny")[0] == BOTH, "another recipe"
    assert resumed({k: {**e, "measured_under": None} for k, e in done.items()})[0] == BOTH
    facts = lp.environment
    monkeypatch.setattr(lp, "environment", lambda d, c: {**facts(d, c), "torch": "0.0"})
    assert resumed(done)[0] == BOTH


@pytest.mark.parametrize("state", ["dirty", None])
def test_a_checkout_with_changes_gives_and_takes_no_earlier_result(
    resumed: Any, monkeypatch: pytest.MonkeyPatch, state: str | None
) -> None:
    _, clean = resumed()
    monkeypatch.setattr(lb, "checkout_state", lambda: state)
    ran, dirty = resumed(clean)
    assert ran == BOTH, "a clean result is not this code's"
    assert all("measured_under" not in entry for entry in dirty.values())
    assert resumed(dirty)[0] == BOTH, "nor is one dirty checkout another's"
    monkeypatch.setattr(lb, "checkout_state", lambda: "clean")
    assert resumed(dirty)[0] == BOTH, "the commit's name does not say what ran"


def test_only_what_was_measured_is_kept(resumed: Any) -> None:
    name = matrix.Case(8, 1, False, "fp32").name
    ticks = iter(range(0, 10_000, 100))
    _, skipped = resumed(budget_seconds=1, clock=lambda: float(next(ticks)))
    assert skipped[name]["status"] == "skipped_time_budget"
    assert "measured_under" not in skipped[name]
    assert resumed(skipped)[0] == ["tiny"], "a larger budget measures it; the pair stands"
    for status in ("unsupported", "error"):
        _, found = resumed(status=status)
        assert "measured_under" not in found[name]
        assert resumed(found)[0] == ["tiny"]
    for status in ("out_of_memory", "resident_over_budget"):
        _, found = resumed(status=status)
        assert resumed(found)[0] == [], "a finding about this machine"
    # a stamp alone is not enough
    _, done = resumed()
    done[name]["status"] = "skipped_time_budget"
    assert resumed(done)[0] == ["tiny"]


def test_an_unknown_fact_never_matches_and_no_gpu_is_a_known_one() -> None:
    facts = {
        "commit": "c" * 40,
        "gpu_name": "A GPU",
        "driver_version": "570.1",
        "torch": "2.14",
        "cuda": "13.0",
        "device": "cuda",
    }
    assert lp.stamped_facts(facts, "clean") == facts
    for key in ("gpu_name", "driver_version", "torch", "cuda", "commit"):
        assert lp.stamped_facts({**facts, key: None}, "clean") is None, key
    assert lp.stamped_facts(facts, "dirty") is None
    assert lp.stamped_facts(facts, None) is None
    cpu = {**facts, "device": "cpu", "gpu_name": None, "driver_version": None, "cuda": None}
    found = lp.stamped_facts(cpu, "clean")
    assert found is not None
    assert (found["gpu_name"], found["driver_version"], found["cuda"]) == ("no GPU",) * 3
    assert lp.stamped_facts({**cpu, "torch": None}, "clean") is None


def test_the_md_recipe_reads_its_sizes_from_its_own_config(tmp_path: Path) -> None:
    root = tmp_path
    (root / "config/training").mkdir(parents=True)
    committed = json.loads((lp.ROOT / lp.MD_CONFIG).read_text())
    committed["model"]["d_model"] = 128
    committed["learner"]["threads"] = 3
    (root / lp.MD_CONFIG).write_text(json.dumps(committed))
    # the other config is absent there: reading it would fail
    made = lp.production_config("production-md", 256, 4, "cpu", "0" * 64, root, recipe="md")
    assert made.model.d_model == 128
    assert made.threads == 3
    with pytest.raises(FileNotFoundError):
        lp.production_config("production-md", 256, 4, "cpu", "0" * 64, root)


def test_the_matrix_refuses_a_private_directory(tmp_path: Path) -> None:
    with pytest.raises(lp.BenchmarkError, match="private-data"):
        lp.run_matrix(
            cases=[], equivalences=[], work_dir=tmp_path / "private-data", **MATRIX_ARGS
        )  # fmt: skip


@pytest.mark.usefixtures("shared_inputs")
def test_the_matrix_command_writes_one_summary_json(tmp_path: Path) -> None:
    out = tmp_path / "m.json"
    code = lp.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--decisions", "1",
         *EXAMPLES, "--epochs", "1", "--iterations", "1", "--warmup", "0",
         "--profile-runs", "0", "--probe", "20", "--matrix", "quick", "--matrix-loaders", "1",
         "--matrix-placement", "host"]
    )  # fmt: skip
    assert code == 0
    summary = json.loads(out.read_text())
    assert summary["summary_format"] == 1
    assert summary["cases"][0]["case"] == "mb64-lp1-nocache-fp32"
    assert summary["raw"]["results"][0]["case"] == "mb64-lp1-nocache-fp32"
    assert all(e["pair"] for e in summary["equivalence"])


def test_the_parameter_bound_is_not_vacuous_a_perturbed_set_exceeds_it() -> None:
    start = {"w": torch.ones(8), "b": torch.full((4,), 0.5)}
    near = {k: v + 1e-6 for k, v in start.items()}
    far = {k: v * 1.1 for k, v in start.items()}
    assert lp.parameter_distance(near, start, start)["relative_max"] < 1e-2
    assert lp.parameter_distance(far, start, start)["relative_max"] > 1e-2
    assert lp.parameter_distance(start, start, start)["relative_max"] == 0.0


@pytest.mark.usefixtures("shared_inputs")
def test_a_failing_case_or_pair_is_a_result_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = lp.measure

    def flaky(**arguments: Any) -> dict[str, Any]:
        if arguments["micro_batch"] == 64:
            raise ValueError("a value that must not be recorded")
        return real(**arguments)

    def broken(**_k: object) -> None:
        raise ZeroDivisionError("nope")

    monkeypatch.setattr(lp, "measure", flaky)
    monkeypatch.setattr(lp, "equivalence", broken)
    record = lp.run_matrix(
        cases=small_cases(), equivalences=[("64", "128")], work_dir=tmp_path, **MATRIX_ARGS
    )
    first, second = record["results"]
    assert first["status"] == "error"
    assert first["error_type"] == "ValueError"
    assert first["case"] == small_cases()[0].name
    assert first["micro_batch"] == 64
    assert "must not be recorded" not in json.dumps(record)
    assert second["status"] == "ok"
    assert record["equivalence"] == [
        {"pair": "64,128", "status": "error", "error_type": "ZeroDivisionError"}
    ]


def test_bf16_scoring_passes_run_and_fp32_stays_bit_identical(inputs: lp.Inputs) -> None:
    cfg = config(inputs)
    learner = lp.build_learner(cfg, inputs.game, CPU, 64, None)
    steps = [s for t in inputs.steps if t.role == "battle" for s in t.steps][:8]
    plain = learner._anchor_scores("battle", steps)
    with lp.precision_context("bf16", CPU):
        mixed = learner._anchor_scores("battle", steps)
    assert len(mixed) == len(plain) == len(steps)
    assert all(torch.isfinite(m).all() for m in mixed)
    again = learner._anchor_scores("battle", steps)
    assert all(torch.equal(a, b) for a, b in zip(plain, again, strict=True))


def test_bf16_runs_the_matmuls_in_bf16_but_hands_the_loss_float32(inputs: lp.Inputs) -> None:
    learner = lp.build_learner(config(inputs), inputs.game, CPU, 64, None)
    steps = [s for t in inputs.steps if t.role == "battle" for s in t.steps][:4]
    batch = collate([s.query for s in steps])
    original = PolicyNetwork.forward
    with lp.precision_context("bf16", CPU):
        out = learner.networks["battle"](batch)
        assert out.logits.dtype == torch.float32
        assert out.value.dtype == torch.float32
        assert PolicyNetwork.forward is not original
    assert PolicyNetwork.forward is original
    assert learner.networks["battle"](batch).logits.dtype == torch.float32


def test_bf16_takes_the_optimiser_steps_of_fp32_and_a_sane_first_loss(inputs: lp.Inputs) -> None:
    cfg = config(inputs)
    reports = {}
    for precision in ("fp32", "bf16"):
        learner = lp.build_learner(cfg, inputs.game, CPU, 64, None)
        with lp.precision_context(precision, CPU):
            reports[precision] = learner.train(inputs.steps, None, inputs.teacher)
    fp32, bf16 = reports["fp32"], reports["bf16"]
    for role in fp32.roles:
        assert bf16.roles[role].optimiser_steps == fp32.roles[role].optimiser_steps
        assert bf16.roles[role].epochs_run == fp32.roles[role].epochs_run
        # A sanity bound only: bf16 noise differs by CPU. The stale-weight bug is pinned below.
        assert abs(bf16.roles[role].policy_loss - fp32.roles[role].policy_loss) < 1e-3


def test_bf16_forward_sees_parameters_changed_in_place_inside_one_block(inputs: lp.Inputs) -> None:
    learner = lp.build_learner(config(inputs), inputs.game, CPU, 64, None)
    steps = [s for t in inputs.steps if t.role == "battle" for s in t.steps][:4]
    batch = collate([s.query for s in steps])
    network = learner.networks["battle"]
    with lp.precision_context("bf16", CPU), torch.no_grad():
        before = network(batch).logits.clone()
        for param in network.parameters():
            param.add_(0.5)  # what an optimiser step does: in place, same tensor objects
        after = network(batch).logits.clone()
    # A fresh forward, computed outside any cast cache, on the changed parameters.
    with lp.precision_context("bf16", CPU), torch.no_grad():
        fresh = network(batch).logits.clone()
    assert not torch.equal(before, after)
    assert torch.equal(after, fresh)


# -- the overlap and fused-Adam options ---------------------------------------------------------


def test_the_overlap_options_are_recorded_and_the_prefetch_changes_no_bit(
    inputs: lp.Inputs,
) -> None:
    entry = run(inputs, prefetch=True, fused_adam=True)
    assert entry["status"] == "ok"
    assert (entry["prefetch"], entry["fused_adam"]) == (True, True)
    assert run(inputs)["prefetch"] is False
    found = equivalent(inputs, "64", "64+prefetch")
    assert found["policy_between_variants"]["kl_mean"] == 0.0
    assert found["variants"][1]["prefetch"] is True
    fused = equivalent(inputs, "64", "64+fused")
    assert fused["variants"][1]["fused_adam"] is True


@pytest.mark.usefixtures("shared_inputs")
def test_the_cli_takes_the_overlap_flags(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    code = lp.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--placements", "host",
         "--load-processes", "1", "--decisions", "1", *EXAMPLES,
         "--epochs", "1", "--iterations", "1", "--warmup", "0", "--profile-runs", "0",
         "--prefetch", "--fused-adam"]
    )  # fmt: skip
    assert code == 0
    record = json.loads(out.read_text())
    assert record["settings"]["prefetch"] is True
    assert record["results"][0]["fused_adam"] is True


def test_the_production_micro_batch_is_the_minibatch_and_the_docs_say_so() -> None:
    assert lp.MICRO_BATCH == lp.PRODUCTION_PPO["minibatch_size"] == 256
    text = (lp.ROOT / "docs" / "training-run.md").read_text()
    assert "`--learner-micro-batch 256`" in text
    assert "stays in float32 with TF32 off" in text
