"""The Colab run matrix and its one JSON summary: pure data, standard library only."""

from __future__ import annotations

import ast
import json
from typing import Any

import pytest

from scripts import learner_benchmark_matrix as m


def test_the_module_imports_only_the_standard_library() -> None:
    tree = ast.parse((m.ROOT / "scripts/learner_benchmark_matrix.py").read_text())
    names = {
        a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    } | {
        n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
    }
    assert names <= {"__future__", "dataclasses", "pathlib", "typing", "collections"}


def test_a_case_names_itself_from_its_four_settings() -> None:
    case = m.Case(256, 2, True, "bf16")
    assert case.name == "mb256-lp2-cache-bf16"
    assert m.Case(64, 4, False, "fp32").name == "mb64-lp4-nocache-fp32"


@pytest.mark.parametrize("profile", m.SWEEP_PROFILES)
def test_every_profile_starts_at_the_baseline_and_has_unique_cases(profile: str) -> None:
    cases = m.build_cases(profile, (1, 2, 4))
    assert cases[0] == m.Case(64, 4, False, "fp32"), "the baseline is the first case"
    assert len({c.name for c in cases}) == len(cases)
    assert all(c.micro_batch in m.MICRO_BATCHES for c in cases)
    assert all(c.precision in m.PRECISIONS for c in cases)
    assert all(c.load_processes in (1, 2, 4) for c in cases)


def test_the_profiles_grow_and_the_full_one_is_the_whole_product() -> None:
    quick, standard, full = (len(m.build_cases(p, (1, 2, 4))) for p in m.SWEEP_PROFILES)
    assert quick < standard < full
    cases = m.build_cases("full", (1, 2, 4))
    fp32 = {
        (c.micro_batch, c.load_processes, c.teacher_cache) for c in cases if c.precision == "fp32"
    }
    assert len(fp32) == 4 * 3 * 2
    assert {c.precision for c in cases} == {"fp32", "tf32", "bf16"}


def test_a_case_names_its_graphs_and_its_minibatch() -> None:
    assert m.Case(256, 4, True, "fp32", True).name == "mb256-lp4-cache-fp32-graphs"
    steps_only = m.Case(256, 4, True, "fp32", True, graph_scoring=False)
    assert steps_only.name == "mb256-lp4-cache-fp32-stepgraphs"
    assert m.Case(512, 4, True, "fp32", False, 512).name == "mb512-lp4-cache-fp32-minibatch512"
    assert (
        m.Case(1024, 4, True, "fp32", True, 1024).name
        == "mb1024-lp4-cache-fp32-minibatch1024-graphs"
    )


def test_the_graphs_profile_is_the_production_setting_graphs_off_then_on() -> None:
    cases = m.build_cases("graphs", (1, 2, 4))
    production = m.PRODUCTION_MODEL
    assert cases[0] == m.Case(256, 4, True, "fp32", False, None, production), "graphs off first"
    # the steps alone, then the steps and the scoring passes: what the scoring capture adds
    assert cases[1] == m.Case(256, 4, True, "fp32", True, None, production, graph_scoring=False)
    assert cases[1].name == "mb256-lp4-cache-fp32-production-md-stepgraphs"
    assert cases[2] == m.Case(256, 4, True, "fp32", True, None, production)
    assert cases[2].name == "mb256-lp4-cache-fp32-production-md-graphs"
    assert {c.model for c in cases} == {"production-md"}
    assert m.profile_model("graphs") == "production-md"
    assert all(m.profile_model(p) is None for p in m.SWEEP_PROFILES)
    assert all(c.graph_scoring for c in cases[2:])
    assert [(c.micro_batch, c.minibatch, c.cuda_graphs) for c in cases[3:]] == [
        (512, 512, False),
        (512, 512, True),
        (1024, 1024, False),
        (1024, 1024, True),
    ]
    assert {(c.teacher_cache, c.precision, c.load_processes) for c in cases} == {(True, "fp32", 4)}
    # the sweeps never override the production minibatch nor turn graphs on
    for profile in m.SWEEP_PROFILES:
        assert all(
            c.minibatch is None and not c.cuda_graphs and c.model is None
            for c in m.build_cases(profile, (1, 4))
        )


def test_the_graphs_pairs_compare_eager_with_itself_then_with_the_replay() -> None:
    assert m.equivalence_pairs("graphs") == [("256", "256"), ("256", "256+graphs")]


def test_the_production_profile_measures_the_m_d_run_and_draws_no_teacher() -> None:
    cases = m.build_cases("production", (1, 2, 4))
    assert [(c.micro_batch, c.cuda_graphs) for c in cases] == [
        (256, False),
        (256, True),
        (128, True),
        (64, True),
    ]
    assert {(c.model, c.precision, c.teacher_cache, c.load_processes) for c in cases} == {
        ("production-md", "fp32", False, 1)
    }
    assert m.equivalence_pairs("production") == [
        ("256", "256"),
        ("256", "256+graphs"),
        ("256", "64"),
    ]
    assert m.profile_model("production") == "production-md"
    assert m.profile_recipe("production") == "md"
    assert {m.profile_recipe(p) for p in (None, "graphs", *m.SWEEP_PROFILES)} == {"lineage"}


def test_the_loader_counts_given_are_the_ones_used() -> None:
    cases = m.build_cases("standard", (1, 8))
    assert {c.load_processes for c in cases} == {1, 8}
    assert cases[0].load_processes == 8


def test_a_bad_profile_or_loader_list_is_refused() -> None:
    with pytest.raises(ValueError, match="profile"):
        m.build_cases("huge", (1, 4))
    with pytest.raises(ValueError, match="loader"):
        m.build_cases("quick", ())
    with pytest.raises(ValueError, match="loader"):
        m.build_cases("quick", (0, 4))


def test_the_equivalence_pairs_cover_the_batch_and_the_precision_questions() -> None:
    pairs = m.equivalence_pairs("standard")
    assert ("64", "256") in pairs
    assert ("64", "512") in pairs
    assert ("64", "64@bf16") in pairs
    assert len(m.equivalence_pairs("quick")) < len(pairs)
    assert m.equivalence_pairs("full") == pairs
    with pytest.raises(ValueError, match="profile"):
        m.equivalence_pairs("huge")


def entry(case: m.Case, **overrides: Any) -> dict[str, Any]:
    found: dict[str, Any] = {
        "case": case.name,
        "status": "ok",
        "micro_batch": case.micro_batch,
        "load_processes": case.load_processes,
        "teacher_cache": case.teacher_cache,
        "precision": case.precision,
        "cuda_graphs": case.cuda_graphs,
        "graph_stats": None,
        "minibatch_size": case.minibatch or 256,
        "optimiser_steps_per_iteration": 72,
        "median_seconds": 10.0,
        "samples_per_second": 1000.0,
        "peak_memory_bytes": 3 << 30,
        "phase_share": {"backward": 0.5, "other": 0.5},
        "utilisation_readings": [1, 2],
    }
    return found | overrides


def record() -> dict[str, Any]:
    base = m.Case(64, 4, False, "fp32")
    fast = m.Case(256, 4, True, "bf16")
    return {
        "environment": {"gpu_name": "Test GPU", "torch": "9"},
        "profile": "quick",
        "teacher_cache_build_seconds": 1.5,
        "results": [
            entry(base),
            entry(fast, median_seconds=5.0, samples_per_second=2000.0),
            entry(m.Case(512, 4, True, "fp32"), status="out_of_memory"),
            {"case": m.Case(128, 4, True, "fp32").name, "status": "skipped_time_budget"},
        ],
        "equivalence": [
            {
                "pair": "64,256",
                "variants": [{"micro_batch": 64}, {"micro_batch": 256}],
                "parameters": {"relative_max": 1e-4, "max_abs_element": 1e-6},
                "bit_identical": False,
                "policy_between_variants": {"kl_mean": 1e-6, "kl_max": 1e-5, "top1_agreement": 1.0},
                "policy_start_to_end": {"first": {"kl_mean": 1e-3}},
                "value_mse_between_variants": 1e-7,
                "probe_decisions": 10,
            },
            {"pair": "64,64@bf16", "status": "unsupported"},
        ],
    }


def test_the_summary_ranks_against_the_baseline_and_keeps_every_status() -> None:
    summary = m.summarise(record())
    json.dumps(summary)
    assert summary["summary_format"] == m.SUMMARY_FORMAT
    assert summary["environment"]["gpu_name"] == "Test GPU"
    rows = {r["case"]: r for r in summary["cases"]}
    assert rows["mb64-lp4-nocache-fp32"]["speedup_vs_baseline"] == 1.0
    assert rows["mb256-lp4-cache-bf16"]["speedup_vs_baseline"] == 2.0
    assert rows["mb256-lp4-cache-bf16"]["decisions_per_second"] == 2000.0
    assert rows["mb256-lp4-cache-bf16"]["peak_memory_gib"] == 3.0
    assert rows["mb256-lp4-cache-bf16"]["phase_share"] == {"backward": 0.5, "other": 0.5}
    assert rows["mb256-lp4-cache-bf16"]["minibatch_size"] == 256
    assert rows["mb256-lp4-cache-bf16"]["optimiser_steps_per_iteration"] == 72
    assert rows["mb256-lp4-cache-bf16"]["cuda_graphs"] is False
    assert rows["mb256-lp4-cache-bf16"]["graph_stats"] is None
    assert rows["mb512-lp4-cache-fp32"]["status"] == "out_of_memory"
    assert rows["mb512-lp4-cache-fp32"]["speedup_vs_baseline"] is None
    assert summary["best"]["case"] == "mb256-lp4-cache-bf16"
    assert summary["baseline"] == "mb64-lp4-nocache-fp32"
    assert summary["not_run"] == ["mb128-lp4-cache-fp32"]
    assert summary["teacher_cache_build_seconds"] == 1.5
    assert "utilisation_readings" not in json.dumps(summary)


def test_the_summary_carries_the_equivalence_metrics_or_says_why_not() -> None:
    found = {e["pair"]: e for e in m.summarise(record())["equivalence"]}
    kept = found["64,256"]
    assert kept["status"] == "ok"
    assert kept["bit_identical"] is False
    assert kept["parameter_max_abs_element"] == 1e-6
    assert kept["parameter_relative_max"] == 1e-4
    assert kept["policy_kl_mean"] == 1e-6
    assert kept["policy_kl_max"] == 1e-5
    assert kept["top1_agreement"] == 1.0
    assert kept["value_mse"] == 1e-7
    assert kept["update_moved_policy_kl_mean"] == 1e-3
    assert found["64,64@bf16"] == {"pair": "64,64@bf16", "status": "unsupported"}


def test_a_summary_without_a_baseline_result_has_no_speedups() -> None:
    rec = record()
    rec["results"][0]["status"] = "out_of_memory"
    summary = m.summarise(rec)
    assert all(r["speedup_vs_baseline"] is None for r in summary["cases"])
    assert summary["best"]["case"] == "mb256-lp4-cache-bf16"


def test_a_summary_with_nothing_measured_has_no_best() -> None:
    summary = m.summarise({"environment": {}, "results": [], "equivalence": []})
    assert summary["best"] is None
    assert summary["baseline"] is None
    assert summary["cases"] == []


def test_nvidia_smi_output_is_read_into_the_gpu_facts_and_a_bad_one_refused() -> None:
    found = m.parse_nvidia_smi("Tesla T4, 15360 MiB, 535.104.05\n")
    assert found == {
        "gpu_name": "Tesla T4",
        "gpu_memory_mib": 15360,
        "driver_version": "535.104.05",
    }
    assert (
        m.parse_nvidia_smi("NVIDIA A100-SXM4-40GB, 40960 MiB, 550.54\nsecond line, 1 MiB, x")[
            "gpu_name"
        ]
        == "NVIDIA A100-SXM4-40GB"
    )
    for bad in ("", "no commas here", "name, many MiB, 1", "name, 100 GB, 1"):
        with pytest.raises(ValueError, match="nvidia-smi"):
            m.parse_nvidia_smi(bad)
