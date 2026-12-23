"""The Colab learner benchmark: tiny sizes on CPU, the real learner step, synthetic data."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner import trainer
from areneon_ml.model.batch import collate
from areneon_ml.model.gamedata import GameData
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_benchmark as lb
from scripts import learner_benchmark_requirements as requirements
from tests.ml.learner.support import make_stream


def game() -> GameData:
    return GameData.from_table(json.loads((engine_data_path(ACTIVE_FORMAT)).read_text()))


def small_set() -> list:  # type: ignore[type-arg]
    config = lb.benchmark_config("tiny", 16, 1, "cpu")
    found, per_role = lb.synthetic_set(config, game(), 1)
    assert set(per_role) == {"preview", "battle"}
    return found


def test_the_set_is_repeated_to_the_asked_size() -> None:
    config = lb.benchmark_config("tiny", 16, 1, "cpu")
    one, _ = lb.synthetic_set(config, game(), 1)
    two, per_role = lb.synthetic_set(config, game(), sum(len(t.steps) for t in one) + 1)
    assert len(two) == 2 * len(one)
    assert len({(t.role, t.episode) for t in two}) == len(two)
    assert sum(per_role.values()) == sum(len(t.steps) for t in two)


def test_the_public_config_takes_its_sizes_from_the_committed_record() -> None:
    config = lb.benchmark_config("public", 1024, 2, "cpu")
    record = json.loads((lb.ROOT / "config/training/public-gpu16.json").read_text())
    assert config.model.d_model == record["model"]["d_model"]
    assert (config.ppo.minibatch_size, config.ppo.epochs) == (1024, 2)
    with pytest.raises(lb.BenchmarkError, match="the model is one of"):
        lb.benchmark_config("huge", 16, 1, "cpu")


def test_the_production_md_model_is_the_public_sizes_with_the_training_configs_inputs() -> None:
    config = lb.benchmark_config("production-md", 256, 2, "cpu")
    public = lb.benchmark_config("public", 256, 2, "cpu")
    assert config.model.d_model == public.model.d_model
    assert config.model.n_layers == public.model.n_layers
    options = config.raw["model"]["encoder"]["options"]
    committed = json.loads((lb.ROOT / lb.MD_CONFIG).read_text())
    assert options == committed["model"]["encoder"]["options"]
    assert "opponent_sheet" in options
    small = lb.benchmark_config("tiny-sheet", 16, 1, "cpu")
    assert small.raw["model"]["encoder"]["options"] == options, "the quick check reads the same"
    assert "options" not in public.raw["model"]["encoder"]
    # ``public`` stays without inputs when its sizes come from the training config
    plain = lb.model_block("public", {}, source=lb.MD_CONFIG)
    assert "options" not in plain["encoder"]


def test_an_input_is_changed_in_the_training_config_alone(tmp_path: Path) -> None:
    committed = json.loads((lb.ROOT / lb.MD_CONFIG).read_text())
    (tmp_path / "config/training").mkdir(parents=True)

    def options(changed: dict[str, Any]) -> Any:
        committed["model"]["encoder"]["options"] = changed
        (tmp_path / lb.MD_CONFIG).write_text(json.dumps(committed))
        return lb.model_block("production-md", {}, tmp_path, lb.MD_CONFIG)["encoder"]["options"]

    assert options({"recent_history": True}) == {"recent_history": True}
    with pytest.raises(lb.BenchmarkError, match="names no encoder options"):
        options({})


def test_a_sheet_model_reads_a_synthetic_block_on_every_battle_example() -> None:
    config = lb.benchmark_config("tiny-sheet", 16, 1, "cpu")
    game = GameData.from_table(json.loads((engine_data_path(ACTIVE_FORMAT)).read_text()))
    steps, per_role = lb.synthetic_set(config, game, 1)
    plain, _ = lb.synthetic_set(lb.benchmark_config("tiny", 16, 1, "cpu"), game, 1)
    assert per_role["battle"] > 0
    battle = next(t for t in steps if t.role == "battle").steps[0].query
    unsheeted = next(t for t in plain if t.role == "battle").steps[0].query
    assert battle.mon_num.shape[1] > unsheeted.mon_num.shape[1]  # the sheet columns are there
    examples = lb.with_sheets(game, [json.loads(line) for line in _first_lines(3)])
    assert all(e["opponent_sheet"]["source"]["kind"] == "belief" for e in examples)


def _first_lines(count: int) -> list[str]:
    text, _ = make_stream([(0, "p1")])
    return text.splitlines()[:count]


def test_the_requirements_come_from_the_manifests_without_torch() -> None:
    found = lb.runtime_requirements()
    assert any(r.startswith("safetensors==") for r in found)
    assert any(r.startswith("pydantic==") for r in found)
    assert not any(r.startswith(("torch", "areneon")) for r in found)


def test_head_commit_is_a_sha() -> None:
    assert len(lb.head_commit()) == 40


def test_the_resident_gather_equals_the_collate_it_replaces() -> None:
    steps = small_set()
    queries = [s.query for t in steps if t.role == "battle" for s in t.steps][:5]
    resident = lb.ResidentCollate(steps, torch.device("cpu"))
    got = resident(queries)
    assert got.size == 5
    assert resident.bytes > 0
    want = collate(queries)
    rows = want.token_mask.shape[1]
    assert torch.equal(got.mon_cat[:, :rows], want.mon_cat)
    assert torch.equal(got.token_mask[:, :rows], want.token_mask)
    assert not got.token_mask[:, rows:].any()


def test_the_resident_gather_refuses_strangers_and_mixed_kinds() -> None:
    steps = small_set()
    resident = lb.ResidentCollate(steps, torch.device("cpu"))
    with pytest.raises(lb.BenchmarkError, match="not in the resident set"):
        resident([steps[0].steps[0].query.__class__.__new__(type(steps[0].steps[0].query))])
    preview = next(t.steps[0].query for t in steps if t.role == "preview")
    battle = next(t.steps[0].query for t in steps if t.role == "battle")
    with pytest.raises(lb.BenchmarkError, match="one kind"):
        resident([preview, battle])


def test_the_placement_patches_collate_and_restores_it() -> None:
    steps = small_set()
    original = vars(trainer)["collate"]
    with lb.placement("host", steps, torch.device("cpu")) as host_bytes:
        assert host_bytes is None
        assert vars(trainer)["collate"] is original
    with lb.placement("resident", steps, torch.device("cpu")) as kept:
        assert kept
        assert vars(trainer)["collate"] is not original
    assert vars(trainer)["collate"] is original
    with (
        pytest.raises(lb.BenchmarkError, match="placement"),
        lb.placement("moon", steps, torch.device("cpu")),
    ):
        pass


def test_the_sampler_collects_and_stops_on_a_failing_meter() -> None:
    calls = iter([10, 20])

    def read() -> int:
        return next(calls)

    with lb.UtilisationSampler(read, interval=0.001) as sampler:
        while len(sampler.readings) < 2:
            pass
    assert sampler.readings[:2] == [10, 20]
    assert lb.thin(list(range(1000)), 10) == [i * 100 for i in range(10)]
    assert lb.thin([1, 2], 10) == [1, 2]


def test_no_meter_off_cuda() -> None:
    assert lb.cuda_meter(torch.device("cpu")) is None


def test_a_cuda_meter_is_none_when_nvml_is_unusable(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_device: object) -> int:
        raise RuntimeError("no pynvml")

    monkeypatch.setattr(torch.cuda, "utilization", refuse)
    assert lb.cuda_meter(torch.device("cuda")) is None
    monkeypatch.setattr(torch.cuda, "utilization", lambda _device: 42)
    meter = lb.cuda_meter(torch.device("cuda"))
    assert meter is not None
    assert meter() == 42


def test_the_timing_is_the_median_of_synchronised_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d: log.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d: log.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 77)
    ticks = iter([0.0, 1.0, 1.0, 4.0, 4.0, 6.0])
    report = trainer.TrainReport({"battle": trainer.RoleReport(10, 5, 0.0, 0.0, 0.0, 0.0, 0.0)})
    found = lb.time_iterations(
        lambda: report, torch.device("cuda"), 3, 1, clock=lambda: next(ticks), meter=lambda: 50
    )
    assert found["iteration_seconds"] == [1.0, 3.0, 2.0]
    assert found["median_seconds"] == 2.0
    assert found["samples_per_second"] == 5.0
    assert found["steps_per_second"] == 2.5
    assert found["peak_memory_bytes"] == 77
    assert log[0] == "sync"
    assert log.count("sync") == 1 + 6
    with pytest.raises(lb.BenchmarkError, match="iterations"):
        lb.time_iterations(lambda: report, torch.device("cpu"), 0, 0)


def test_an_out_of_memory_is_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(lb, "time_iterations", boom)
    entry = lb.measure(
        model="tiny", minibatch=16, placement_name="host", epochs=1, device_name="cpu",
        steps=small_set(), game=game(), iterations=1, warmup=0,
    )  # fmt: skip
    assert entry["status"] == "out_of_memory"


def test_the_sweep_runs_the_real_learner_on_cpu_and_the_budget_skips(tmp_path: Path) -> None:
    seen: list[dict[str, object]] = []
    clock_values = iter(range(0, 10_000, 100))
    record = lb.run_sweep(
        commit="c" * 40, device_name="cpu", model="tiny", minibatches=(16, 64),
        decisions=1, epochs=1, iterations=2, warmup=1, budget_seconds=150.0,
        clock=lambda: float(next(clock_values)), progress=seen.append,
    )  # fmt: skip
    statuses = [(r["minibatch_size"], r["placement"], r["status"]) for r in record["results"]]
    assert statuses[0] == (16, "host", "ok")
    assert all(s[2] == "skipped_time_budget" for s in statuses[1:])
    assert len(seen) == 4
    first = record["results"][0]
    assert first["optimiser_steps_per_iteration"] > 0
    assert record["environment"]["commit"] == "c" * 40
    assert record["environment"]["gpu_name"] is None
    assert "what-if" in record["amp"]
    assert first["precision"] == "fp32"
    assert set(first["first_iteration_losses"]) <= {"preview", "battle"}
    assert "first_iteration_loss_minus_fp32" not in first
    json.dumps(record)


def test_the_resident_placement_trains_to_the_same_losses_as_host() -> None:
    reports = {}
    for name in lb.PLACEMENTS:
        record = lb.run_sweep(
            commit="d" * 40, device_name="cpu", model="tiny", minibatches=(16,),
            placements=(name,), decisions=1, epochs=1, iterations=1, warmup=0,
        )  # fmt: skip
        entry = record["results"][0]
        assert entry["status"] == "ok"
        reports[name] = entry["decisions_per_iteration"], entry["optimiser_steps_per_iteration"]
    assert reports["host"] == reports["resident"]


def test_the_bf16_what_if_runs_the_step_under_autocast_and_reports_its_loss_cost() -> None:
    record = lb.run_sweep(
        commit="d" * 40, device_name="cpu", model="tiny", minibatches=(16,),
        placements=("host",), precisions=("fp32", "bf16"), decisions=1, epochs=1,
        iterations=1, warmup=1,
    )  # fmt: skip
    fp32, bf16 = record["results"]
    assert (fp32["precision"], bf16["precision"]) == ("fp32", "bf16")
    assert fp32["status"] == bf16["status"] == "ok"
    assert fp32["decisions_per_iteration"] == bf16["decisions_per_iteration"]
    assert "first_iteration_loss_minus_fp32" not in fp32
    differences = bf16["first_iteration_loss_minus_fp32"]
    assert set(differences) == set(fp32["first_iteration_losses"])
    for role, terms in differences.items():
        for term, difference in terms.items():
            assert difference == (
                bf16["first_iteration_losses"][role][term]
                - fp32["first_iteration_losses"][role][term]
            )
    # like for like: a second fp32 run repeats the first-iteration losses exactly, so a bf16
    # difference is the precision and not run-to-run noise
    again = lb.run_sweep(
        commit="d" * 40, device_name="cpu", model="tiny", minibatches=(16,),
        placements=("host",), decisions=1, epochs=1, iterations=1, warmup=1,
    )["results"][0]  # fmt: skip
    assert again["first_iteration_losses"] == fp32["first_iteration_losses"]
    assert "bf16" in record["amp"]
    json.dumps(record)


def test_bf16_is_unsupported_on_a_gpu_without_native_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[bool] = []

    def supported(*, including_emulation: bool = True) -> bool:
        asked.append(including_emulation)
        return (
            including_emulation  # an emulating GPU (a T4) reports True only when emulation counts
        )

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    cuda = torch.device("cuda")
    assert not lb.precision_supported("bf16", cuda)
    assert asked == [False]
    assert lb.precision_supported("fp32", cuda)
    assert lb.precision_supported("bf16", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: True)
    assert lb.precision_supported("bf16", cuda)
    monkeypatch.setattr(lb, "precision_supported", lambda p, _d: p != "bf16")
    entry = lb.measure(
        model="tiny", minibatch=16, placement_name="host", epochs=1, device_name="cpu",
        precision="bf16", steps=small_set(), game=game(), iterations=1, warmup=0,
    )  # fmt: skip
    assert entry["status"] == "unsupported"
    assert entry["precision"] == "bf16"


def test_the_precision_context_is_autocast_for_bf16_only() -> None:
    cpu = torch.device("cpu")
    with lb.autocast_for("bf16", cpu):
        assert torch.is_autocast_enabled("cpu")
    with lb.autocast_for("fp32", cpu):
        assert not torch.is_autocast_enabled("cpu")
    with pytest.raises(lb.BenchmarkError, match="precision"):
        lb.autocast_for("fp8", cpu)


def test_a_skipped_configuration_names_its_precision() -> None:
    clock_values = iter(range(0, 10_000, 100))
    record = lb.run_sweep(
        commit="c" * 40, device_name="cpu", model="tiny", minibatches=(16,),
        precisions=("fp32", "bf16"), decisions=1, epochs=1, iterations=1, warmup=0,
        budget_seconds=150.0, clock=lambda: float(next(clock_values)),
    )  # fmt: skip
    skipped = [r for r in record["results"] if r["status"] == "skipped_time_budget"]
    assert skipped
    assert all(r["precision"] in lb.PRECISIONS for r in skipped)


def test_the_cli_takes_the_precisions(tmp_path: Path) -> None:
    out = tmp_path / "p.json"
    code = lb.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--minibatches", "16",
         "--precisions", "fp32", "bf16", "--decisions", "1", "--epochs", "1",
         "--iterations", "1", "--warmup", "0"]
    )  # fmt: skip
    assert code == 0
    found = json.loads(out.read_text())["results"]
    assert {(r["placement"], r["precision"]) for r in found} == {
        (p, q) for p in lb.PLACEMENTS for q in lb.PRECISIONS
    }


def test_the_cli_writes_one_json_file(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    code = lb.main(
        ["--out", str(out), "--device", "cpu", "--model", "tiny", "--minibatches", "16",
         "--decisions", "1", "--epochs", "1", "--iterations", "1", "--warmup", "0"]
    )  # fmt: skip
    assert code == 0
    assert json.loads(out.read_text())["results"][0]["status"] == "ok"


def test_the_environment_names_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    class Props:
        name = "A GPU"
        total_memory = 1234

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: Props())
    monkeypatch.setattr(lb, "driver_version", lambda: "570.1")
    facts = lb.environment(torch.device("cuda"), "e" * 40)
    assert (facts["gpu_name"], facts["gpu_memory_bytes"]) == ("A GPU", 1234)
    assert facts["driver_version"] == "570.1"
    assert lb.environment(torch.device("cpu"), "e" * 40)["driver_version"] is None


def test_the_checkout_is_clean_only_when_git_says_it_equals_its_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> None:
        name = ["-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", *name, *args], cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.setattr(lb, "ROOT", tmp_path)
    assert lb.checkout_state() is None, "no repository: unknown, never clean"
    git("init", "-q")
    (tmp_path / "a.py").write_text("1")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    assert lb.checkout_state() == "clean"
    (tmp_path / "b.py").write_text("2")
    assert lb.checkout_state() == "dirty", "a file the commit does not have may be imported"
    (tmp_path / "b.py").unlink()
    (tmp_path / "a.py").write_text("3")
    assert lb.checkout_state() == "dirty"
    git("add", ".")
    assert lb.checkout_state() == "dirty"
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert lb.checkout_state() is None


@pytest.mark.parametrize(
    ("script", "expected"),
    [("echo ' 570.86.15'; echo 570.86.15", "570.86.15"), ("true", None), ("exit 9", None)],
)
def test_the_driver_version_is_nvidia_smi_s_first_line_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str, expected: str | None
) -> None:
    tool = tmp_path / "nvidia-smi"
    tool.write_text(f"#!/bin/sh\n{script}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    assert lb.driver_version() == expected
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert lb.driver_version() is None


NOTEBOOK = lb.ROOT / "notebooks" / "learner-benchmark.ipynb"
REQUIREMENTS = lb.ROOT / "scripts" / "learner_benchmark_requirements.py"


def test_the_requirements_reader_imports_nothing_outside_the_standard_library() -> None:
    probe = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('req', {str(REQUIREMENTS)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['req'] = module\n"
        "spec.loader.exec_module(module)\n"
        "found = module.runtime_requirements()\n"
        "foreign = sorted(n for n in sys.modules if n.split('.')[0] not in sys.stdlib_module_names"
        " and n not in ('req', '__main__') and not n.startswith('_'))\n"
        "assert found and not foreign, foreign\n"
    )
    # -I -S: no site-packages and no user paths, so a third-party import would fail outright.
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe], check=False, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert lb.runtime_requirements() == requirements.runtime_requirements()


def _notebook_imports() -> list[tuple[int, int, str]]:
    """(cell, line, module) of every import in the notebook's code cells, in run order."""
    out: list[tuple[int, int, str]] = []
    for index, cell in enumerate(json.loads(NOTEBOOK.read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.Import):
                out += [(index, node.lineno, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                out += [(index, node.lineno, f"{node.module}.{a.name}") for a in node.names]
    return sorted(out)


def test_the_notebook_imports_the_project_only_after_the_install() -> None:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    installs = [
        (i, n)
        for i, c in enumerate(cells)
        if c["cell_type"] == "code"
        for n, line in enumerate("".join(c["source"]).splitlines(), 1)
        if '"pip", "install"' in line
    ]
    assert len(installs) == 1
    install = installs[0]
    project = ("areneon", "scripts", "tests", "ml")
    for cell, line, module in _notebook_imports():
        if not module.startswith(project) or module.startswith(
            "scripts.learner_benchmark_requirements"
        ):
            continue
        assert (cell, line) > install, f"{module} is imported before the pip install"
    # the heavy module is imported, so the check above is not vacuous
    assert any(m.startswith("scripts.learner_benchmark") for _, _, m in _notebook_imports())


def test_the_notebook_pins_a_full_commit() -> None:
    first = json.loads(NOTEBOOK.read_text())["cells"][0]["source"]
    assert re.search(r'COMMIT = "[0-9a-f]{40}"', "".join(first))


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    root = NOTEBOOK.parent.parent
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def test_the_notebook_pin_is_in_the_history_of_head() -> None:
    source = "".join(json.loads(NOTEBOOK.read_text())["cells"][0]["source"])
    pin = re.search(r'COMMIT = "([0-9a-f]{40})"', source)
    assert pin is not None
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow or no git history: the pin cannot be checked")
    if _git("cat-file", "-e", f"{pin[1]}^{{commit}}").returncode != 0:
        pytest.skip("the pinned commit is not fetched in this checkout")
    assert _git("merge-base", "--is-ancestor", pin[1], "HEAD").returncode == 0, (
        "the pinned commit is not an ancestor of HEAD"
    )


def _pinned_calls(
    notebook: Path, alias: str, module: str
) -> tuple[str, dict[str, set[str]], dict[str, set[str]]]:
    """The pin, the notebook's `alias.f(...)` keywords and the pinned module's parameters."""
    cells = json.loads(notebook.read_text())["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    pin = re.search(r'COMMIT = "([0-9a-f]{40})"', source)
    assert pin is not None
    if (
        _git("rev-parse", "--is-shallow-repository").stdout.strip() == "true"
        or _git("cat-file", "-e", f"{pin[1]}^{{commit}}").returncode != 0
    ):
        pytest.skip("the pinned commit is not fetched in this checkout")
    shown = _git("show", f"{pin[1]}:{module}")
    assert shown.returncode == 0, f"the pinned commit has no {module}"
    defined = {
        f.name: {a.arg for a in [*f.args.args, *f.args.kwonlyargs]}
        for f in ast.walk(ast.parse(shown.stdout))
        if isinstance(f, ast.FunctionDef)
    }
    called: dict[str, set[str]] = {}
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == alias
        ):
            called.setdefault(node.func.attr, set()).update(
                k.arg for k in node.keywords if k.arg is not None
            )
    return pin[1], called, defined


@pytest.mark.parametrize(
    ("name", "alias", "module"),
    [
        ("learner-benchmark", "lb", "scripts/learner_benchmark.py"),
        ("inference-benchmark", "ib", "scripts/inference_benchmark.py"),
    ],
)
def test_the_pinned_commit_has_every_function_and_keyword_the_notebook_calls(
    name: str, alias: str, module: str
) -> None:
    pin, called, defined = _pinned_calls(lb.ROOT / "notebooks" / f"{name}.ipynb", alias, module)
    assert called, f"the notebook calls nothing through {alias}"
    for function, keywords in called.items():
        assert function in defined, f"{function} is not defined at the pinned commit {pin}"
        assert keywords <= defined[function], (
            f"{function} at {pin} takes none of {sorted(keywords - defined[function])}"
        )
