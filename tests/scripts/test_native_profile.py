"""scripts/native_profile.py: the helper of the Colab native profile notebook."""

# ruff: noqa: E501, PLR0913, PLR0917, PT018
from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import re
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]
from areneon_ml.regulation import ENGINE_DATA_FILES, engine_data_path

from scripts import learner_benchmark_requirements as lbr
from scripts import native_profile as np

ROOT = Path(__file__).resolve().parents[2]
SHA = "c" * 40


# ---- standard library only: the notebook imports it before the install ----


def test_the_helper_imports_only_the_standard_library() -> None:
    tree = ast.parse(Path(np.__file__).read_text())
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= set(sys.stdlib_module_names), modules - set(sys.stdlib_module_names)


def test_the_dataset_constants_are_the_ones_the_campaign_workflow_pins() -> None:
    env = yaml.safe_load((ROOT / ".github/workflows/native-campaign.yml").read_text())["env"]
    assert env["DATASET_TAG"] == np.DATASET_TAG
    assert env["DATASET_TARBALL_SHA256"] == np.DATASET_TARBALL_SHA256


# ---- the machine ----


def test_a_runtime_with_fewer_than_eight_vcpus_is_refused() -> None:
    assert np.require_vcpus(8) == 8
    assert np.require_vcpus(12) == 12
    with pytest.raises(np.Refused, match="needs at least 8"):
        np.require_vcpus(4)
    with pytest.raises(np.Refused, match="needs at least 16"):
        np.require_vcpus(12, minimum=16)
    assert np.vcpu_count() >= 1


@pytest.mark.parametrize(
    ("smi", "index"),
    [
        ("CUDA Version: 13.0", "cu130"),
        ("| NVIDIA-SMI 570 Driver Version: 570.1  CUDA Version: 12.8 |", "cu126"),
        ("CUDA Version: 12.9", "cu126"),
        ("| NVIDIA-SMI 610.1  KMD Version: 610.1  CUDA UMD Version: 13.3 |", "cu130"),
        ("CUDA Version: 12.7", "cu126"),
        ("CUDA Version: 12.6", "cu126"),
        ("CUDA Version: 14.2", "cu130"),
    ],
)
def test_the_wheel_index_is_the_newest_the_driver_supports(smi: str, index: str) -> None:
    assert np.cuda_index(smi) == index


def test_no_gpu_or_an_old_driver_is_refused() -> None:
    with pytest.raises(np.Refused, match="no CUDA version"):
        np.cuda_index("NVIDIA-SMI has failed")
    with pytest.raises(np.Refused, match="older than the oldest"):
        np.cuda_index("CUDA Version: 11.8")


def test_shell_returns_stdout_and_names_the_failing_command() -> None:
    assert np.shell([sys.executable, "-c", "print('hi')"]).strip() == "hi"
    assert (
        np.shell(
            [sys.executable, "-c", "import os;print(os.environ['X_Y'])"], env={"X_Y": "7"}
        ).strip()
        == "7"
    )
    with pytest.raises(np.Refused, match=r"failed \(3\): boom"):
        np.shell([sys.executable, "-c", "import sys;sys.stderr.write('boom');sys.exit(3)"])


def test_the_machine_facts_name_the_gpu_driver_cores_and_memory() -> None:
    answers = {
        "nvidia-smi": "NVIDIA L4, 570.172.08, 23034 MiB\n",
        "py": "2.14.1+cu128 12.8 True\n",
        "node": "v24.1.0\n",
    }
    facts = np.machine_facts(
        lambda argv: answers[argv[0]],
        meminfo="MemTotal:       53000000 kB\nMemFree: 1 kB\n",
        vcpus=12,
        gpu_python="py",
    )
    assert facts == {
        "gpu": "NVIDIA L4",
        "gpu_memory": "23034 MiB",
        "driver": "570.172.08",
        "vcpus": 12,
        "ram_gib": 50.5,
        "torch": "2.14.1+cu128",
        "torch_cuda": "12.8",
        "cuda_available": True,
        "node": "v24.1.0",
    }
    assert np.meminfo_gib("nothing") == 0.0


# ---- setting a runtime up ----

SHASUMS = (
    "a" * 64
    + "  node-v24.0.0-linux-x64.tar.xz\n"
    + "b" * 64
    + "  node-v24.3.1-linux-x64.tar.xz\n"
    + "d" * 64
    + "  node-v24.3.1-darwin-arm64.tar.xz\n"
)


def test_the_node_release_is_read_from_the_published_list() -> None:
    assert np.node_release(SHASUMS, "24") == ("node-v24.0.0-linux-x64.tar.xz", "a" * 64)
    assert np.node_release(SHASUMS, "24", "darwin-arm64")[0] == "node-v24.3.1-darwin-arm64.tar.xz"
    with pytest.raises(np.Refused, match="no Node 22 release"):
        np.node_release(SHASUMS, "22")
    with pytest.raises(np.Refused, match="is a number"):
        np.node_release(SHASUMS, "x")


def make_node_site(tmp: Path, *, tamper: bool = False) -> tuple[str, bytes]:
    archive = b"node archive bytes"
    name = "node-v24.1.0-linux-x64.tar.xz"
    digest = hashlib.sha256(archive).hexdigest()
    site = tmp / "site" / "latest-v24.x"
    site.mkdir(parents=True)
    (site / "SHASUMS256.txt").write_text(f"{digest}  {name}\n")
    (site / name).write_bytes(b"other bytes" if tamper else archive)
    return (tmp / "site").as_uri(), archive


def test_node_is_downloaded_checked_and_unpacked(tmp_path: Path) -> None:
    base, _ = make_node_site(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".nvmrc").write_text("24\n")
    ran: list[list[str]] = []

    def record(argv: Sequence[str]) -> str:
        ran.append(list(argv))
        return ""

    bin_dir = np.install_node(root, tmp_path / "node", record, base=base)
    assert bin_dir == tmp_path / "node/node-v24.1.0-linux-x64/bin"
    assert ran[0][:2] == ["tar", "-xJf"]
    assert not (tmp_path / "node/node-v24.1.0-linux-x64.tar.xz").exists()


def test_a_node_archive_that_does_not_match_its_published_hash_is_refused(tmp_path: Path) -> None:
    base, _ = make_node_site(tmp_path, tamper=True)
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".nvmrc").write_text("v24.1.0\n")
    with pytest.raises(np.Refused, match="does not match its published SHA-256"):
        np.install_node(root, tmp_path / "node", lambda argv: "", base=base)


def test_only_https_or_file_urls_are_read_and_within_a_limit(tmp_path: Path) -> None:
    f = tmp_path / "x"
    f.write_bytes(b"12345")
    assert np.read_url(f.as_uri(), 10) == b"12345"
    with pytest.raises(np.Refused, match="larger than its limit"):
        np.read_url(f.as_uri(), 4)
    for bad in ("http://example.invalid/x", "ftp://x/y", "/tmp/x", "https://"):
        with pytest.raises(np.Refused, match="https or file URL"):
            np.read_url(bad, 10)


def test_a_download_that_breaks_off_is_an_error_and_not_a_short_file() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:

        def answer() -> None:
            connection, _ = server.accept()
            with connection:
                connection.recv(1 << 16)
                connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc")

        thread = threading.Thread(target=answer)
        thread.start()
        here = f"http://127.0.0.1:{server.getsockname()[1]}/"
        with pytest.raises(ConnectionError, match="broke off"):
            np.read_url("https://x/y", 100, lambda _: urllib.request.urlopen(here, timeout=30))
        thread.join()


def test_the_torch_pin_is_the_shipped_closures() -> None:
    assert re.fullmatch(r"torch==\d+\.\d+\.\d+", np.torch_requirement(ROOT))


def test_the_torch_pin_must_exist(tmp_path: Path) -> None:
    (tmp_path / "ml").mkdir()
    (tmp_path / "ml/pyproject.toml").write_text("[project]\ndependencies = []\n")
    with pytest.raises(np.Refused, match="no torch version"):
        np.torch_requirement(tmp_path)


def test_the_format_id_and_engine_table_come_from_the_active_regulation() -> None:
    live = json.loads((ROOT / "config/regulation/active.json").read_text())["format_id"]
    assert np.format_id(ROOT) == live
    assert np.engine_data(ROOT) == engine_data_path(live)
    assert np.ENGINE_DATA_FILES == ENGINE_DATA_FILES


def test_a_format_without_an_engine_data_version_is_refused(tmp_path: Path) -> None:
    # The versions come from the script's own checkout.
    (tmp_path / "config/regulation").mkdir(parents=True)
    (tmp_path / np.ACTIVE_REGULATION).write_text('{"format_id": "a"}')
    with pytest.raises(np.Refused, match="names no version"):
        np.engine_data(tmp_path)


def test_a_regulation_record_without_a_format_id_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config/regulation").mkdir(parents=True)
    (tmp_path / np.ACTIVE_REGULATION).write_text('{"format_id": 5}')
    with pytest.raises(np.Refused, match="no usable format id"):
        np.format_id(tmp_path)


def test_the_routing_form_of_the_ledger_is_found_by_its_admission_hash() -> None:
    form = np.ledger_form(ROOT, "c50d7fe32bcd")
    assert form.name.endswith("-c50d7fe32bcd.jsonl")
    with pytest.raises(np.Refused, match="found 0"):
        np.ledger_form(ROOT, "0" * 12)
    with pytest.raises(np.Refused, match="12 hex digits"):
        np.ledger_form(ROOT, "xyz")


def steps(tmp: Path | None = None) -> list[np.Step]:
    return np.setup_steps(
        ROOT,
        repo="piglor/areneon",
        commit=SHA,
        cuda="cu128",
        requirements=["numpy==1.0", "safetensors==2"],
        torch="torch==2.14.1",
        admission12="c50d7fe32bcd",
        node_bin=Path("/opt/node/bin"),
    )


def test_the_setup_commands_run_in_the_order_the_notebook_needs() -> None:
    names = [s.name for s in steps()]
    order = [
        "the package index",
        "system packages",
        "pnpm through corepack",
        "uv",
        "the shipped Python closure (CPU torch: the policy workers)",
        "the GPU interpreter",
        "node packages",
        "the pinned Showdown build",
    ]
    positions = [names.index(n) for n in order]
    assert positions == sorted(positions)
    torch_at = next(i for i, n in enumerate(names) if n.startswith("torch from the cu128 index"))
    assert (
        names.index("the GPU interpreter")
        < torch_at
        < next(i for i, n in enumerate(names) if n.startswith("the project's own packages"))
    )
    # the module comes from the commit's Release, with no token; the ledger after the Showdown build
    module = next(s for s in steps() if s.name.startswith("the native module"))
    assert module.argv[:4] == (
        "python3",
        "-I",
        str(ROOT / "scripts/native_module_release.py"),
        "fetch",
    )
    assert "https://github.com/piglor/areneon/releases/download" in module.argv
    assert SHA in module.argv
    assert names.index(module.name) > names.index("the pinned Showdown build")


def test_every_setup_command_is_a_plain_argument_list_without_secrets() -> None:
    for step in steps():
        assert all(isinstance(a, str) for a in step.argv)
        text = " ".join(step.argv)
        assert "token" not in text.lower()
        assert "gh " not in text
    torch = next(s for s in steps() if s.name.startswith("torch from"))
    assert torch.argv[-2:] == ("--index-url", "https://download.pytorch.org/whl/cu128")
    own = next(s for s in steps() if s.name.startswith("the project's own"))
    assert "--no-deps" in own.argv and "--no-sources" in own.argv
    node = next(s for s in steps() if s.name == "node packages")
    assert node.env["PATH"].startswith("/opt/node/bin:")
    assert node.env["COREPACK_ENABLE_DOWNLOAD_PROMPT"] == "0"


def test_a_commit_must_be_a_full_hash() -> None:
    with pytest.raises(np.Refused, match="40 lowercase hex"):
        np.setup_steps(
            ROOT,
            repo="a/b",
            commit="abc",
            cuda="cu128",
            requirements=[],
            torch="torch==1",
            admission12="c50d7fe32bcd",
            node_bin=Path("/n"),
        )


def test_the_requirements_are_the_learner_notebooks_and_leave_out_torch() -> None:
    found = np.runtime_requirements(ROOT)
    assert found == lbr.runtime_requirements(ROOT)
    assert found and not [r for r in found if r.startswith(("torch", "areneon-"))]


def test_a_step_runs_with_its_own_environment_and_a_failure_stops_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    out = tmp_path / "out.txt"
    step = np.Step(
        "write",
        (sys.executable, "-c", f"import os;open({str(out)!r},'w').write(os.environ['STEP_VAR'])"),
        str(tmp_path),
        {"STEP_VAR": "yes"},
    )
    assert np.run_step(step) == ""
    assert out.read_text() == "yes"
    assert "== write" in capsys.readouterr().out
    with pytest.raises(subprocess.CalledProcessError):
        np.run_step(np.Step("fail", (sys.executable, "-c", "raise SystemExit(4)")))


def test_execute_runs_every_step_in_order() -> None:
    seen: list[str] = []

    def record(step: np.Step) -> str:
        seen.append(step.name)
        return ""

    np.execute(steps(), record)
    assert seen == [s.name for s in steps()]


def dataset_tarball(extra: str | None = None, kind: bytes = tarfile.REGTYPE) -> bytes:
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        d = tarfile.TarInfo("train-md-v1")
        d.type = tarfile.DIRTYPE
        d.mode = 0o755
        tar.addfile(d)
        for name in ["train-md-v1/manifest.json", *([extra] if extra else [])]:
            info = tarfile.TarInfo(name)
            info.type = kind if name == extra else tarfile.REGTYPE
            if info.type == tarfile.REGTYPE:
                info.size = 2
                tar.addfile(info, io.BytesIO(b"{}"))
            else:
                info.linkname = "/etc"
                tar.addfile(info)
    return buf.getvalue()


def serve(tmp: Path, data: bytes) -> tuple[str, Any]:
    base = tmp / "gh" / "o" / "r" / "releases" / "download" / np.DATASET_TAG
    base.mkdir(parents=True)
    (base / np.DATASET_ASSET).write_bytes(data)
    return (tmp / "gh").as_uri(), None


def test_the_dataset_is_checked_by_hash_and_unpacked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = dataset_tarball()
    monkeypatch.setattr(np, "DATASET_TARBALL_SHA256", hashlib.sha256(data).hexdigest())
    base, _ = serve(tmp_path, data)
    out = np.fetch_dataset(tmp_path / "datasets", "o/r", base=base)
    assert (out / "manifest.json").read_text() == "{}"
    assert not (tmp_path / "datasets" / np.DATASET_ASSET).exists()


def test_a_dataset_with_the_wrong_hash_or_a_link_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, _ = serve(tmp_path / "a", dataset_tarball())
    with pytest.raises(np.Refused, match="does not match its pinned SHA-256"):
        np.fetch_dataset(tmp_path / "d1", "o/r", base=base)
    data = dataset_tarball("train-md-v1/link", tarfile.SYMTYPE)
    monkeypatch.setattr(np, "DATASET_TARBALL_SHA256", hashlib.sha256(data).hexdigest())
    base, _ = serve(tmp_path / "b", data)
    with pytest.raises(np.Refused, match="unexpected entry"):
        np.fetch_dataset(tmp_path / "d2", "o/r", base=base)
    assert not (tmp_path / "d2" / np.DATASET_ASSET).exists()


# ---- the run files ----

LEDGER_LINE = json.dumps(
    {
        "header": {
            "admission_hash": "9" * 64,
            "backend": {"backend_format": 1, "backend_commit": "f" * 40},
        }
    }
)


def test_the_backend_entry_comes_from_the_ledger_header() -> None:
    assert np.backend_entry(LEDGER_LINE) == {
        "kind": "battle-native",
        "backend_format": 1,
        "backend_commit": "f" * 40,
        "admission_hash": "9" * 64,
        "routing_format": 2,
        "tier": "full",
    }
    for bad in ("{", "[]", json.dumps({"header": {}})):
        with pytest.raises(np.Refused, match="routing form's first line"):
            np.backend_entry(bad)
    committed = np.ledger_form(ROOT, "c50d7fe32bcd").read_text().splitlines()[0]
    assert np.backend_entry(committed)["admission_hash"].startswith("c50d7fe32bcd")


def base_config() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((ROOT / np.BASE_CONFIG).read_text())
    return loaded


def test_the_config_scales_the_public_training_config_to_the_games_asked() -> None:
    base = base_config()
    backend = np.backend_entry(LEDGER_LINE)
    config = np.build_config(
        base,
        games=2304,
        run_key="colab-run-key-1",
        dataset_path=".tmp/datasets/train-v1",
        dataset_hash="7" * 64,
        backend=backend,
    )
    assert config["generation"]["games"] == 2304
    assert [b["games"] for b in config["generation"]["baseline_games"]] == [576, 576]
    assert config["generation"]["backends"] == [backend]
    assert config["seeds"]["run_key"] == "colab-run-key-1"
    assert config["team_dataset"] == {"path": ".tmp/datasets/train-v1", "dataset_hash": "7" * 64}
    assert base["seeds"]["run_key"] == "CHANGE-ME-PER-RUN", "the base config is not changed"
    assert "backends" not in base["generation"]
    # nothing else differs: no candidate features, no opponent sheet, the same model
    assert {
        k: v for k, v in config.items() if k not in ("generation", "seeds", "team_dataset")
    } == {k: v for k, v in base.items() if k not in ("generation", "seeds", "team_dataset")}


def test_the_config_refuses_odd_games_and_a_bad_run_key() -> None:
    kw: dict[str, Any] = {"dataset_path": "d", "dataset_hash": "7" * 64, "backend": {}}
    with pytest.raises(np.Refused, match="multiple of 4"):
        np.build_config(base_config(), games=2302, run_key="colab-run-key-1", **kw)
    with pytest.raises(np.Refused, match="run key"):
        np.build_config(base_config(), games=2304, run_key="bad key!", **kw)


def base_plan() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((ROOT / np.BASE_PLAN).read_text())
    return loaded


def test_the_plan_keeps_the_repository_plan_and_sets_the_warm_generations() -> None:
    plan = np.window_plan(base_plan(), 2, 2304)
    assert plan["generations"] == {"cold": 1, "warm": 2}
    assert plan["amortised_generations"] == [100]
    assert {k: v for k, v in plan.items() if k not in ("generations",)} == {
        k: v for k, v in base_plan().items() if k not in ("generations",)
    }
    longer = np.window_plan(
        {**base_plan(), "amortised_generations": [2], "planned_run_generations": 2}, 6, 2304
    )
    assert longer["amortised_generations"] == [7] and longer["planned_run_generations"] == 7


def test_the_plan_refuses_too_few_games_or_no_warm_generation() -> None:
    with pytest.raises(np.Refused, match="at least 1280"):
        np.window_plan(base_plan(), 2, 1000)
    with pytest.raises(np.Refused, match="at least one warm"):
        np.window_plan(base_plan(), 0, 2304)


def test_the_service_command_names_the_plans_slots_and_no_checkpoint() -> None:
    plan = base_plan()
    command = np.service_command(ROOT, plan, Path("/x/damage-aware.json"))
    assert command[command.index("--slots") + 1] == str(plan["service_slots"])
    assert command[command.index("--damage-aware-config") + 1] == "/x/damage-aware.json"
    assert not [a for a in command if re.match(r"--(preview|battle)(=|$)", a)]
    assert "areneon_ml.native_play.service" in command
    assert command[0] == "env" and command[1].startswith("PYTHONPATH=")


def test_the_lineage_step_plays_two_generations_with_the_gpu_interpreter() -> None:
    step = np.lineage_step(
        ROOT, Path("/c.json"), Path("/run"), Path("/l.jsonl"), Path("/opt/node/bin"), 2
    )
    assert step.argv[0] == str(ROOT / ".tmp/gpu-venv/bin/python")
    assert step.argv[1:4] == ("-m", "areneon_ml.loop", "run")
    assert step.argv[step.argv.index("--generations") + 1] == "2"
    assert step.argv[step.argv.index("--worker-python") + 1] == str(ROOT / ".venv/bin/python")
    assert step.argv[step.argv.index("--backend-ledger") + 1] == "/l.jsonl"
    assert "--unaudited-experiment" in step.argv
    assert step.env["ARENEON_NINJASK_DATA"].endswith(".tmp/ninjask/data")
    assert "ARENEON_WAVE_SERVICE_COMMAND" not in step.env
    with pytest.raises(np.Refused, match="at least 2"):
        np.lineage_step(ROOT, Path("/c"), Path("/r"), Path("/l"), Path("/n"), 1)


def test_the_processor_model_is_read_from_cpuinfo() -> None:
    assert (
        np.cpu_model("processor: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n")
        == "Intel(R) Xeon(R) CPU @ 2.20GHz"
    )
    assert np.cpu_model("nothing") == ""


def test_the_seat_stub_carries_the_plans_shadow_settings() -> None:
    plan = base_plan()
    stub = np.damage_aware_stub(plan)
    assert stub == {
        "shadow_rate_ppm": plan["seat_shadow"]["rate_ppm"],
        "shadow_seed": format(plan["seat_shadow"]["seed"], "x"),
    }


def test_the_session_environment_names_the_module_and_the_variants_own_variables() -> None:
    env = np.session_env(ROOT, Path("/opt/node/bin"), ["a", "b"], {"ARENEON_X": "1"})
    assert env["ARENEON_X"] == "1"
    assert env["PATH"].startswith("/opt/node/bin:")
    assert env["ARENEON_NINJASK_PYTHON"] == str(ROOT / ".venv/bin/python")
    assert env["ARENEON_NINJASK_DATA"].endswith(".tmp/ninjask/data")
    assert env["ARENEON_NINJASK_PYTHONPATH"].endswith(".tmp/ninjask/python")
    assert json.loads(env["ARENEON_WAVE_SERVICE_COMMAND"]) == ["a", "b"]


# ---- variants and the schedule ----


def test_variants_are_environment_sets_the_harness_does_not_own() -> None:
    assert np.parse_variants({"A": {}, "B": {"ARENEON_FLAG": "1", "RUST_LOG": "off"}}) == {
        "A": {},
        "B": {"ARENEON_FLAG": "1", "RUST_LOG": "off"},
    }
    for bad in (
        {"PATH": "x"},
        {"NODE_OPTIONS": "x"},
        {"ARENEON_NATIVE_AUDIT": "off"},
        {"ARENEON_NINJASK_DATA": "x"},
        {"lower": "1"},
        {"A-B": "1"},
    ):
        with pytest.raises(np.Refused, match="not one a variant may set"):
            np.parse_variants({"A": bad})
    not_strings: Any = {"A": {"X": 1}}
    with pytest.raises(np.Refused, match="is a string"):
        np.parse_variants(not_strings)
    with pytest.raises(np.Refused, match="is a string"):
        np.parse_variants({"A": {"X": "a\0b"}})
    with pytest.raises(np.Refused, match="at least one variant"):
        np.parse_variants({})
    with pytest.raises(np.Refused, match="capital letter"):
        np.parse_variants({"a": {}})


def test_the_schedule_interleaves_the_variants_and_runs_the_profile_runs_last() -> None:
    arms = {"native-wave": 2, "showdown": 4}
    runs = np.schedule(["A", "B"], arms, repeats=2, profile=True)
    assert [r.run_id for r in runs] == [
        "nat-A-r1",
        "sd-A-r1",
        "nat-B-r1",
        "nat-A-r2",
        "sd-A-r2",
        "nat-B-r2",
        "nat-A-p",
        "sd-A-p",
        "nat-B-p",
    ]
    assert [r.profile for r in runs] == [False] * 6 + [True] * 3
    assert {(r.arm, r.setting) for r in runs} == {("native-wave", 2), ("showdown", 4)}
    every = np.schedule(["A", "B"], arms, repeats=1, profile=False, baseline_variants=["A", "B"])
    assert [r.run_id for r in every] == ["nat-A-r1", "sd-A-r1", "nat-B-r1", "sd-B-r1"]
    assert len({r.run_id for r in runs}) == len(runs)


def test_the_schedule_refuses_what_it_cannot_run() -> None:
    with pytest.raises(np.Refused, match="repeats"):
        np.schedule(["A"], {"native-wave": 2}, repeats=0, profile=False)
    with pytest.raises(np.Refused, match="native-wave and showdown"):
        np.schedule(["A"], {"x": 2}, repeats=1, profile=False)
    with pytest.raises(np.Refused, match="native-wave and showdown"):
        np.schedule(["A"], {}, repeats=1, profile=False)
    with pytest.raises(np.Refused, match="not one of the variants"):
        np.schedule(["A"], {"native-wave": 2}, repeats=1, profile=False, baseline_variants=["Z"])


# ---- /proc ----


@pytest.mark.parametrize(
    ("argv", "role"),
    [
        (["/x/bin/areneon-wave-worker", "--x"], "wave_worker"),
        (["py", "-m", "areneon_ml.native_play.service", "--slots", "1"], "wave_service"),
        (["py", "battle_server.py"], "native_server"),
        (["py", "-m", "areneon_ml.worker"], "policy_worker"),
        (["py", "-m", "areneon_ml.loop.native_standing", "--serve"], "standing"),
        (["py", "-m", "areneon_ml.native_play.wave_host"], "wave_host"),
        (["/t/ninjask-probe", "--dex"], "native_probe"),
        (["node", "packages/team-dataset/scripts/play-generation.ts", "--session"], "driver"),
        (["node", "packages/team-dataset/scripts/mc-generations.ts"], "launcher"),
        (["/usr/bin/make", "x"], "make"),
        ([], "cat"),
        ([], ""),
    ],
)
def test_the_role_comes_from_the_command_line(argv: list[str], role: str) -> None:
    comm = "cat" if role == "cat" else ""
    assert np.classify(argv, comm) == (role if role else "process")


def test_a_stat_line_is_parsed_after_the_last_parenthesis() -> None:
    line = "42 (we (ird) name) S 7 42 42 0 -1 4194560 100 0 0 0 30 12 5 6 20 0 1 0 100 1000 100"
    assert np.parse_stat(line) == ("we (ird) name", 7, 42, 42)
    assert np.parse_stat("garbage") is None
    assert np.parse_stat("1 (x) S 1 2") is None


class Proc:
    """A fake /proc: add(pid, ppid, session, ticks, argv)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def add(
        self, pid: int, ppid: int, session: int, ticks: int, argv: list[str], comm: str = "p"
    ) -> None:
        d = self.root / str(pid)
        d.mkdir(exist_ok=True)
        (d / "stat").write_text(
            f"{pid} ({comm}) S {ppid} {session} {session} 0 -1 0 0 0 0 0 {ticks} 0 0 0 20 0 1 0 1 1 1\n"
        )
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")


def test_the_sampler_follows_the_launchers_tree_and_its_detached_session(tmp_path: Path) -> None:
    proc = Proc(tmp_path)
    (tmp_path / "self").mkdir()  # not a pid
    now = [0.0]
    sampler = np.Sampler(100, proc_root=tmp_path, clock=lambda: now[0], ticks_per_second=100)
    proc.add(100, 1, 100, 10, ["node", "mc-generations.ts"])
    proc.add(
        200, 100, 200, 20, ["node", "play-generation.ts", "--session"]
    )  # detached: its own session
    proc.add(300, 200, 200, 30, ["py", "-m", "areneon_ml.worker"])
    proc.add(400, 1, 200, 40, ["/b/areneon-wave-worker"])  # reparented, still of the session
    proc.add(500, 1, 500, 999, ["unrelated"])  # not of the run
    proc.add(600, 100, 600, 5, [])  # a forked child that has not exec'ed: no command line yet
    assert sampler.sample_once() == 5
    assert sampler.roles == {
        100: "launcher",
        200: "driver",
        300: "policy_worker",
        400: "wave_worker",
        600: "p",
    }
    now[0] = 1.0
    proc.add(300, 200, 200, 130, ["py", "-m", "areneon_ml.worker"])
    proc.add(600, 100, 600, 6, ["py", "-m", "areneon_ml.native_play.wave_host"])
    sampler.sample_once()
    assert sampler.series[300] == [(0.0, 30), (1.0, 130)]
    assert sampler.roles[600] == "wave_host"
    assert 500 not in sampler.series
    assert np.Sampler(7, proc_root=tmp_path / "gone").sample_once() == 0
    assert (
        np.Sampler(7, proc_root=tmp_path, ticks_per_second=100).sample_once() == 0
    )  # the root is not running


def test_the_sampler_thread_samples_until_it_is_stopped(tmp_path: Path) -> None:
    Proc(tmp_path).add(100, 1, 100, 10, ["node", "x"])
    sampler = np.Sampler(100, proc_root=tmp_path, interval=0.01, ticks_per_second=100)
    sampler.start()
    for _ in range(200):
        if len(sampler.series.get(100, [])) >= 2:
            break
        time.sleep(0.01)
    sampler.stop()
    assert len(sampler.series[100]) >= 2


def test_cpu_is_interpolated_between_samples_and_held_after_a_processs_last() -> None:
    series = [(1.0, 100), (3.0, 300)]
    assert np.cpu_at(series, 0.5) == 0
    assert np.cpu_at(series, 2.0) == 200
    assert np.cpu_at(series, 9.0) == 300
    assert np.cpu_at([], 1.0) == 0
    assert np.cpu_at([(1.0, 5), (1.0, 9)], 1.0) == 5


def sampler_with(series: dict[int, list[tuple[float, int]]], roles: dict[int, str]) -> np.Sampler:
    s = np.Sampler(1, proc_root=Path("/nonexistent"), ticks_per_second=100)
    s.series, s.roles = series, roles
    return s


def test_generation_boundaries_start_at_the_play_drivers_first_sample() -> None:
    s = sampler_with(
        {1: [(0.0, 0)], 2: [(2.0, 0)], 3: [(1.0, 0)]},
        {1: "launcher", 2: "driver", 3: "policy_worker"},
    )
    assert np.generation_bounds(s, [1000, 2500]) == [2.0, 3.0, 5.5]
    no_driver = sampler_with({1: [(4.0, 0)], 2: [(3.0, 0)]}, {1: "launcher", 2: "x"})
    assert np.generation_bounds(no_driver, [500]) == [3.0, 3.5]
    assert np.generation_bounds(sampler_with({}, {}), [1]) == []


def test_role_cpu_is_each_generations_share_of_each_roles_processes() -> None:
    s = sampler_with(
        {
            2: [(0.0, 0), (2.0, 200), (4.0, 200)],
            3: [(1.0, 0), (3.0, 100)],
            4: [(0.0, 0), (4.0, 0)],
        },
        {2: "driver", 3: "wave_worker", 4: "idle"},
    )
    out = np.role_cpu(s, [0.0, 2.0, 4.0])
    assert out == [{"driver": 2000, "wave_worker": 500}, {"wave_worker": 500}]


# ---- the Node profile ----


def profile_of(nodes: list[tuple[str, str, int]], samples: list[tuple[int, int]]) -> dict[str, Any]:
    """nodes: (function, url, line); samples: (node id, microseconds before the sample)."""
    return {
        "nodes": [
            {"id": i + 1, "callFrame": {"functionName": f, "url": u, "lineNumber": n}}
            for i, (f, u, n) in enumerate(nodes)
        ],
        "samples": [s for s, _ in samples],
        "timeDeltas": [d for _, d in samples],
    }


@pytest.mark.parametrize(
    ("function", "url", "bucket"),
    [
        ("(idle)", "", "idle"),
        ("(garbage collector)", "", "gc"),
        ("(program)", "", "program"),
        ("jcs", "file:///r/packages/showdown-bridge/src/jcs.ts", "canonical_json"),
        ("createHash", "node:crypto", "hashing"),
        ("stringify", "", "json"),
        ("JSON.parse", "", "json"),
        (
            "run",
            "file:///r/packages/team-dataset/src/throughput/generation-launcher.ts",
            "launcher_harness",
        ),
        ("step", "file:///r/vendor/pokemon-showdown/dist/sim/battle.js", "showdown_engine"),
        ("decode", "file:///r/packages/showdown-bridge/src/request.ts", "showdown_bridge"),
        ("read", "file:///r/packages/public-state/src/reader.ts", "public_state"),
        ("play", "file:///r/packages/team-dataset/src/play.ts", "team_dataset"),
        ("x", "file:///r/packages/other/src/x.ts", "other_packages"),
        ("y", "file:///r/node_modules/lib/y.js", "node_modules"),
        ("z", "node:internal/streams", "node_internal"),
        ("w", "", "native_builtin"),
        ("v", "file:///elsewhere/v.js", "other"),
    ],
)
def test_a_function_goes_to_one_subsystem_bucket(function: str, url: str, bucket: str) -> None:
    assert np.bucket_of(function, url) == bucket


def test_a_profile_is_bucketed_in_ms_and_its_heaviest_functions_listed() -> None:
    profile = profile_of(
        [
            ("(root)", "", 0),
            ("(idle)", "", 0),
            ("step", "file:///r/vendor/pokemon-showdown/dist/sim/battle.js", 9),
            ("jcs", "file:///r/packages/showdown-bridge/src/jcs.ts", 1),
        ],
        [(1, 0), (3, 4000), (3, 6000), (4, 2000), (2, 90000), (4, 0)],
    )
    out = np.bucket_profile(profile, top=2)
    # a sample is weighed by the time to the next one: node 3 gets 6000 + 2000, node 4 gets 90000, node 1 gets 4000
    assert out["buckets_ms"] == {"canonical_json": 90, "program": 4, "showdown_engine": 8}
    assert list(out["top_ms"]) == ["jcs jcs.ts:2", "step battle.js:10"]
    assert out["top_ms"] == {"jcs jcs.ts:2": 90, "step battle.js:10": 8}


def test_profiles_of_several_processes_are_added_and_the_idle_time_is_not_active() -> None:
    a = {"buckets_ms": {"idle": 50, "hashing": 10}, "top_ms": {"f x.ts:1": 10}}
    b = {"buckets_ms": {"hashing": 5, "gc": 1}, "top_ms": {"f x.ts:1": 5, "g y.ts:2": 1}}
    merged = np.merge_profiles([a, b])
    assert merged == {
        "buckets_ms": {"gc": 1, "hashing": 15, "idle": 50},
        "top_ms": {"f x.ts:1": 15, "g y.ts:2": 1},
        "active_ms": 16,
        "processes": 2,
    }


def test_the_profile_directory_is_read_and_a_broken_file_is_skipped(tmp_path: Path) -> None:
    good = profile_of(
        [("(root)", "", 0), ("f", "file:///r/packages/team-dataset/src/a.ts", 0)],
        [(1, 0), (2, 1000), (2, 1000)],
    )
    (tmp_path / "CPU.1.cpuprofile").write_text(json.dumps(good))
    (tmp_path / "CPU.2.cpuprofile").write_text("{")
    (tmp_path / "CPU.3.cpuprofile").write_text(
        json.dumps({"nodes": [{"id": 1, "callFrame": {}}], "samples": [9, 9], "timeDeltas": [0, 1]})
    )
    (tmp_path / "other.txt").write_text("x")
    loaded = np.load_profiles(tmp_path)
    assert loaded is not None
    assert loaded["processes"] == 1
    assert loaded["buckets_ms"] == {"program": 1, "team_dataset": 1}
    assert np.load_profiles(tmp_path / "empty") is None


# ---- one run ----


class FakeProcess:
    def __init__(self, pid: int, returncode: int, out: str = "") -> None:
        self.pid, self.returncode, self.out = pid, returncode, out

    def communicate(self) -> tuple[str, None]:
        return self.out, None


class FakeSampler:
    def __init__(self, pid: int) -> None:
        self.started = self.stopped = False
        self.series = {2: [(0.0, 0), (3.0, 300)]}
        self.roles = {2: "driver"}
        self.hz = 100

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


def context(tmp: Path) -> np.Context:
    return np.Context(
        root=ROOT,
        out=tmp / "out",
        config=tmp / "config.json",
        plan=tmp / "plan.json",
        run_dir=tmp / "run",
        ledger=tmp / "ledger.jsonl",
        node_bin=Path("/opt/node/bin"),
        env={"ARENEON_BASE": "1"},
        checkpoint_a=1,
        checkpoint_b=2,
    )


RECORD = {
    "run_id": "nat-A-r1",
    "generations": [
        {
            "games": 10,
            "native_games": 9,
            "decisions": 100,
            "cpu_ms": 4000,
            "wall_ms": 1000,
            "shadow_games": 1,
            "shadow_diffs": 0,
            "audit_stride": 13,
            "audit_checked": 5,
            "audit_eligible": 50,
        },
        {
            "games": 10,
            "native_games": 9,
            "decisions": 200,
            "cpu_ms": 2000,
            "wall_ms": 2000,
            "shadow_games": 1,
            "shadow_diffs": 0,
            "audit_stride": 13,
            "audit_checked": 5,
            "audit_eligible": 50,
        },
    ],
    "teardown": {"cpu_ms": 50, "wall_ms": 5},
}


def test_the_launcher_command_is_the_windows_with_the_shared_machine_flag(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    native = np.launcher_argv(ctx, np.RunSpec("nat-A-r1", "native-wave", 2, "A", 1, False))
    assert native[:2] == ["node", "packages/team-dataset/scripts/mc-generations.ts"]
    for flag, value in [
        ("--arm", "native-wave"),
        ("--setting", "2"),
        ("--run-id", "nat-A-r1"),
        ("--checkpoint-a", "1"),
        ("--checkpoint-b", "2"),
        ("--backend-ledger", str(ctx.ledger)),
        ("--plan", str(ctx.plan)),
    ]:
        assert native[native.index(flag) + 1] == value
    assert "--shared-machine" in native
    baseline = np.launcher_argv(ctx, np.RunSpec("sd-A-r1", "showdown", 4, "A", 1, False))
    assert "--backend-ledger" not in baseline


def test_a_run_is_sampled_by_role_and_its_record_read(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.out / "nat-A-r1").mkdir(parents=True)
    (ctx.out / "nat-A-r1" / "generation-run.json").write_text(json.dumps(RECORD))
    calls: list[dict[str, Any]] = []

    def spawn(argv: list[str], **kw: Any) -> FakeProcess:
        calls.append({"argv": argv, **kw})
        return FakeProcess(7, 0)

    samplers: list[FakeSampler] = []

    def factory(pid: int) -> FakeSampler:
        samplers.append(FakeSampler(pid))
        return samplers[-1]

    result = np.run_one(
        ctx,
        np.RunSpec("nat-A-r1", "native-wave", 2, "A", 1, False),
        {"A": {"ARENEON_VARIANT": "a"}},
        spawn=spawn,
        sampler_factory=factory,
    )
    assert calls[0]["env"]["ARENEON_VARIANT"] == "a" and calls[0]["env"]["ARENEON_BASE"] == "1"
    assert "NODE_OPTIONS" not in calls[0]["env"]
    assert samplers[0].started and samplers[0].stopped
    assert result["record"] == RECORD
    # generation 1 starts at the driver's first sample (0 s) and lasts 1 s, generation 2 the next 2 s
    assert result["roles"] == [{"driver": 1000}, {"driver": 2000}]
    assert "void" not in result


def test_a_profile_run_makes_the_node_processes_write_cpu_profiles(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.out / "nat-A-p").mkdir(parents=True)
    (ctx.out / "nat-A-p" / "generation-run.json").write_text(json.dumps(RECORD))
    seen: dict[str, Any] = {}

    def spawn(argv: list[str], **kw: Any) -> FakeProcess:
        seen.update(kw)
        profile = Path(kw["env"]["NODE_OPTIONS"].split("--cpu-prof-dir=")[1])
        (profile / "CPU.1.cpuprofile").write_text(
            json.dumps(
                profile_of(
                    [("(root)", "", 0), ("f", "file:///r/packages/team-dataset/src/a.ts", 0)],
                    [(1, 0), (2, 3000), (2, 1000)],
                )
            )
        )
        return FakeProcess(7, 0)

    result = np.run_one(
        ctx,
        np.RunSpec("nat-A-p", "native-wave", 2, "A", 1, True),
        {"A": {}},
        spawn=spawn,
        sampler_factory=FakeSampler,
    )
    assert seen["env"]["NODE_OPTIONS"].startswith("--cpu-prof --cpu-prof-dir=")
    assert result["profile"]["buckets_ms"] == {"program": 3, "team_dataset": 1}


def test_a_void_or_failed_run_carries_its_reason_and_the_output_tail(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.out / "nat-A-r1").mkdir(parents=True)
    (ctx.out / "nat-A-r1" / "generation-void.json").write_text(
        json.dumps({"run_id": "nat-A-r1", "reason": "not idle"})
    )
    spec = np.RunSpec("nat-A-r1", "native-wave", 2, "A", 1, False)
    result = np.run_one(
        ctx,
        spec,
        {"A": {}},
        spawn=lambda *a, **k: FakeProcess(7, 1, "x" * 400),
        sampler_factory=FakeSampler,
    )
    assert result["void"] == "not idle"
    assert result["tail"] == "x" * 300
    other = np.RunSpec("sd-A-r1", "showdown", 4, "A", 1, False)
    result = np.run_one(
        ctx,
        other,
        {"A": {}},
        spawn=lambda *a, **k: FakeProcess(7, 2, ""),
        sampler_factory=FakeSampler,
    )
    assert result["void"] == "the launcher gave no record"


def test_a_run_id_with_a_path_in_it_is_refused(tmp_path: Path) -> None:
    with pytest.raises(np.Refused, match="run id"):
        np.run_one(
            context(tmp_path),
            np.RunSpec("../x", "showdown", 4, "A", 1, False),
            {"A": {}},
            spawn=lambda *a, **k: FakeProcess(1, 0),
        )


def test_a_sampler_that_lost_a_generations_boundaries_gives_no_roles(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    (ctx.out / "nat-A-r1").mkdir(parents=True)
    (ctx.out / "nat-A-r1" / "generation-run.json").write_text(json.dumps(RECORD))

    class Blind(FakeSampler):
        def __init__(self, pid: int) -> None:
            super().__init__(pid)
            self.series, self.roles = {}, {}

    result = np.run_one(
        ctx,
        np.RunSpec("nat-A-r1", "native-wave", 2, "A", 1, False),
        {"A": {}},
        spawn=lambda *a, **k: FakeProcess(7, 0),
        sampler_factory=Blind,
    )
    assert result["roles"] == []


# ---- the result ----


def timed(
    spec_id: str,
    arm: str,
    variant: str,
    cpu: list[int],
    decisions: list[int],
    *,
    profile: bool = False,
    roles: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    record = {
        "teardown": {"cpu_ms": 10, "wall_ms": 1},
        "generations": [
            {"games": 4, "decisions": d, "cpu_ms": c, "wall_ms": 100}
            for c, d in zip(cpu, decisions, strict=True)
        ],
    }
    out: dict[str, Any] = {
        "spec": np.RunSpec(spec_id, arm, 2, variant, 1, profile),
        "record": record,
        "roles": roles or [],
    }
    if profile:
        out["profile"] = {
            "buckets_ms": {"hashing": 5},
            "top_ms": {},
            "active_ms": 5,
            "processes": 1,
        }
    return out


def test_the_summary_gives_ms_per_decision_per_arm_the_ratio_and_the_profiles() -> None:
    results: list[dict[str, Any]] = [
        timed(
            "nat-A-r1",
            "native-wave",
            "A",
            [2000, 1000, 1000],
            [100, 100, 100],
            roles=[{"driver": 1000}, {"driver": 500}, {"driver": 900, "wave_worker": 100}],
        ),
        timed("sd-A-r1", "showdown", "A", [5000, 4000, 4000], [100, 100, 100]),
        timed("nat-B-r1", "native-wave", "B", [2000, 500, 500], [100, 100, 100]),
        timed("nat-A-r2", "native-wave", "A", [2000, 1000, 1000], [100, 100, 100]),
        timed("nat-A-p", "native-wave", "A", [2100, 1100, 1100], [100, 100, 100], profile=True),
        {"spec": np.RunSpec("sd-A-p", "showdown", 4, "A", 1, True), "void": "not idle"},
    ]
    machine = {"gpu": "NVIDIA L4", "vcpus": 12}
    out = np.summarise(
        results,
        commit=SHA,
        machine=machine,
        variants={"A": {}, "B": {"ARENEON_X": "1"}},
        plan={"generations": {"warm": 2}, "native_workers": 3},
        games=2304,
    )
    assert out["format"] == "native-profile/1"
    assert out["commit"] == SHA
    assert out["machine"] == machine
    assert out["plan"] == {"games_per_generation": 2304, "cold": 1, "warm": 2, "native_workers": 3}
    assert out["ms_per_decision"] == {
        "native-wave": {
            "A": {"cold_ms_per_decision": 20.0, "warm_ms_per_decision": 10.0, "timed_runs": 2},
            "B": {"cold_ms_per_decision": 20.0, "warm_ms_per_decision": 5.0, "timed_runs": 1},
        },
        "showdown": {
            "A": {"cold_ms_per_decision": 50.0, "warm_ms_per_decision": 40.0, "timed_runs": 1}
        },
    }
    assert out["ratios"] == {
        "native_over_showdown_warm": {"A": 4.0, "B": 8.0},
        "native_warm_speedup_vs_first_variant": {"B": 2.0},
    }
    assert out["driver_profile"] == {
        "native-wave": {
            "A": {"buckets_ms": {"hashing": 5}, "top_ms": {}, "active_ms": 5, "processes": 1}
        }
    }
    assert out["void"] == [{"run": "sd-A-p", "reason": "not idle"}]
    first = out["runs"][0]
    assert first["id"] == "nat-A-r1" and first["teardown_cpu_ms"] == 10
    assert first["generations"][0] == {
        "cpu_ms": 2000,
        "wall_ms": 100,
        "games": 4,
        "decisions": 100,
        "ms_per_decision": 20.0,
        "roles_ms": {"driver": 1000},
        "sampled_permille": 500,
    }
    assert first["generations"][2]["sampled_permille"] == 1000
    # the profile run is listed but never counted in the medians
    assert any(r["id"] == "nat-A-p" and r["profile_run"] for r in out["runs"])
    assert "sd-A-p" not in {r["id"] for r in out["runs"]}


def test_the_summary_without_a_baseline_or_decisions_has_no_ratio() -> None:
    only = [timed("nat-A-r1", "native-wave", "A", [1000, 0], [100, 0])]
    out = np.summarise(
        only,
        commit=SHA,
        machine={},
        variants={"A": {}},
        plan={"generations": {"warm": 1}, "native_workers": 3},
        games=2304,
    )
    assert out["ratios"] == {}
    assert out["ms_per_decision"]["native-wave"]["A"]["warm_ms_per_decision"] == 0.0
    assert out["runs"][0]["generations"][1]["sampled_permille"] == 0
    assert (
        np.summarise(
            [],
            commit=SHA,
            machine={},
            variants={},
            plan={"generations": {"warm": 1}, "native_workers": 0},
            games=1,
        )["ms_per_decision"]
        == {}
    )


def test_the_result_is_one_compact_line() -> None:
    line = np.compact({"b": [1, 2], "a": {"z": 1}})
    assert line == '{"a":{"z":1},"b":[1,2]}'
    assert "\n" not in line


def test_the_weights_and_work_files_are_deleted(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "a.safetensors").write_bytes(b"w")
    work = tmp_path / "work"
    work.mkdir()
    single = tmp_path / "ledger.jsonl"
    single.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(single)
    gone = np.delete_weights([run, work, single, link, tmp_path / "never-there"])
    assert gone == ["run", "work", "ledger.jsonl", "link"]
    assert not run.exists() and not work.exists() and not single.exists() and not link.is_symlink()
