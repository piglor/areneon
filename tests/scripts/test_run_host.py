"""scripts/run_host.py and scripts/setup-run-host.sh: every refusal, and the install in order, on stand-ins."""

# ruff: noqa: E501
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import replace
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from typing import Any

import pytest

from scripts import native_module_release, native_profile
from scripts import run_host as rh

ROOT = Path(__file__).resolve().parents[2]
NEEDS: dict[str, Any] = json.loads((ROOT / rh.REQUIREMENTS).read_text())
CARD = rh.Gpu("Card", (8, 9), 23034)
GOOD = rh.Machine((2, 35), 12, 24000, 120_000, (), (CARD,), (13, 0))
PLAN = rh.Plan(generations=20, games=2304, runs=1, gpu=True)
SHA = "c" * 40


def codes(machine: rh.Machine, plan: rh.Plan = PLAN) -> list[str]:
    return [r.code for r in rh.machine_refusals(machine, NEEDS, plan, (13, 0))]


# ---- the machine rules ----


def test_a_machine_that_meets_every_rule_is_accepted() -> None:
    assert codes(GOOD) == []


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"glibc": (2, 31)}, "glibc_old"),
        ({"missing_tools": ("make",)}, "tool_missing"),
        ({"vcpus": 11}, "vcpus_low"),
        ({"ram_mib": 20479}, "ram_low"),
        ({"disk_free_mib": 90_000}, "disk_low"),
        ({"gpus": ()}, "gpu_missing"),
        ({"driver_cuda": None}, "gpu_missing"),
        ({"driver_cuda": (12, 8)}, "driver_old"),
        ({"gpus": (rh.Gpu("Small", (8, 9), 8192),)}, "gpu_memory_low"),
    ],
)
def test_each_broken_rule_has_its_own_code(change: dict[str, Any], code: str) -> None:
    assert codes(replace(GOOD, **change)) == [code]


def test_all_broken_rules_are_listed_together() -> None:
    assert codes(replace(GOOD, vcpus=1, ram_mib=1, gpus=())) == [
        "vcpus_low",
        "ram_low",
        "gpu_missing",
    ]


def test_the_needs_grow_with_the_plan() -> None:
    assert rh.needed_disk_mib(NEEDS, PLAN) == 30720 + 20 * 2304 * 1_100_000 * 3 // 2 // rh.MIB
    assert codes(GOOD, replace(PLAN, runs=2)) == [
        "vcpus_low",
        "ram_low",
        "disk_low",
        "gpu_memory_low",
    ]


def test_a_pruned_run_needs_the_disk_of_the_generations_that_stay_whole() -> None:
    game, spare, small = (
        NEEDS[name]
        for name in ("generation_bytes_per_game", "unpruned_generations", "pruned_generation_mib")
    )
    long = replace(PLAN, generations=435)
    pruned = replace(long, prune_keep=3)
    whole = (3 + spare) * 2304 * game // rh.MIB
    need = rh.needed_disk_mib(NEEDS, pruned)
    assert abs(need - (30720 + (whole + (435 - 3 - spare) * small) * 3 // 2)) <= 2
    # A Colab L4 machine: the whole run does not fit there, the pruned one does.
    colab = replace(GOOD, disk_free_mib=235 * 1024)
    assert codes(colab, long) == ["disk_low"]
    assert codes(colab, pruned) == []
    # A run that ends before anything is pruned needs what it needed before.
    short = replace(PLAN, generations=3 + spare)
    assert rh.needed_disk_mib(NEEDS, replace(short, prune_keep=3)) == rh.needed_disk_mib(
        NEEDS, short
    )


def test_a_host_without_a_gpu_is_held_to_the_smaller_profile() -> None:
    plan = rh.Plan(1, 64, 1, gpu=False)
    small = replace(GOOD, vcpus=4, ram_mib=15_000, disk_free_mib=40_000, gpus=(), driver_cuda=None)
    assert codes(small, plan) == []
    assert codes(replace(small, vcpus=2), plan) == ["vcpus_low"]


# ---- reading the machine ----


def smi(header: str, rows: str = "NVIDIA L4, 8.9, 23034\n") -> rh.Run:
    return lambda argv: rows if len(argv) > 1 else header


@pytest.mark.parametrize(
    "header", ["CUDA Version: 13.0", "KMD Version: 610.88  CUDA UMD Version: 13.0"]
)
def test_the_gpu_and_both_spellings_of_the_drivers_cuda_version_are_read(header: str) -> None:
    assert rh.read_gpus(smi(header)) == ((rh.Gpu("NVIDIA L4", (8, 9), 23034),), (13, 0))


def test_no_working_driver_reads_as_no_gpu() -> None:
    def absent(argv: Sequence[str]) -> str:
        raise FileNotFoundError(argv[0])

    assert rh.read_gpus(absent) == ((), None)
    assert rh.read_gpus(smi("nothing", "No devices were found\n")) == ((), None)


def test_a_containers_own_share_is_what_counts(tmp_path: Path) -> None:
    proc, group = tmp_path / "proc", tmp_path / "cgroup"
    proc.mkdir()
    group.mkdir()
    (proc / "meminfo").write_text("MemTotal:       33554432 kB\n")
    none = tmp_path / "none"
    free = rh.read_machine(
        tmp_path, ["no-such-tool", "sh"], run=smi("CUDA Version: 13.0"), proc=proc, cgroup=none
    )
    assert free.ram_mib == 32768
    assert free.missing_tools == ("no-such-tool",)
    assert free.disk_free_mib > 0
    (group / "cpu.max").write_text("100000 100000\n")
    (group / "memory.max").write_text(f"{1 << 30}\n")
    held = rh.read_machine(tmp_path, [], run=smi("CUDA Version: 13.0"), proc=proc, cgroup=group)
    assert (held.vcpus, held.ram_mib) == (1, 1024)


def test_cgroup_limits_of_both_versions(tmp_path: Path) -> None:
    assert rh.cgroup_limits(tmp_path) == (None, None)
    (tmp_path / "cpu.max").write_text("max 100000\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert rh.cgroup_limits(tmp_path) == (None, None)
    old = tmp_path / "v1"
    (old / "cpu").mkdir(parents=True)
    (old / "memory").mkdir()
    (old / "cpu/cpu.cfs_quota_us").write_text("800000\n")
    (old / "cpu/cpu.cfs_period_us").write_text("100000\n")
    (old / "memory/memory.limit_in_bytes").write_text(f"{2 << 30}\n")
    assert rh.cgroup_limits(old) == (8, 2048)


# ---- the environments ----


@pytest.mark.parametrize(
    ("capability", "works"),
    [
        ((8, 6), True),
        ((8, 9), True),
        ((8, 5), False),
        ((12, 0), True),
        ((7, 0), False),
        ((13, 0), False),
    ],
)
def test_a_card_runs_code_of_its_major_version_and_no_newer_minor(
    capability: tuple[int, int], works: bool
) -> None:
    assert rh.runs_on(["sm_75", "sm_86", "sm_120", "gfx90a"], capability) is works


SHIPPED = {
    "torch": "2.14.1+cpu",
    "cuda": None,
    "packages": ["torch"],
    "arches": [],
    "device": None,
    "sum": None,
}
ON_GPU = {
    "torch": "2.14.1+cu130",
    "cuda": "13.0",
    "packages": ["torch", "nvidia-cublas"],
    "arches": ["sm_86"],
    "device": [8, 9],
    "sum": rh.PROBE_SUM,
}


def test_the_shipped_environment_may_hold_nothing_of_cuda() -> None:
    assert rh.shipped_refusals(SHIPPED) == []
    for change in ({"cuda": "13.0"}, {"packages": ["torch", "nvidia-cublas"]}):
        assert [r.code for r in rh.shipped_refusals(SHIPPED | change)] == ["cuda_in_shipped"]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"torch": "2.14.1+cu128"}, "gpu_torch_mismatch"),
        ({"device": None}, "cuda_unavailable"),
        ({"device": [7, 5]}, "gpu_architecture"),
        ({"sum": None}, "gpu_wrong_result"),
        ({"sum": 1}, "gpu_wrong_result"),
    ],
)
def test_the_gpu_environment_is_the_locked_one_and_works(change: dict[str, Any], code: str) -> None:
    assert rh.gpu_refusals(ON_GPU, "2.14.1+cu130") == []
    assert [r.code for r in rh.gpu_refusals(ON_GPU | change, "2.14.1+cu130")] == [code]


def test_the_probe_runs_in_this_environment_and_its_sum_is_right() -> None:
    n = range(8)
    assert sum((i * 8 + k) * (k * 8 + j) for i in n for j in n for k in n) == rh.PROBE_SUM
    facts = json.loads(native_profile.shell([sys.executable, "-W", "ignore", "-c", rh.PROBE]))
    assert set(facts) == set(ON_GPU)
    assert rh.shipped_refusals(facts) == []


def test_the_cuda_version_comes_from_the_gpu_lock(tmp_path: Path) -> None:
    version, cuda = rh.locked_cuda(ROOT)
    assert version.endswith(f"+cu{cuda[0]}{cuda[1]}")
    (tmp_path / rh.GPU_ENV).mkdir(parents=True)
    (tmp_path / rh.GPU_ENV / "uv.lock").write_text(
        '[[package]]\nname = "torch"\nversion = "2.14.1+cpu"\n'
    )
    with pytest.raises(rh.Refused, match="gpu_lock_not_cuda"):
        rh.locked_cuda(tmp_path)


# ---- a whole setup on a stand-in checkout ----

FORK = "f" * 40
SHOWDOWN = "a" * 40
LEDGER = "0123456789ab"
HEADER = {
    "admission_hash": LEDGER + "0" * 52,
    "backend": {"backend_commit": FORK, "backend_format": 1},
    "showdown_commit": SHOWDOWN,
    "tier": "full",
}
NATIVE_FILES = {
    "module": "ninjask/python/ninjask/_core.abi3.so",
    "probe": "ninjask/target/release/ninjask-probe",
    "extension": "loop-py/python/areneon_loop_py.abi3.so",
    "worker": "loop-py/bin/areneon-wave-worker",
    "ledger": "native-ledger.jsonl",
}


PROBE_LEDGER = "config/backends/x.native-probe.admission.aaaaaaaa-ffffffff.jsonl"


class Host:
    """A checkout, download sites and an install that only writes what the real one would."""

    def __init__(self, tmp: Path) -> None:
        self.root = tmp / "host"
        self.steps: list[str] = []
        self.pauses: list[float] = []
        self.shipped: dict[str, Any] = dict(SHIPPED)
        self.gpu: dict[str, Any] = dict(ON_GPU)
        self.built_for = SHOWDOWN
        self.skip: set[str] = set()
        self.machine = GOOD
        node = self._node(tmp / "node")
        self._write(rh.REQUIREMENTS, json.dumps(NEEDS | {"node_sha256": node}))
        self._write("uv.lock", '[[package]]\nname = "torch"\n')
        self._write(
            f"{rh.GPU_ENV}/uv.lock", '[[package]]\nname = "torch"\nversion = "2.14.1+cu130"\n'
        )
        self._write(
            f"config/backends/x.native-battle.routing.y-{LEDGER}.jsonl",
            json.dumps({"header": HEADER}) + "\n",
        )
        self.probe_ledger = self.root / PROBE_LEDGER
        self._write(PROBE_LEDGER, json.dumps({"header": HEADER}) + "\n")
        self._write(
            "packages/showdown-bridge/src/ninjask-pin.ts",
            f'export const PINNED_NINJASK_COMMIT = "{FORK}";\n',
        )
        tag = native_module_release.tag_of(SHA)
        name, manifest = native_module_release.asset_names(SHA)
        self.manifest = tmp / "releases" / tag / manifest
        self.manifest.parent.mkdir(parents=True)
        value = {
            "files": {},
            "fork_commit": FORK,
            "format": native_module_release.FORMAT,
            "monorepo_commit": SHA,
            "tarball": name,
            "tarball_bytes": 1,
            "tarball_sha256": "0" * 64,
        }
        self.manifest.write_text(json.dumps(value))
        self.seams = rh.Seams(
            machine=lambda root, tools: self.machine,
            run=self.run,
            step=self.step,
            releases=(tmp / "releases").as_uri(),
            node_site=(tmp / "node").as_uri(),
            sleep=self.pauses.append,
        )

    def _write(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    @staticmethod
    def _node(site: Path) -> str:
        name = f"node-v{NEEDS['node_version']}-linux-x64"
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:xz") as tar:
            info = tarfile.TarInfo(f"{name}/bin/node")
            info.size = 4
            tar.addfile(info, io.BytesIO(b"node"))
        folder = site / f"v{NEEDS['node_version']}"
        folder.mkdir(parents=True)
        (folder / f"{name}.tar.xz").write_bytes(data.getvalue())
        return hashlib.sha256(data.getvalue()).hexdigest()

    def step(self, step: native_profile.Step) -> str:
        self.steps.append(step.name)
        if step.name == "the battle ledger":
            for name, path in NATIVE_FILES.items():
                if name not in self.skip:
                    self._write(f".tmp/{path}", name)
        return ""

    def run(self, argv: Sequence[str]) -> str:
        if argv[0] == "git":
            return f"{SHA}\n"
        if argv[0] == "env":
            return f"{self.built_for}\n"
        if argv[-1] == "--version":
            return "v24.11.0\n"
        return json.dumps(self.gpu if rh.GPU_ENV in argv[0] else self.shipped)

    def main(self, *extra: str) -> int:
        args = ["--generations", "20", "--games", "2304", *(extra or ("--ledger", LEDGER))]
        return rh.main(args, root=self.root, seams=self.seams)


def failure(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "x", Message(), None)


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return Host(tmp_path)


def test_a_setup_installs_from_the_locks_then_the_assets_and_reports_hashes(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.main() == 0
    assert host.steps == [
        "the shipped Python environment (uv.lock)",
        "pnpm (package.json)",
        "node packages",
        "the pinned Showdown build",
        "the GPU Python environment (ml/gpu-env/uv.lock)",
        "the native module, extension and worker",
        "the battle ledger",
    ]
    facts = json.loads(capsys.readouterr().out)
    assert facts == json.loads((host.root / rh.STATE / "installed.json").read_text())
    assert facts["commit"] == SHA
    assert facts["gpu_torch"] == "2.14.1+cu130"
    assert facts["native"]["ledger_tier"] == "full"
    assert facts["native"]["files"] == {
        f".tmp/{path}": hashlib.sha256(name.encode()).hexdigest()
        for name, path in NATIVE_FILES.items()
    } | {PROBE_LEDGER: hashlib.sha256(host.probe_ledger.read_bytes()).hexdigest()}
    host.steps.clear()
    assert host.main() == 0  # a second run on the same checkout is fine
    assert len(host.steps) == 7


def test_a_host_without_gpu_or_native_engine_installs_neither(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.main("--without-gpu", "--without-native") == 0
    assert len(host.steps) == 4
    facts = json.loads(capsys.readouterr().out)
    assert facts["native"] is None
    assert "gpu_torch" not in facts


def test_check_only_installs_nothing(host: Host) -> None:
    assert host.main("--ledger", LEDGER, "--check-only") == 0
    assert host.steps == []


def refusal(host: Host, capsys: pytest.CaptureFixture[str]) -> str:
    assert host.main() == 1
    return capsys.readouterr().err


def test_a_broken_machine_rule_or_root_lock_stops_before_any_install(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.machine = replace(GOOD, vcpus=2)
    (host.root / "uv.lock").write_text('[[package]]\nname = "nvidia-cublas"\n')
    err = refusal(host, capsys)
    assert "run-host: vcpus_low: vCPUs: this machine has 2, the plan needs 12\n" in err
    assert "run-host: cuda_in_root_lock: " in err
    assert host.steps == []


def test_a_commit_without_a_published_module_stops_before_any_install(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.manifest.unlink()
    assert "module_release_missing" in refusal(host, capsys)
    assert (host.steps, host.pauses) == ([], [])


@pytest.mark.parametrize("error", [403, 429, 503, IncompleteRead(b"x"), ConnectionResetError()])
def test_a_site_that_fails_for_a_moment_is_asked_again(
    host: Host, monkeypatch: pytest.MonkeyPatch, error: Any
) -> None:
    left = [error, error]
    urlopen = urllib.request.urlopen

    def flaky(url: str, timeout: float) -> Any:
        if left:
            error = left.pop()
            raise failure(url, error) if isinstance(error, int) else error
        return urlopen(url, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert host.main() == 0
    assert host.pauses == [rh.PAUSE_S] * 2


@pytest.mark.parametrize("code", [404, 410])
def test_a_release_that_is_not_there_is_refused_at_once(
    host: Host, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    def gone(url: str, timeout: float) -> Any:
        raise failure(url, code)

    monkeypatch.setattr(urllib.request, "urlopen", gone)
    assert "module_release_missing" in refusal(host, capsys)
    assert host.pauses == []


@pytest.mark.parametrize("error", [TimeoutError(), 403, IncompleteRead(b"x")])
@pytest.mark.parametrize("args", [(), ("--ready", "--ledger", LEDGER)])
def test_a_site_that_stays_away_does_not_read_as_a_missing_release(
    host: Host,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: Any,
    error: Any,
) -> None:
    def away(url: str, timeout: float) -> Any:
        if args and "native-battle-ledger" not in url:
            return io.BytesIO(host.manifest.read_bytes())
        raise failure(url, error) if isinstance(error, int) else error

    monkeypatch.setattr(urllib.request, "urlopen", away)
    assert host.main(*args) == 1
    said = capsys.readouterr().err
    assert "release_unreachable" in said
    assert "release_missing" not in said
    assert (host.steps, host.pauses) == ([], [rh.PAUSE_S] * (rh.TRIES - 1))


def test_an_install_command_that_fails_once_is_given_again(host: Host) -> None:
    failed: list[str] = []

    def flaky(step: native_profile.Step) -> str:
        if step.name not in failed:
            failed.append(step.name)
            raise subprocess.CalledProcessError(1, ["x"])
        return host.step(step)

    host.seams = replace(host.seams, step=flaky)
    assert host.main() == 0
    assert host.steps == failed
    assert host.pauses == [rh.PAUSE_S] * len(failed)


def test_a_release_of_another_commit_is_refused(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.manifest.write_text(host.manifest.read_text().replace(SHA, "d" * 40))
    assert "refused: the manifest is of another commit" in refusal(host, capsys)


def test_a_ledger_of_another_engine_or_an_unknown_one_is_refused(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    (host.root / "packages/showdown-bridge/src/ninjask-pin.ts").write_text(
        f'PINNED_NINJASK_COMMIT = "{"e" * 40}"'
    )
    assert "ledger_other_engine" in refusal(host, capsys)
    assert host.main("--ledger", "f" * 12) == 1
    assert "expected one committed routing form" in capsys.readouterr().err


def test_the_probe_ledger_is_the_one_of_the_engine_pair(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    other = HEADER | {"showdown_commit": "b" * 40}
    host.probe_ledger.write_text(json.dumps({"header": other}) + "\n")
    assert "probe_ledger_other" in refusal(host, capsys)
    host.probe_ledger.unlink()
    assert "probe_ledger_missing" in refusal(host, capsys)
    assert host.steps == []


def test_ready_checks_the_commit_and_not_the_machine(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.machine = replace(GOOD, vcpus=1, gpus=())
    words = ["--ready", "--ledger", LEDGER]
    assert rh.main(words, root=host.root, seams=host.seams) == 1
    assert "ledger_release_missing" in capsys.readouterr().err
    folder = host.manifest.parent.parent / f"native-battle-ledger-{LEDGER}"
    folder.mkdir()
    (folder / f"x.native-battle.admission-{LEDGER}.jsonl.gz").touch()
    assert rh.main(words, root=host.root, seams=host.seams) == 0
    facts, block = capsys.readouterr().out.split("\nThe trial's first block:\n")
    assert json.loads(facts)["ready"] is True
    commit = json.loads(facts)["commit"]
    assert block.count(f"--commit {commit} ") == 2
    assert block.count(f"--ledger {LEDGER}") == 2
    assert f"/{commit}/scripts/setup-run-host.sh\n" in block
    assert "<" not in block
    assert subprocess.run(["bash", "-n", "-c", block], check=False).returncode == 0
    host.manifest.unlink()
    assert rh.main(words, root=host.root, seams=host.seams) == 1
    assert "module_release_missing" in capsys.readouterr().err
    assert host.steps == []


@pytest.mark.parametrize("args", [["--ready", "--without-native"], ["--ledger", LEDGER]])
def test_ready_needs_a_ledger_and_a_setup_needs_its_plan(args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        rh.main(args)
    assert caught.value.code == 2


def test_a_changed_node_download_is_refused(host: Host, capsys: pytest.CaptureFixture[str]) -> None:
    path = host.root / rh.REQUIREMENTS
    path.write_text(path.read_text().replace('"node_sha256": "', '"node_sha256": "0'))
    assert "hash_mismatch" in refusal(host, capsys)
    assert host.steps == []


def test_an_interrupted_node_unpack_is_done_again(host: Host) -> None:
    broken = host.root / rh.STATE / f"node-v{NEEDS['node_version']}-linux-x64"
    (broken / "lib").mkdir(parents=True)
    assert host.main() == 0
    assert (broken / "bin/node").read_text() == "node"
    assert not (broken / "lib").exists()
    left = [p.name for p in (host.root / rh.STATE).iterdir()]
    assert sorted(left)[:2] == ["installed.json", native_module_release.asset_names(SHA)[1]]
    assert len(left) == 3


def test_a_failed_rerun_leaves_no_record_of_the_earlier_setup(host: Host) -> None:
    record = host.root / rh.STATE / rh.INSTALLED
    assert host.main() == 0
    host.machine = replace(GOOD, vcpus=1)
    assert host.main("--ledger", LEDGER, "--check-only") == 1
    assert record.exists()  # a check changes nothing
    assert host.main() == 1
    assert not record.exists()


def test_mixed_environments_are_refused_after_the_install(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.shipped["cuda"] = "13.0"
    host.gpu["torch"] = "2.14.1+cpu"
    err = refusal(host, capsys)
    assert "cuda_in_shipped" in err
    assert "gpu_torch_mismatch" in err
    assert not (host.root / rh.STATE / "installed.json").exists()


def test_an_incomplete_or_mismatched_native_install_is_refused(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.skip = {"worker"}
    assert "native_incomplete: the installed release has no worker" in refusal(host, capsys)
    host.skip = set()
    host.built_for = "b" * 40
    assert "showdown_mismatch" in refusal(host, capsys)


@pytest.mark.parametrize(
    "error", [subprocess.CalledProcessError(3, ["pnpm", "install"]), PermissionError("x")]
)
def test_a_failing_install_command_is_a_refusal(
    host: Host, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    def fail(step: native_profile.Step) -> str:
        raise error

    host.seams = replace(host.seams, step=fail)
    assert "install_failed" in refusal(host, capsys)


@pytest.mark.parametrize(
    "args",
    [
        ["--without-gpu", "--ledger", LEDGER],
        ["--ledger", LEDGER, "--runs", "0"],
        [],
        ["--ledger", LEDGER, "--token", "x"],
    ],
)
def test_a_bad_command_line_is_a_usage_error(args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        rh.main(["--generations", "1", "--games", "4", *args])
    assert caught.value.code == 2


# ---- the shell part ----

SCRIPT = ROOT / "scripts/setup-run-host.sh"


def git(cwd: Path, *args: str) -> str:
    ident = [
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "protocol.file.allow=always",
    ]
    done = subprocess.run(
        ["git", *ident, *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def with_driver(folder: Path, cuda: str, label: str = "CUDA Version") -> Path:
    """A directory whose `nvidia-smi` prints a header like the real one's."""
    folder.mkdir()
    program = folder / "nvidia-smi"
    program.write_text(f"#!/bin/sh\necho '| Driver Version: 1.2   {label}: {cuda}     |'\n")
    program.chmod(0o755)
    return folder


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str, dict[str, str]]:
    """A repository with a Showdown submodule, a `run_host` that prints its arguments, and a uv that runs python3."""
    engine, repo, site = tmp_path / "engine", tmp_path / "repo", tmp_path / "uv"
    for path in (engine, repo):
        path.mkdir()
        git(path, "init", "-q")
    (engine / "x").write_text("x")
    git(engine, "add", "x")
    git(engine, "commit", "-qm", "x")
    name = "uv-x86_64-unknown-linux-gnu"
    program = b'#!/bin/bash\nshift 5\nexec python3 "$@"\n'
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        info = tarfile.TarInfo(f"{name}/uv")
        info.size, info.mode = len(program), 0o755
        tar.addfile(info, io.BytesIO(program))
    release = site / NEEDS["uv_version"]
    release.mkdir(parents=True)
    (release / f"{name}.tar.gz").write_bytes(data.getvalue())
    text = (ROOT / rh.REQUIREMENTS).read_text()
    text = text.replace(NEEDS["uv_sha256"], hashlib.sha256(data.getvalue()).hexdigest())
    (repo / "config/run-host").mkdir(parents=True)
    (repo / rh.REQUIREMENTS).write_text(text)
    (repo / "scripts").mkdir()
    (repo / "scripts/__init__.py").touch()
    (repo / "scripts/run_host.py").write_text("import sys; print('ran', *sys.argv[1:])\n")
    (repo / ".gitignore").write_text(".tmp/\n__pycache__/\n")
    git(repo, "submodule", "-q", "add", engine.as_uri(), "vendor/pokemon-showdown")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "x")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    env = {
        "RUN_HOST_PAUSE_S": "0",
        "PATH": f"{with_driver(tmp_path / 'good', '13.0')}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUN_HOST_REPO_URL": repo.as_uri(),
        "RUN_HOST_UV_URL": site.as_uri(),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "protocol.file.allow",
        "GIT_CONFIG_VALUE_0": "always",
    }
    return repo, git(repo, "rev-parse", "HEAD"), env


def setup(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SCRIPT), *args], env=env, capture_output=True, text=True, check=False
    )


def test_the_script_checks_out_the_commit_and_hands_over(
    origin: tuple[Path, str, dict[str, str]], tmp_path: Path
) -> None:
    _, commit, env = origin
    host = tmp_path / "new" / "host"
    for _ in range(2):  # the second run reuses the checkout and the uv it has
        done = setup(env, "--commit", commit, "--dir", str(host), "--generations", "2")
        assert (done.returncode, done.stdout) == (0, "ran --generations 2\n"), done.stderr
        env = env | {"RUN_HOST_UV_URL": "file:///nowhere"}
    assert git(host, "rev-parse", "HEAD") == commit
    assert (host / "vendor/pokemon-showdown/x").is_file()


def test_the_script_tries_a_failed_download_again(
    origin: tuple[Path, str, dict[str, str]], tmp_path: Path
) -> None:
    """git and curl fail on their first two downloads each, then work."""
    _, commit, env = origin
    tools = tmp_path / "flaky"
    tools.mkdir()
    for name, words in (("git", "fetch|submodule"), ("curl", "https://|file://")):
        count = tmp_path / f"{name}.count"
        (tools / name).write_text(
            f'#!/bin/bash\nif [[ "$*" =~ {words} && $(wc -l 2>/dev/null <{count} || echo 0) -lt 2 ]]; then\n'
            f'  echo x >>{count}\n  exit 22\nfi\nexec /usr/bin/{name} "$@"\n'
        )
        (tools / name).chmod(0o755)
        count.touch()
    env = env | {"PATH": f"{tools}:{env['PATH']}"}
    done = setup(env, "--commit", commit, "--dir", str(tmp_path / "host"))
    assert (done.returncode, done.stdout) == (0, "ran\n"), done.stderr
    assert done.stderr.count("trying again") == 4


def test_every_command_that_fetches_the_script_tries_again() -> None:
    fetch = "curl -fsSLO --retry 5 --retry-all-errors --retry-delay 10 "
    for name in ("docs/run-host.md", "docs/rented-run.md", ".github/workflows/run-host.yml"):
        lines = [x.strip() for x in (ROOT / name).read_text().splitlines()]
        found = [x for x in lines if x.startswith("curl") and "setup-run-host.sh" in x]
        assert found
        assert all(x.startswith(fetch) for x in found), name
    assert fetch in rh.trial_setup(SHA, LEDGER)


def test_the_script_refuses_a_wrong_commit_directory_or_tree(
    origin: tuple[Path, str, dict[str, str]], tmp_path: Path
) -> None:
    repo, commit, env = origin
    host = tmp_path / "host"
    missing = setup(env, "--commit", "0" * 40, "--dir", str(tmp_path / "other"))
    assert "fetch_failed" in missing.stderr
    assert not list(tmp_path.glob("other*"))  # a retry starts afresh
    assert setup(env, "--commit", commit, "--dir", str(host)).returncode == 0
    (host / ".gitignore").write_text("changed\n")
    assert "tree_dirty" in setup(env, "--commit", commit, "--dir", str(host)).stderr
    git(repo, "commit", "-q", "--allow-empty", "-m", "y")
    moved = setup(env, "--commit", git(repo, "rev-parse", "HEAD"), "--dir", str(host))
    assert "commit_mismatch" in moved.stderr
    (tmp_path / "plain").mkdir()
    assert (
        "directory_in_use"
        in setup(env, "--commit", commit, "--dir", str(tmp_path / "plain")).stderr
    )


@pytest.mark.parametrize(
    ("cuda", "label", "code"),
    [
        ("12.8", "CUDA Version", "driver_old"),
        ("9.9", "CUDA Version", "driver_old"),
        ("N/A", "CUDA Version", "driver_old"),
        ("13.0", "CUDA UMD Version", None),
        ("13.10", "CUDA Version", None),
    ],
)
def test_an_old_driver_is_refused_before_anything_is_downloaded(
    origin: tuple[Path, str, dict[str, str]],
    tmp_path: Path,
    cuda: str,
    label: str,
    code: str | None,
) -> None:
    _, commit, env = origin
    env = env | {"PATH": f"{with_driver(tmp_path / 'driver', cuda, label)}:/usr/bin:/bin"}
    host = tmp_path / "host"
    done = setup(env, "--commit", commit, "--dir", str(host))
    assert (done.returncode, host.exists()) == ((0, True) if code is None else (1, False))
    assert code is None or f"{code}: " in done.stderr


def test_a_machine_without_a_driver_is_refused_unless_it_needs_none(
    origin: tuple[Path, str, dict[str, str]], tmp_path: Path
) -> None:
    _, commit, env = origin
    broken = with_driver(tmp_path / "broken", "13.0")
    (broken / "nvidia-smi").write_text("#!/bin/sh\nexit 9\n")
    env = env | {"PATH": f"{broken}:/usr/bin:/bin"}
    words = ["--commit", commit, "--dir", str(tmp_path / "host")]
    done = setup(env, *words)
    assert (done.returncode, "gpu_missing" in done.stderr) == (1, True)
    assert setup(env, *words, "--without-gpu").returncode == 0


def test_the_script_asks_for_the_cuda_version_of_the_lock() -> None:
    _, cuda = rh.locked_cuda(ROOT)
    assert f"\ncuda_needed={cuda[0]}.{cuda[1]}\n" in SCRIPT.read_text()


@pytest.mark.parametrize("path", ["json.py", "scripts/argparse.py", "tomllib/__init__.py"])
def test_the_script_refuses_python_files_the_commit_does_not_have(
    origin: tuple[Path, str, dict[str, str]], tmp_path: Path, path: str
) -> None:
    _, commit, env = origin
    host = tmp_path / "host"
    assert setup(env, "--commit", commit, "--dir", str(host)).returncode == 0
    (host / "inputs").mkdir()
    (host / "inputs/data.json").write_text("{}")  # other untracked files are the owner's
    assert setup(env, "--commit", commit, "--dir", str(host)).returncode == 0
    (host / path).parent.mkdir(exist_ok=True)
    (host / path).write_text("")
    done = setup(env, "--commit", commit, "--dir", str(host))
    assert (done.returncode, "untracked_code" in done.stderr) == (1, True)


def test_the_script_refuses_a_changed_or_missing_uv(
    origin: tuple[Path, str, dict[str, str]], tmp_path: Path
) -> None:
    _, commit, env = origin
    gone = setup(
        env | {"RUN_HOST_UV_URL": "file:///nowhere"},
        "--commit",
        commit,
        "--dir",
        str(tmp_path / "a"),
    )
    assert "download_failed" in gone.stderr
    archive = next((tmp_path / "uv").rglob("*.tar.gz"))
    archive.write_bytes(b"other")
    changed = setup(env, "--commit", commit, "--dir", str(tmp_path / "b"))
    assert "hash_mismatch" in changed.stderr
    assert (gone.returncode, changed.returncode) == (1, 1)


@pytest.mark.parametrize(
    "args", [[], ["--commit", "main", "--dir", "x"], ["--commit"], ["--commit", SHA], ["--dir"]]
)
def test_the_script_needs_a_full_commit_and_a_directory(args: list[str]) -> None:
    done = setup({"PATH": "/usr/bin:/bin"}, *args)
    assert (done.returncode, "usage" in done.stderr) == (2, True)


def test_the_script_and_the_module_need_no_credential_and_no_root() -> None:
    text = SCRIPT.read_text() + (ROOT / "scripts/run_host.py").read_text()
    assert not re.search(
        r"AWS_|GH_TOKEN|GITHUB_TOKEN|sudo\s+\w+ ", text.replace("never uses sudo", "")
    )
