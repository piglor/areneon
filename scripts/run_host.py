"""Check a rented machine and install a training run host in this checkout (standard library only).

`scripts/setup-run-host.sh` starts this as `python -m scripts.run_host` from a checkout at the wanted commit:

  --generations N --games G [--runs K] [--prune-keep N]   what the machine will hold, for the disk, memory and core rules
  --ledger HEX12 | --without-native      the battle ledger (first 12 digits of its hash), or no native engine at all
  --without-gpu                          a host for Showdown-only runs with a CPU learner
  --check-only                           the machine checks alone
  --ready                                before a machine is rented, anywhere: does this commit have all it needs?

Order: every machine rule is checked first and all broken ones are listed together; then the public Release of this
commit's native module is looked up; only then is anything installed, and only what the lockfiles and
`config/run-host/requirements.json` pin. After the install the environments are checked as they are: no CUDA package in
the shipped one, the locked CUDA torch in `ml/gpu-env`, its kernels against the card, and one real calculation on it.
Nothing here reads a credential. Exit codes: 0 done, 1 refused (`run-host: <code>: <rule>`), 2 usage.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPException
from pathlib import Path
from typing import Any

from scripts import native_module_release, native_profile
from scripts.check_cuda_separation import is_cuda_package, lock_violations
from scripts.native_profile import Step

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = "config/run-host/requirements.json"
GPU_ENV = "ml/gpu-env"
#: Games of a generation in the trial (docs/rented-run.md).
TRIAL_GAMES = 2304
STATE = ".tmp/run-host"
INSTALLED = "installed.json"
#: The inference service of a native run, as `areneon_ml/loop/native_service.py` has it: this script cannot import that.
SERVICE_MODULE = "areneon_ml.native_play.service"
MODULE = ".tmp/ninjask"
LEDGER = ".tmp/native-ledger.jsonl"
MIB = 1 << 20
#: Both spellings of `nvidia-smi`'s header: older drivers say `CUDA Version`, newer ones `CUDA UMD Version`.
CUDA_VERSION = re.compile(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)")

Run = Callable[[Sequence[str]], str]


@dataclass(frozen=True)
class Refusal:
    code: str
    rule: str


class Refused(Exception):
    """One or more rules the machine, the commit or the install does not meet."""

    def __init__(self, *refusals: Refusal) -> None:
        super().__init__("; ".join(f"{r.code}: {r.rule}" for r in refusals))
        self.refusals = refusals


def refuse(code: str, rule: str) -> Refused:
    return Refused(Refusal(code, rule))


# ---- downloads ----

#: How often a download is tried, and an install command; the pause between two tries.
TRIES = 5
STEP_TRIES = 3
PAUSE_S = 10.0
Sleep = Callable[[float], None]


def _absent(error: OSError) -> bool:
    """Whether the site answered that the file is not there; any other failure may pass."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (HTTPStatus.NOT_FOUND, HTTPStatus.GONE)
    return isinstance(getattr(error, "reason", error), FileNotFoundError)


def patiently[T](download: Callable[[], T], sleep: Sleep) -> T:
    """The download, tried again while its failure may pass. It fails with an OSError only."""

    def once() -> T:
        try:
            return download()
        except HTTPException as error:
            raise ConnectionError("a download broke off") from error

    for _ in range(TRIES - 1):
        try:
            return once()
        except OSError as error:
            if _absent(error):
                raise
        print("run-host: a download failed, trying again", file=sys.stderr)
        sleep(PAUSE_S)
    return once()


def release_refusal(error: OSError, code: str, rule: str) -> Refused:
    """The refusal `code` when the site says the Release is not there, else that nobody could tell."""
    if _absent(error):
        return refuse(code, rule)
    return refuse("release_unreachable", "the Releases cannot be read now: give the command again")


# ---- the machine ----


@dataclass(frozen=True)
class Gpu:
    name: str
    #: The compute capability, (major, minor).
    capability: tuple[int, int]
    memory_mib: int


@dataclass(frozen=True)
class Machine:
    glibc: tuple[int, int]
    vcpus: int
    ram_mib: int
    disk_free_mib: int
    missing_tools: tuple[str, ...]
    gpus: tuple[Gpu, ...]
    #: The newest CUDA version the driver runs, or None with no working driver.
    driver_cuda: tuple[int, int] | None


@dataclass(frozen=True)
class Plan:
    generations: int
    games: int
    runs: int
    gpu: bool
    #: The newest generations a pruned run keeps whole (the start's option of that name); None: all.
    prune_keep: int | None = None

    @property
    def profile(self) -> str:
        return "gpu" if self.gpu else "cpu"


def _version(text: str) -> tuple[int, int]:
    found = re.match(r"(\d+)\.(\d+)", text)
    return (int(found[1]), int(found[2])) if found else (0, 0)


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def cgroup_limits(root: Path) -> tuple[int | None, int | None]:
    """(cores, MiB) a container may use, from its cgroup (v2, then v1); None where there is no limit.

    A rented container sees the host's cores and memory in /proc, so its own share has to be read here.
    """
    quota = _read(root / "cpu.max").split()
    if not quota:
        quota = [_read(root / f"cpu/cpu.cfs_{n}_us").strip() for n in ("quota", "period")]
    cores = None
    if [q.isdigit() for q in quota] == [True, True] and int(quota[1]) > 0:
        cores = int(quota[0]) // int(quota[1])
    memory = (_read(root / "memory.max") or _read(root / "memory/memory.limit_in_bytes")).strip()
    return cores, int(memory) // MIB if memory.isdigit() else None


def read_gpus(run: Run) -> tuple[tuple[Gpu, ...], tuple[int, int] | None]:
    """The CUDA cards and the driver's CUDA version; nothing when `nvidia-smi` is absent or fails."""
    query = ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total"]
    try:
        rows = run([*query, "--format=csv,noheader,nounits"]).splitlines()
        header = CUDA_VERSION.search(run(["nvidia-smi"]))
    except (OSError, native_profile.Refused):
        return (), None
    found = []
    for row in rows:
        parts = [part.strip() for part in row.rsplit(",", 2)]
        if len(parts) == 3 and parts[2].isdigit():  # noqa: PLR2004 - the three columns asked for
            found.append(Gpu(parts[0], _version(parts[1]), int(parts[2])))
    return tuple(found), (int(header[1]), int(header[2])) if header else None


def read_machine(
    root: Path,
    tools: Sequence[str],
    *,
    run: Run = native_profile.shell,
    proc: Path = Path("/proc"),
    cgroup: Path = Path("/sys/fs/cgroup"),
) -> Machine:
    total = re.search(r"^MemTotal:\s+(\d+) kB", _read(proc / "meminfo"), re.MULTILINE)
    cores, memory = cgroup_limits(cgroup)
    vcpus = native_profile.vcpu_count()
    ram = int(total[1]) // 1024 if total else 0
    gpus, driver = read_gpus(run)
    return Machine(
        glibc=_version(platform.libc_ver()[1]),
        vcpus=vcpus if cores is None else min(vcpus, cores),
        ram_mib=ram if memory is None else min(ram, memory),
        disk_free_mib=shutil.disk_usage(root).free // MIB,
        missing_tools=tuple(t for t in tools if shutil.which(t) is None),
        gpus=gpus,
        driver_cuda=driver,
    )


def needed_disk_mib(needs: Mapping[str, Any], plan: Plan) -> int:
    """The install, plus every generation of every run with its margin. Of a pruned run the newest ones are whole, and those that
    wait to be stored or for a strength check; of the others the networks and records stay."""
    whole = plan.generations
    if plan.prune_keep is not None:
        whole = min(whole, plan.prune_keep + needs["unpruned_generations"])
    small = (plan.generations - whole) * needs["pruned_generation_mib"] * MIB
    data = plan.runs * (whole * plan.games * needs["generation_bytes_per_game"] + small)
    return int(needs["install_disk_mib"] + data * needs["disk_margin_permille"] // 1000 // MIB)


def locked_cuda(root: Path) -> tuple[str, tuple[int, int]]:
    """The torch version of the GPU environment's lock and the CUDA version it is built for."""
    lock = tomllib.loads((root / GPU_ENV / "uv.lock").read_text(encoding="utf-8"))
    version = next((str(p["version"]) for p in lock["package"] if p["name"] == "torch"), "")
    found = re.fullmatch(r"[0-9.]+\+cu(\d+)(\d)", version)
    if found is None:
        raise refuse("gpu_lock_not_cuda", f"{GPU_ENV}/uv.lock does not pin a CUDA build of torch")
    return version, (int(found[1]), int(found[2]))


def machine_refusals(
    machine: Machine, needs: Mapping[str, Any], plan: Plan, cuda: tuple[int, int]
) -> list[Refusal]:
    """Every rule of the requirements the machine breaks."""
    out: list[Refusal] = []

    def least(code: str, what: str, have: int, need: int) -> None:
        if have < need:
            out.append(Refusal(code, f"{what}: this machine has {have}, the plan needs {need}"))

    share = needs["profiles"][plan.profile]
    if machine.glibc < tuple(needs["glibc"]):
        have, need = (".".join(map(str, v)) for v in (machine.glibc, needs["glibc"]))
        out.append(Refusal("glibc_old", f"glibc {have} is older than {need} (Ubuntu 22.04)"))
    if machine.missing_tools:
        out.append(Refusal("tool_missing", f"install first: {', '.join(machine.missing_tools)}"))
    cores = share["vcpus_reserved"] + plan.runs * share["vcpus_per_run"]
    ram = share["ram_mib_reserved"] + plan.runs * share["ram_mib_per_run"]
    least("vcpus_low", "vCPUs", machine.vcpus, cores)
    least("ram_low", "memory in MiB", machine.ram_mib, ram)
    least("disk_low", "free disk in MiB", machine.disk_free_mib, needed_disk_mib(needs, plan))
    if not plan.gpu:
        return out
    if not machine.gpus or machine.driver_cuda is None:
        out.append(
            Refusal(
                "gpu_missing",
                "nvidia-smi shows no CUDA GPU with a working driver (on Google Cloud you install it: docs/run-host.md)",
            )
        )
        return out
    if machine.driver_cuda < cuda:
        have, need = (".".join(map(str, v)) for v in (machine.driver_cuda, cuda))
        rule = f"the driver runs CUDA {have} and the locked torch needs {need}: give the machine back and rent one whose image has a newer driver"
        out.append(Refusal("driver_old", rule))
    memory = plan.runs * share["gpu_mib_per_run"]
    # Every process of a run uses torch's default card, so the first one is what counts.
    least("gpu_memory_low", "memory of the first GPU in MiB", machine.gpus[0].memory_mib, memory)
    return out


# ---- the installed environments ----

#: Printed by each environment's own interpreter: what it is, and for a CUDA one a sum computed on the card.
PROBE = """
import importlib.metadata as m, json, torch
out = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "packages": sorted({str(d.metadata["Name"]) for d in m.distributions()}),
    "arches": torch.cuda.get_arch_list() if torch.version.cuda else [],
    "device": None,
    "sum": None,
}
if torch.version.cuda and torch.cuda.is_available():
    out["device"] = list(torch.cuda.get_device_capability(0))
    try:
        x = torch.arange(64, dtype=torch.float32, device="cuda").reshape(8, 8)
        out["sum"] = int((x @ x).sum().item())
    except RuntimeError:
        pass
print(json.dumps(out))
"""
#: The sum of the entries of the matrix product above, exact in float32.
PROBE_SUM = 529536


def runs_on(arches: Sequence[str], capability: tuple[int, int]) -> bool:
    """Whether a wheel built for `arches` has code for a card: the same major version, and a minor version no newer."""
    for arch in arches:
        found = re.fullmatch(r"sm_(\d+)(\d)", arch)
        if found and int(found[1]) == capability[0] and int(found[2]) <= capability[1]:
            return True
    return False


def shipped_refusals(facts: Mapping[str, Any]) -> list[Refusal]:
    """The shipped environment is CPU torch with no CUDA package beside it."""
    mixed = [p for p in facts["packages"] if is_cuda_package(p)]
    if facts["cuda"] is None and not mixed:
        return []
    return [Refusal("cuda_in_shipped", "the root environment holds a CUDA package or CUDA torch")]


def gpu_refusals(facts: Mapping[str, Any], locked: str) -> list[Refusal]:
    """The GPU environment is the locked CUDA torch, and it works on this machine's card."""
    if facts["torch"] != locked:
        return [Refusal("gpu_torch_mismatch", f"{GPU_ENV} does not hold the locked torch {locked}")]
    if facts["device"] is None:
        return [Refusal("cuda_unavailable", "the locked torch cannot use the GPU")]
    major, minor = facts["device"]
    if not runs_on(facts["arches"], (major, minor)):
        rule = f"the locked torch has no code for compute capability {major}.{minor}"
        return [Refusal("gpu_architecture", rule)]
    if facts["sum"] != PROBE_SUM:
        return [Refusal("gpu_wrong_result", "a small calculation on the GPU failed or was wrong")]
    return []


# ---- the native module and the ledger ----


def check_ledger_form(root: Path, ledger: str) -> tuple[Path, dict[str, Any]]:
    """The committed routing form of the ledger and its header, for this checkout's two engine pins."""
    form = native_profile.ledger_form(root, ledger)
    with form.open(encoding="utf-8") as lines:
        header: dict[str, Any] = json.loads(lines.readline())["header"]
    if header["backend"]["backend_commit"] != native_module_release.pinned_from_checkout(root):
        raise refuse("ledger_other_engine", "the ledger is of another native engine commit")
    return form, header


def check_probe_ledger(root: Path, form: Path, header: Mapping[str, Any]) -> Path:
    """The one committed probe ledger of the battle ledger's engine pair, which prices a run's damage rows."""
    fork, showdown = header["backend"]["backend_commit"], header["showdown_commit"]
    name = f"{form.name.partition('.')[0]}.native-probe.admission.{showdown[:8]}-{fork[:8]}.jsonl"
    path = form.with_name(name)
    try:
        with path.open(encoding="utf-8") as lines:
            found = json.loads(lines.readline())["header"]
    except OSError:
        rule = "this commit holds no probe ledger of the battle ledger's engine commits"
        raise refuse("probe_ledger_missing", rule) from None
    if (found["backend"]["backend_commit"], found["showdown_commit"]) != (fork, showdown):
        raise refuse("probe_ledger_other", "the probe ledger is of other engine commits")
    return path


def check_ledger_release(base: str, form: Path, admission_hash: str, sleep: Sleep) -> None:
    """Refuses when the full battle ledger has no public Release (`native-campaign-ledger-asset.ts` downloads it)."""
    short = admission_hash[:12]
    name = f"{form.name.partition('.')[0]}.native-battle.admission-{short}.jsonl.gz"
    url = f"{base}/native-battle-ledger-{short}/{name}"
    try:
        patiently(lambda: urllib.request.urlopen(url, timeout=60).close(), sleep)
    except OSError as error:
        rule = "the battle ledger has no Release"
        raise release_refusal(error, "ledger_release_missing", rule) from None


def check_release(base: str, commit: str, fork: str, scratch: Path, sleep: Sleep) -> None:
    """Refuses before the long install when this commit has no published native module."""
    name = native_module_release.asset_names(commit)[1]
    url = f"{base}/{native_module_release.tag_of(commit)}/{name}"
    try:
        limit = native_module_release.MAX_MANIFEST_BYTES
        data = patiently(lambda: native_profile.read_url(url, limit), sleep)
    except OSError as error:
        rule = "this commit has no native module Release (docs/colab-native-profile.md says how to publish one)"
        raise release_refusal(error, "module_release_missing", rule) from None
    scratch.mkdir(parents=True, exist_ok=True)
    manifest = scratch / name
    manifest.write_bytes(data)
    native_module_release.read_manifest(manifest, fork, commit)


# ---- the install ----


def install_node(needs: Mapping[str, Any], dest: Path, base: str, sleep: Sleep) -> Path:
    """The pinned Node, checked against its SHA-256; returns its `bin`."""
    name = f"node-v{needs['node_version']}-linux-x64"
    if not (dest / name / "bin/node").exists():
        url = f"{base}/v{needs['node_version']}/{name}.tar.xz"
        data = patiently(lambda: native_profile.read_url(url, 400 * MIB), sleep)
        if hashlib.sha256(data).hexdigest() != needs["node_sha256"]:
            raise refuse("hash_mismatch", "the Node download does not match its pinned SHA-256")
        dest.mkdir(parents=True, exist_ok=True)
        # Unpacked beside its place and moved there whole: an interrupted unpack is never taken for an install.
        with tempfile.TemporaryDirectory(prefix=".node-", dir=dest) as scratch:
            archive = Path(scratch) / f"{name}.tar.xz"
            archive.write_bytes(data)
            native_profile.shell(["tar", "-xJf", str(archive), "-C", scratch])
            shutil.rmtree(dest / name, ignore_errors=True)
            os.replace(Path(scratch) / name, dest / name)
    return dest / name / "bin"


def run_steps(steps: Sequence[Step], run: Callable[[Step], str], sleep: Sleep) -> None:
    """Runs the install. Each command may be given twice, and most download something: one that fails is given again."""
    for step in steps:
        for left in reversed(range(STEP_TRIES)):
            try:
                run(step)
                break
            except subprocess.CalledProcessError:
                if left == 0:
                    raise
            print("run-host: that failed, trying again", file=sys.stderr)
            sleep(PAUSE_S)


def install_steps(
    root: Path, node_bin: Path, plan: Plan, *, commit: str, base: str, form: Path | None
) -> list[Step]:
    """The commands of the install, in order: the lockfiles, then the public assets."""
    here = str(root)
    env = {
        "PATH": f"{node_bin}:{os.environ.get('PATH', '')}",
        "COREPACK_ENABLE_DOWNLOAD_PROMPT": "0",
    }
    steps = [
        Step("the shipped Python environment (uv.lock)", ("uv", "sync", "--locked"), here),
        Step("pnpm (package.json)", ("corepack", "enable"), here, env),
        Step("node packages", ("pnpm", "install", "--frozen-lockfile"), here, env),
        Step("the pinned Showdown build", ("make", "showdown"), here, env),
    ]
    if plan.gpu:
        name = f"the GPU Python environment ({GPU_ENV}/uv.lock)"
        steps.append(Step(name, ("uv", "sync", "--locked"), str(root / GPU_ENV)))
    if form is not None:
        script = str(root / "scripts/native_module_release.py")
        fetch = (sys.executable, "-I", script, "fetch", "--base-url", base)
        where = ("--root", here, "--sha", commit, "--dest", str(root / MODULE), "--mkparent")
        ledger = "packages/team-dataset/scripts/native-campaign-ledger-asset.ts"
        out = ("--form", str(form), "--out", str(root / LEDGER))
        steps += [
            Step("the native module, extension and worker", (*fetch, *where), here),
            Step("the battle ledger", ("node", ledger, "fetch", *out), here, env),
        ]
    return steps


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def native_facts(
    root: Path, header: Mapping[str, Any], probe_ledger: Path, run: Run
) -> dict[str, Any]:
    """The installed native files by hash, once the module and the extension load in the shipped interpreter."""
    module, loop = root / MODULE, root / MODULE / "../loop-py"
    files = {
        "module": module / "python/ninjask/_core.abi3.so",
        "probe": module / "target/release/ninjask-probe",
        "extension": loop / "python/areneon_loop_py.abi3.so",
        "worker": loop / "bin/areneon-wave-worker",
        "ledger": root / LEDGER,
        "probe_ledger": probe_ledger,
    }
    absent = sorted(name for name, path in files.items() if not path.is_file())
    if absent:
        raise refuse("native_incomplete", f"the installed release has no {', '.join(absent)}")
    paths = f"PYTHONPATH={module}/python:{loop}/python"
    load = "import ninjask, areneon_loop_py; print(ninjask.SHOWDOWN_COMMIT)"
    built_for = run(["env", paths, str(root / ".venv/bin/python"), "-c", load]).strip()
    if built_for != header["showdown_commit"]:
        rule = "the native module and the ledger are for different Showdown commits"
        raise refuse("showdown_mismatch", rule)
    return {
        "fork_commit": header["backend"]["backend_commit"],
        "showdown_commit": built_for,
        "ledger_hash": header["admission_hash"],
        "ledger_tier": header["tier"],
        "files": {os.path.relpath(path, root): _sha256(path) for path in files.values()},
    }


@dataclass(frozen=True)
class Seams:
    """What a test replaces: the machine, the commands and the download sites."""

    machine: Callable[[Path, Sequence[str]], Machine] = read_machine
    run: Run = native_profile.shell
    step: Callable[[Step], str] = native_profile.run_step
    releases: str = native_module_release.DEFAULT_BASE
    node_site: str = "https://nodejs.org/dist"
    sleep: Sleep = time.sleep


def check_commit(
    root: Path, commit: str, ledger: str, seams: Seams
) -> tuple[Path, dict[str, Any], Path]:
    """What a native run needs of the commit itself, whatever the machine: its ledgers and its module's Release."""
    form, header = check_ledger_form(root, ledger)
    probe_ledger = check_probe_ledger(root, form, header)
    check_release(
        seams.releases, commit, header["backend"]["backend_commit"], root / STATE, seams.sleep
    )
    return form, header, probe_ledger


def trial_setup(commit: str, ledger: str) -> str:
    """The trial's first commands on the rented machine, whole, to paste as they are."""
    address = "https://raw.githubusercontent.com/piglor/areneon"
    script = "setup-run-host.sh"
    options = f"--commit {commit} --dir ~/areneon --generations 4 --games {TRIAL_GAMES}"
    return "\n".join(
        (
            "SUDO=$(command -v sudo)  # empty in a container, where you are root already",
            "$SUDO apt-get update &&",
            "  $SUDO apt-get install -y ca-certificates git curl make xz-utils",
            f"curl -fsSLO --retry 5 --retry-all-errors --retry-delay 10 {address}/{commit}/scripts/{script}",
            f"bash {script} {options} --ledger {ledger} --check-only &&",
            f"  bash {script} {options} --ledger {ledger}",
        )
    )


def ready(root: Path, ledger: str, seams: Seams) -> dict[str, Any]:
    """The checks of the commit alone, for the day before the renting."""
    commit = seams.run(["git", "-C", str(root), "rev-parse", "HEAD"]).strip()
    form, header, _ = check_commit(root, commit, ledger, seams)
    check_ledger_release(seams.releases, form, header["admission_hash"], seams.sleep)
    return {"ready": True, "commit": commit, "ledger_hash": header["admission_hash"]}


def set_up(
    root: Path, plan: Plan, ledger: str | None, seams: Seams, *, check_only: bool = False
) -> dict[str, Any]:
    """Checks, installs and checks again; returns what was installed."""
    # The record of an earlier setup says nothing about this one: without it, no run starts.
    if not check_only:
        (root / STATE / INSTALLED).unlink(missing_ok=True)
    needs = json.loads((root / REQUIREMENTS).read_text(encoding="utf-8"))
    locked, cuda = locked_cuda(root)
    machine = seams.machine(root, needs["tools"])
    refusals = machine_refusals(machine, needs, plan, cuda)
    if lock_violations((root / "uv.lock").read_text(encoding="utf-8")):
        refusals.append(Refusal("cuda_in_root_lock", "uv.lock holds a CUDA package"))
    if refusals:
        raise Refused(*refusals)
    commit = seams.run(["git", "-C", str(root), "rev-parse", "HEAD"]).strip()
    facts: dict[str, Any] = {
        "commit": commit,
        "vcpus": machine.vcpus,
        "ram_mib": machine.ram_mib,
        "gpus": [gpu.name for gpu in machine.gpus],
    }
    form, header, probe_ledger = (
        (None, None, None) if ledger is None else check_commit(root, commit, ledger, seams)
    )
    if check_only:
        return facts
    node_bin = install_node(needs, root / STATE, seams.node_site, seams.sleep)
    steps = install_steps(root, node_bin, plan, commit=commit, base=seams.releases, form=form)
    run_steps(steps, seams.step, seams.sleep)

    def probe(python: Path) -> dict[str, Any]:
        found: dict[str, Any] = json.loads(seams.run([str(python), "-W", "ignore", "-c", PROBE]))
        return found

    shipped = probe(root / ".venv/bin/python")
    refusals = shipped_refusals(shipped)
    if plan.gpu:
        gpu = probe(root / GPU_ENV / ".venv/bin/python")
        refusals += gpu_refusals(gpu, locked)
        facts["gpu_torch"] = gpu["torch"]
    if refusals:
        raise Refused(*refusals)
    facts |= {
        "node": seams.run([str(node_bin / "node"), "--version"]).strip(),
        "node_bin": str(node_bin),
        "shipped_torch": shipped["torch"],
        "native": None
        if header is None or probe_ledger is None
        else native_facts(root, header, probe_ledger, seams.run),
    }
    (root / STATE / INSTALLED).write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n")
    return facts


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("a whole number from 1")
    return value


def main(
    argv: Sequence[str] | None = None, *, root: Path = ROOT, seams: Seams | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="setup-run-host.sh", allow_abbrev=False)
    parser.add_argument("--generations", type=_positive, help="of each run")
    parser.add_argument("--games", type=_positive, help="of one generation, all kinds")
    parser.add_argument("--runs", type=_positive, default=1, help="runs side by side")
    parser.add_argument(
        "--prune-keep", type=_positive, help="only for a run that is started with this option"
    )
    native = parser.add_mutually_exclusive_group(required=True)
    native.add_argument("--ledger", help="the battle ledger: 12 hex digits of its hash")
    native.add_argument("--without-native", action="store_true", help="no native engine")
    parser.add_argument("--without-gpu", action="store_true", help="a CPU learner, Showdown play")
    parser.add_argument("--check-only", action="store_true", help="check the machine and stop")
    parser.add_argument(
        "--ready", action="store_true", help="check the commit, not the machine, and stop"
    )
    args = parser.parse_args(argv)
    if args.ready and args.ledger is None:
        parser.error("--ready needs --ledger")
    if not args.ready and (args.generations is None or args.games is None):
        parser.error("--generations and --games are required")
    if args.without_gpu and args.ledger is not None:
        parser.error("native play needs a GPU: give --without-native with --without-gpu")
    seams = seams or Seams()
    try:
        if args.ready:
            facts = ready(root, args.ledger, seams)
        else:
            plan = Plan(
                args.generations, args.games, args.runs, not args.without_gpu, args.prune_keep
            )
            facts = set_up(root, plan, args.ledger, seams, check_only=args.check_only)
    except Refused as exc:
        for refusal in exc.refusals:
            print(f"run-host: {refusal.code}: {refusal.rule}", file=sys.stderr)
        return 1
    except (native_profile.Refused, native_module_release.Refused) as exc:
        print(f"run-host: refused: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(
            f"run-host: install_failed: {exc.cmd[0]} exited with {exc.returncode}", file=sys.stderr
        )
        return 1
    except OSError as exc:
        print(f"run-host: install_failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(facts, indent=1, sort_keys=True))
    if args.ready:
        print(f"\nThe trial's first block:\n\n{trial_setup(facts['commit'], args.ledger)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
