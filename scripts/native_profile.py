"""Profile and A/B the native arm on a rented Colab machine (standard library only).

`notebooks/native-profile.ipynb` clones the repository at a pinned commit and imports this module before anything of
the project is installed, so it uses nothing outside the standard library. It holds:

* the machine checks (at least 8 vCPUs, the CUDA wheel index that fits the driver) and the commands that set a Colab
  runtime up (Node, pnpm, uv, the Python closure, the pinned Showdown build, the native module Release, the public
  ledger and the synthetic team dataset);
* the run files (config, window plan, service command, environment) of a window of generations;
* the schedule of runs (the A and B variants interleaved), one launcher call per run, a /proc sampler that reads the
  CPU of every process of the run by role, and the bucketing of a Node CPU profile by subsystem;
* the one compact JSON the notebook prints.

Synthetic data only. Nothing here reads a key or a private path; the weights a run makes are deleted by `delete_weights`.
"""

# ruff: noqa: E501, PLR0913, PLR0917  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import tarfile
import threading
import time
import tomllib
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

MIN_VCPUS = 8
#: Each baseline entry plays a quarter of the self-play games, so the games are a multiple of 4.
PER_ENTRY_DIVISOR = 4
MAX_REPEATS = 9
#: The window alternates two lineage checkpoints, A and B.
MIN_LINEAGE_GENERATIONS = 2
#: Fields of /proc/<pid>/stat after the command name that the CPU times need (through stime).
STAT_FIELDS = 13
FORMAT = "native-profile/1"
#: The CUDA wheel indexes of the PyTorch download site that hold the pinned torch, newest first: (major, minor, index
#: name). The cu128 and cu129 indexes stop before it, so a driver of 12.8 or 12.9 takes cu126, which it also runs.
CUDA_INDEXES = ((13, 0, "cu130"), (12, 6, "cu126"))
#: The synthetic team dataset Release the native campaign reads (its tarball hash is checked before it is read).
DATASET_TAG = "dataset-train-md-v1-4424e6a854a5"
DATASET_TARBALL_SHA256 = "d51d573e701d94f92d570dddc6f266c32960a3083bb4c6e9796f7091b064bc48"
DATASET_HASH = "4424e6a854a5421cef297408cb3cb405250ec186506169787b9415a1e06297d9"
DATASET_ASSET = "train-md-v1.tar.gz"
GITHUB = "https://github.com"
ACTIVE_REGULATION = "config/regulation/active.json"
#: Which engine-data table each format plays with (this script has only the standard library, so
#: it reads the record that ``areneon_ml.regulation`` reads).
ENGINE_DATA_VERSIONS = Path(__file__).resolve().parents[1] / "config/regulation/engine-data.json"
ENGINE_DATA_FILES = {1: "engine-data.json", 2: "engine-data-2.json"}
BASE_CONFIG = "config/training/public-gpu16-window.json"
BASE_PLAN = "config/throughput/mc-window-generations.json"
#: Environment names a variant may not set: the harness sets them itself, or they would break what is measured.
FORBIDDEN_ENV = frozenset(
    {
        "PATH",
        "HOME",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "NODE_OPTIONS",
        "ARENEON_NATIVE_AUDIT",
        "ARENEON_AUDIT_COMMAND",
        "ARENEON_WAVE_SERVICE_COMMAND",
        "ARENEON_WAVE_HOST_COMMAND",
        "ARENEON_NATIVE_THREADS",
        "RAYON_NUM_THREADS",
    }
)
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
RUN_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
ARMS = ("native-wave", "showdown")


class Refused(Exception):
    """A rule the notebook's parameters or machine do not meet; the message names the rule, never a path."""


# ---- the machine ----


def vcpu_count() -> int:
    """The CPUs this process may run on (a container's share, not the host's)."""
    return len(os.sched_getaffinity(0))


def require_vcpus(count: int | None = None, minimum: int = MIN_VCPUS) -> int:
    """Refuses a runtime with fewer than `minimum` vCPUs: the arms need cores beside the GPU work."""
    found = vcpu_count() if count is None else count
    if found < minimum:
        raise Refused(
            f"this runtime has {found} vCPUs and the profile needs at least {minimum}: "
            "pick a high-RAM runtime with more cores (Runtime > Change runtime type)"
        )
    return found


def cuda_index(smi_text: str) -> str:
    """The PyTorch wheel index for the CUDA version `nvidia-smi` reports: the newest not above the driver's."""
    found = re.search(r"CUDA (?:UMD )?Version\s*:\s*(\d+)\.(\d+)", smi_text)
    if found is None:
        raise Refused(
            "nvidia-smi reports no CUDA version: choose a GPU runtime (Runtime > Change runtime type)"
        )
    driver = (int(found[1]), int(found[2]))
    for major, minor, name in CUDA_INDEXES:
        if (major, minor) <= driver:
            return name
    raise Refused(
        f"the driver's CUDA {driver[0]}.{driver[1]} is older than the oldest wheel index this notebook knows"
    )


Runner = Callable[[Sequence[str]], str]


def shell(
    argv: Sequence[str], *, cwd: str | Path | None = None, env: Mapping[str, str] | None = None
) -> str:
    """Runs a command to completion and returns its stdout; a failure raises with the command's own stderr."""
    done = subprocess.run(
        list(argv),
        cwd=cwd,
        env=None if env is None else {**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise Refused(f"{argv[0]} failed ({done.returncode}): {done.stderr.strip()[-400:]}")
    return done.stdout


def meminfo_gib(text: str) -> float:
    found = re.search(r"^MemTotal:\s+(\d+) kB", text, re.MULTILINE)
    return 0.0 if found is None else round(int(found[1]) / (1024 * 1024), 1)


def cpu_model(cpuinfo: str) -> str:
    """The processor's model name from /proc/cpuinfo ("" when it names none)."""
    found = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
    return "" if found is None else found[1].strip()


def machine_facts(run: Runner, *, meminfo: str, vcpus: int, gpu_python: str) -> dict[str, Any]:
    """The GPU, driver, cores and memory the result was measured on."""
    gpu = run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    ).strip()
    name, driver, memory = (
        [part.strip() for part in gpu.splitlines()[0].split(",")] + ["", "", ""]
    )[:3]
    torch_line = run(
        [
            gpu_python,
            "-c",
            "import torch;print(torch.__version__,torch.version.cuda,torch.cuda.is_available())",
        ]
    ).split()
    return {
        "gpu": name,
        "gpu_memory": memory,
        "driver": driver,
        "vcpus": vcpus,
        "ram_gib": meminfo_gib(meminfo),
        "torch": torch_line[0],
        "torch_cuda": torch_line[1],
        "cuda_available": torch_line[2] == "True",
        "node": run(["node", "--version"]).strip(),
    }


# ---- setting a runtime up ----


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]
    cwd: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)


def run_step(step: Step) -> str:
    """Runs one setup step with its output shown as it comes; a failing command stops the notebook."""
    print(f"== {step.name}", flush=True)
    subprocess.run(
        list(step.argv),
        cwd=step.cwd,
        env={**os.environ, **step.env},
        check=True,
    )
    return ""


def runtime_requirements(root: Path) -> list[str]:
    """The pinned third-party requirements of the project's packages, torch and the project's own packages left out."""
    found: list[str] = []
    for manifest in ("ml/pyproject.toml", "packages/schema/python/pyproject.toml"):
        project = tomllib.loads((root / manifest).read_text())["project"]
        found += [d for d in project["dependencies"] if not d.startswith(("torch", "areneon-"))]
    return sorted(found)


def execute(steps: Sequence[Step], run: Callable[[Step], str]) -> None:
    for step in steps:
        run(step)


def node_release(shasums: str, major: str, arch: str = "linux-x64") -> tuple[str, str]:
    """The file name and SHA-256 of the Node release of this major version for this platform in a checksum list."""
    if not re.fullmatch(r"\d{1,3}", major):
        raise Refused("the Node major version is a number")
    pattern = re.compile(
        rf"^([0-9a-f]{{64}})  (node-v{major}\.\d+\.\d+-{re.escape(arch)}\.tar\.xz)$", re.MULTILINE
    )
    found = pattern.search(shasums)
    if found is None:
        raise Refused(f"no Node {major} release for {arch} in the checksum list")
    return found[2], found[1]


def read_url(url: str, limit: int, opener: Callable[[str], Any] | None = None) -> bytes:
    """Reads an https (or file) URL, no more than `limit` bytes."""
    if not re.match(r"(https://[^/]|file:///)", url):
        raise Refused("only an https or file URL is read")
    with (opener or (lambda u: urllib.request.urlopen(u, timeout=120)))(url) as response:
        data: bytes = response.read(limit + 1)
        # http.client gives a body that broke off as it is; what is left of its stated length shows it.
        missing = getattr(response, "length", None)
    if len(data) > limit:
        raise Refused("a download is larger than its limit")
    if missing:
        raise ConnectionError("a download broke off")
    return data


def install_node(
    root: Path, prefix: Path, run: Runner, *, base: str = "https://nodejs.org/dist"
) -> Path:
    """Downloads the newest Node of `.nvmrc`'s major version, checks it against the published SHA-256 list and unpacks it."""
    major = (root / ".nvmrc").read_text().strip().lstrip("v").split(".")[0]
    listing = read_url(f"{base}/latest-v{major}.x/SHASUMS256.txt", 1 << 20).decode("utf-8")
    name, digest = node_release(listing, major)
    archive = read_url(f"{base}/latest-v{major}.x/{name}", 400 << 20)
    if hashlib.sha256(archive).hexdigest() != digest:
        raise Refused("the Node archive does not match its published SHA-256")
    prefix.mkdir(parents=True, exist_ok=True)
    tarball = prefix / name
    tarball.write_bytes(archive)
    run(["tar", "-xJf", str(tarball), "-C", str(prefix)])
    tarball.unlink()
    return prefix / name.removesuffix(".tar.xz") / "bin"


def torch_requirement(root: Path) -> str:
    """The torch pin of the shipped closure (`ml/pyproject.toml`), such as `torch==2.14.1`."""
    text = (root / "ml/pyproject.toml").read_text()
    found = re.search(r'"(torch==[0-9][0-9A-Za-z.+]*)"', text)
    if found is None:
        raise Refused("ml/pyproject.toml pins no torch version")
    return found[1]


def format_id(root: Path) -> str:
    """The live format id, from the active regulation record (never a literal here)."""
    value = json.loads((root / ACTIVE_REGULATION).read_text(encoding="utf-8")).get("format_id")
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9]+", value):
        raise Refused("the active regulation record has no usable format id")
    return value


def engine_data(root: Path) -> Path:
    """The engine-derived table of the live format, in the version the format plays with."""
    record = json.loads(ENGINE_DATA_VERSIONS.read_text(encoding="utf-8"))
    version = record["versions"].get(format_id(root))
    if version not in ENGINE_DATA_FILES:
        raise Refused("the engine-data record names no version for the live format")
    return root / "fixtures/showdown" / format_id(root) / ENGINE_DATA_FILES[version]


def ledger_form(root: Path, admission12: str) -> Path:
    """The committed routing form of the full-tier ledger whose admission hash starts with these 12 digits."""
    if not re.fullmatch(r"[0-9a-f]{12}", admission12):
        raise Refused("the ledger is named by 12 hex digits of its admission hash")
    forms = sorted(
        (root / "config/backends").glob(f"*.native-battle.routing.*-{admission12}.jsonl")
    )
    if len(forms) != 1:
        raise Refused(
            f"expected one committed routing form for ledger {admission12}, found {len(forms)}"
        )
    return forms[0]


def setup_steps(
    root: Path,
    *,
    repo: str,
    commit: str,
    cuda: str,
    requirements: Sequence[str],
    torch: str,
    admission12: str,
    node_bin: Path,
) -> list[Step]:
    """The commands that make a fresh Colab runtime ready, in order. `root` is the clone at the pin."""
    if not HEX40.fullmatch(commit):
        raise Refused("the commit is 40 lowercase hex digits")
    gpu_py = str(root / ".tmp/gpu-venv/bin/python")
    path = f"{node_bin}:{os.environ.get('PATH', '')}"
    node_env = {"PATH": path, "COREPACK_ENABLE_DOWNLOAD_PROMPT": "0"}
    form = ledger_form(root, admission12)
    release_url = f"{GITHUB}/{repo}/releases/download"
    return [
        Step("the package index", ("apt-get", "update", "-qq")),
        Step("system packages", ("apt-get", "install", "-y", "-qq", "make", "xz-utils")),
        Step("pnpm through corepack", ("corepack", "enable"), str(root), node_env),
        Step("uv", ("python3", "-m", "pip", "install", "-q", "uv")),
        Step(
            "the shipped Python closure (CPU torch: the policy workers)",
            ("uv", "sync", "--frozen", "--no-dev", "--all-packages", "--python", "3.12"),
            str(root),
        ),
        Step(
            "the GPU interpreter",
            ("uv", "venv", "--clear", "--python", "3.12", str(root / ".tmp/gpu-venv")),
            str(root),
        ),
        Step(
            f"torch from the {cuda} index (the driver's CUDA)",
            (
                "uv",
                "pip",
                "install",
                "--python",
                gpu_py,
                torch,
                "--index-url",
                f"https://download.pytorch.org/whl/{cuda}",
            ),
            str(root),
        ),
        Step(
            "the project's runtime requirements in the GPU interpreter",
            ("uv", "pip", "install", "--python", gpu_py, *requirements),
            str(root),
        ),
        Step(
            "the project's own packages in the GPU interpreter",
            (
                "uv",
                "pip",
                "install",
                "--python",
                gpu_py,
                "--no-deps",
                "--no-sources",
                "-e",
                str(root / "ml"),
                "-e",
                str(root / "packages/schema/python"),
            ),
            str(root),
        ),
        Step("node packages", ("pnpm", "install", "--frozen-lockfile"), str(root), node_env),
        Step("the pinned Showdown build", ("make", "showdown"), str(root), node_env),
        Step(
            "the native module, the wave extension and the worker (the commit's public Release)",
            (
                "python3",
                "-I",
                str(root / "scripts/native_module_release.py"),
                "fetch",
                "--base-url",
                release_url,
                "--root",
                str(root),
                "--sha",
                commit,
                "--dest",
                str(root / ".tmp/ninjask"),
                "--mkparent",
            ),
            str(root),
        ),
        Step(
            "the public battle ledger (a Release asset, held to the committed routing form)",
            (
                "node",
                "packages/team-dataset/scripts/native-campaign-ledger-asset.ts",
                "fetch",
                "--form",
                str(form),
                "--out",
                str(root / ".tmp/native-ledger.jsonl"),
            ),
            str(root),
            node_env,
        ),
    ]


def fetch_dataset(
    dest: Path, repo: str, *, opener: Callable[[str], Any] | None = None, base: str = GITHUB
) -> Path:
    """Downloads the synthetic team dataset, checks its tarball hash, and unpacks it into `dest` (plain files only)."""
    url = f"{base}/{repo}/releases/download/{DATASET_TAG}/{DATASET_ASSET}"
    data = read_url(url, 1 << 30, opener)
    if hashlib.sha256(data).hexdigest() != DATASET_TARBALL_SHA256:
        raise Refused("the dataset tarball does not match its pinned SHA-256")
    dest.mkdir(parents=True, exist_ok=True)
    name = re.compile(r"train-md-v1(/[A-Za-z0-9_][A-Za-z0-9._-]*)?")
    tar_path = dest / DATASET_ASSET
    tar_path.write_bytes(data)
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            members = tar.getmembers()
            for m in members:
                if not name.fullmatch(m.name) or not (m.isreg() or m.isdir()):
                    raise Refused("the dataset tarball holds an unexpected entry")
            tar.extractall(dest, members=members, filter="data")
    finally:
        tar_path.unlink()
    return dest / "train-md-v1"


# ---- the run files ----


def backend_entry(first_line: str) -> dict[str, Any]:
    """The `generation.backends` entry of a run config for the full-tier ledger, from the header of its committed routing form."""
    try:
        header = json.loads(first_line)["header"]
        backend = header["backend"]
        entry = {
            "kind": "battle-native",
            "backend_format": backend["backend_format"],
            "backend_commit": backend["backend_commit"],
            "admission_hash": header["admission_hash"],
            "routing_format": 2,
            "tier": "full",
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused(
            "the routing form's first line has no header with a backend (format, commit) and an admission hash"
        ) from exc
    return entry


def build_config(
    base: Mapping[str, Any],
    *,
    games: int,
    run_key: str,
    dataset_path: str,
    dataset_hash: str,
    backend: Mapping[str, Any],
) -> dict[str, Any]:
    """The window's run config: the public training config, `games` self-play games and a quarter of that for each baseline."""
    config: dict[str, Any] = json.loads(json.dumps(base))
    if games < PER_ENTRY_DIVISOR or games % PER_ENTRY_DIVISOR != 0:
        raise Refused("the games per generation are a multiple of 4")
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", run_key):
        raise Refused("the run key is 8 to 64 letters, digits, dashes and underscores")
    config["seeds"]["run_key"] = run_key
    generation = config["generation"]
    generation["games"] = games
    for entry in generation["baseline_games"]:
        entry["games"] = games // PER_ENTRY_DIVISOR
    generation["backends"] = [dict(backend)]
    config["team_dataset"] = {"path": dataset_path, "dataset_hash": dataset_hash}
    return config


def window_plan(base: Mapping[str, Any], warm: int, games: int) -> dict[str, Any]:
    """The repository's generation plan with `warm` warm generations (one cold generation always); refuses too few games."""
    plan: dict[str, Any] = json.loads(json.dumps(base))
    if warm < 1:
        raise Refused("a run has at least one warm generation")
    if games < plan["min_native_games_per_generation"]:
        raise Refused(
            f"the plan needs at least {plan['min_native_games_per_generation']} natively played games per generation"
        )
    plan["generations"] = {"cold": 1, "warm": warm}
    longest = 1 + warm
    plan["amortised_generations"] = [max(n, longest) for n in plan["amortised_generations"]]
    plan["planned_run_generations"] = max(plan["planned_run_generations"], longest)
    return plan


def service_command(root: Path, plan: Mapping[str, Any], damage_aware: Path) -> list[str]:
    """The inference service command a native run is started with (no checkpoint in it: each request carries its pair)."""
    lib = f"PYTHONPATH={root}/ml:{root}/packages/schema/python:{root}/.tmp/loop-py/python"
    return [
        "env",
        lib,
        str(root / ".tmp/gpu-venv/bin/python"),
        "-m",
        "areneon_ml.native_play.service",
        "--worker-bin",
        str(root / ".tmp/loop-py/bin/areneon-wave-worker"),
        "--dex",
        str(root / f".tmp/ninjask/data/format/{format_id(root)}.json"),
        "--root",
        str(root),
        "--run-dir",
        str(root / ".tmp/mc/run"),
        "--engine-data",
        str(engine_data(root)),
        "--slots",
        str(plan["service_slots"]),
        "--damage-aware-config",
        str(damage_aware),
    ]


def lineage_step(
    root: Path, config: Path, run_dir: Path, ledger: Path, node_bin: Path, generations: int
) -> Step:
    """Plays and commits `generations` generations of the run config with the GPU interpreter: the two lineage checkpoints the window alternates.

    The policy workers are the shipped CPU interpreter's; a config that declares the full-tier ledger plays each generation in one game process.
    """
    if generations < MIN_LINEAGE_GENERATIONS:
        raise Refused("the window alternates two generations: make at least 2")
    env = session_env(root, node_bin, [], {})
    env.pop("ARENEON_WAVE_SERVICE_COMMAND")
    return Step(
        f"{generations} generations of checkpoints (synthetic data; deleted at the end)",
        (
            str(root / ".tmp/gpu-venv/bin/python"),
            "-m",
            "areneon_ml.loop",
            "run",
            "--config",
            str(config),
            "--run-dir",
            str(run_dir),
            "--engine-data",
            str(engine_data(root)),
            "--generations",
            str(generations),
            "--backend-ledger",
            str(ledger),
            "--unaudited-experiment",
            "--worker-python",
            str(root / ".venv/bin/python"),
            "--node",
            "node",
        ),
        str(root),
        env,
    )


def damage_aware_stub(plan: Mapping[str, Any]) -> dict[str, Any]:
    """The seat configuration the launcher's seat-shadow rule reads. The notebook's game mix seats no damage-aware actor."""
    return {
        "shadow_rate_ppm": plan["seat_shadow"]["rate_ppm"],
        "shadow_seed": format(plan["seat_shadow"]["seed"], "x"),
    }


def session_env(
    root: Path, node_bin: Path, service: Sequence[str], variant: Mapping[str, str]
) -> dict[str, str]:
    """The environment of one launcher call: the native module's, the service command and the variant's own variables."""
    env = {
        "PATH": f"{node_bin}:{os.environ.get('PATH', '')}",
        "ARENEON_NINJASK_PYTHON": str(root / ".venv/bin/python"),
        "ARENEON_NINJASK_DATA": str(root / ".tmp/ninjask/data"),
        "ARENEON_NINJASK_PYTHONPATH": str(root / ".tmp/ninjask/python"),
        "ARENEON_NINJASK_PROBE": str(root / ".tmp/ninjask/target/release/ninjask-probe"),
        "ARENEON_WAVE_SERVICE_COMMAND": json.dumps(list(service)),
    }
    return {**env, **variant}


# ---- the schedule ----


def parse_variants(variants: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, str]]:
    """Variant names and their environment sets, checked: at least one variant, no name the harness owns."""
    if not variants:
        raise Refused("give at least one variant")
    out: dict[str, dict[str, str]] = {}
    for name, env in variants.items():
        if not re.fullmatch(r"[A-Z][A-Za-z0-9]{0,15}", name):
            raise Refused("a variant is named by a capital letter and up to 15 letters or digits")
        for key, value in env.items():
            if (
                not ENV_NAME.fullmatch(key)
                or key in FORBIDDEN_ENV
                or key.startswith("ARENEON_NINJASK_")
            ):
                raise Refused(
                    f"variant {name}: the environment name {key} is not one a variant may set"
                )
            if not isinstance(value, str) or "\0" in value:
                raise Refused(f"variant {name}: the value of {key} is a string")
        out[name] = dict(env)
    return out


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    arm: str
    setting: int
    variant: str
    repeat: int
    profile: bool


def schedule(
    variants: Sequence[str],
    arms: Mapping[str, int],
    *,
    repeats: int,
    profile: bool,
    baseline_variants: Sequence[str] | None = None,
) -> list[RunSpec]:
    """Every run in order: per repeat, each variant in turn (A, B, A, B), the arms inside it; the profile runs last.

    The Showdown arm runs only under `baseline_variants` (default: the first variant), as the control.
    """
    if not 1 <= repeats <= MAX_REPEATS:
        raise Refused("the repeats are 1 to 9")
    unknown = sorted(set(arms) - set(ARMS))
    if unknown or not arms:
        raise Refused("the arms are native-wave and showdown")
    control = list(variants[:1] if baseline_variants is None else baseline_variants)
    if not set(control) <= set(variants):
        raise Refused("a baseline variant is not one of the variants")

    def make(arm: str, variant: str, repeat: int, prof: bool) -> RunSpec:
        short = "nat" if arm == "native-wave" else "sd"
        tag = "p" if prof else f"r{repeat}"
        return RunSpec(f"{short}-{variant}-{tag}", arm, arms[arm], variant, repeat, prof)

    def wanted(arm: str, variant: str) -> bool:
        return arm == "native-wave" or variant in control

    runs = [
        make(arm, variant, repeat, False)
        for repeat in range(1, repeats + 1)
        for variant in variants
        for arm in arms
        if wanted(arm, variant)
    ]
    if profile:
        runs += [
            make(arm, variant, 1, True)
            for variant in variants
            for arm in arms
            if wanted(arm, variant)
        ]
    return runs


# ---- reading /proc ----


def classify(argv: Sequence[str], comm: str) -> str:
    """The role of a process from its command line (the harness's roles, and the launcher and the play driver)."""
    program = (argv[0] if argv else "").split("/")[-1]
    text = " ".join(argv)
    rules = (
        (program == "areneon-wave-worker", "wave_worker"),
        ("areneon_ml.native_play.service" in argv, "wave_service"),
        ("battle_server.py" in text, "native_server"),
        ("areneon_ml.worker" in text, "policy_worker"),
        ("areneon_ml.loop.native_standing" in text, "standing"),
        ("areneon_ml.native_play" in text, "wave_host"),
        ("ninjask-probe" in program, "native_probe"),
        ("play-generation.ts" in text, "driver"),
        ("mc-generations.ts" in text, "launcher"),
    )
    for matched, role in rules:
        if matched:
            return role
    token = re.sub(r"[^A-Za-z0-9._:-]", "-", program or comm)[:64]
    return token or "process"


def parse_stat(text: str) -> tuple[str, int, int, int] | None:
    """(comm, ppid, session, utime + stime in ticks) of a /proc/<pid>/stat line, or None when it cannot be read."""
    close = text.rfind(")")
    open_ = text.find("(")
    if close < 0 or open_ < 0:
        return None
    fields = text[close + 2 :].split()
    if len(fields) < STAT_FIELDS:
        return None
    return (
        text[open_ + 1 : close],
        int(fields[1]),
        int(fields[3]),
        int(fields[11]) + int(fields[12]),
    )


class SamplerLike(Protocol):
    """What the run reads of a sampler (the real one, or a stand-in)."""

    series: dict[int, list[tuple[float, int]]]
    roles: dict[int, str]
    hz: int

    def start(self) -> None: ...

    def stop(self) -> None: ...


class Sampler:
    """Reads the CPU of every process of one run from /proc, by role.

    A process belongs to the run when it descends from `root_pid` or shares the session of one that leads its own
    (the launcher starts the play detached). Each sample records the cumulative user + system ticks of a process
    (all its threads) with the clock reading; CPU a process used between its last sample and its exit is lost, so
    the notebook compares the total with the launcher's own figure.
    """

    def __init__(
        self,
        root_pid: int,
        *,
        proc_root: Path = Path("/proc"),
        interval: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        ticks_per_second: int | None = None,
    ) -> None:
        self.root_pid = root_pid
        self.proc_root = proc_root
        self.interval = interval
        self.clock = clock
        self.hz = ticks_per_second or os.sysconf("SC_CLK_TCK")
        self.series: dict[int, list[tuple[float, int]]] = {}
        self.roles: dict[int, str] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read(self, pid: int, name: str) -> str | None:
        try:
            return (self.proc_root / str(pid) / name).read_bytes().decode("utf-8", "replace")
        except OSError:
            return None

    def sample_once(self) -> int:
        """One pass over /proc; returns how many processes of the run it saw."""
        table: dict[int, tuple[str, int, int, int]] = {}
        try:
            names = [n for n in os.listdir(self.proc_root) if n.isdigit()]
        except OSError:
            return 0
        now = self.clock()
        for name in names:
            parsed = parse_stat(self._read(int(name), "stat") or "")
            if parsed is not None:
                table[int(name)] = parsed
        members = {self.root_pid} & set(table)
        leaders = {self.root_pid} if self.root_pid in table else set()
        grew = True
        while grew:
            grew = False
            for pid, (_comm, ppid, session, _ticks) in table.items():
                if pid not in members and (ppid in members or session in leaders):
                    members.add(pid)
                    grew = True
                    if session == pid:
                        leaders.add(pid)
        for pid in members:
            comm, _ppid, _session, ticks = table[pid]
            raw = self._read(pid, "cmdline") or ""
            argv = [a for a in raw.split("\0") if a]
            if argv or pid not in self.roles:
                self.roles[pid] = classify(argv, comm)
            self.series.setdefault(pid, []).append((now, ticks))
        return len(members)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                self.sample_once()
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def cpu_at(series: Sequence[tuple[float, int]], when: float) -> float:
    """Cumulative ticks of one process at a time: 0 before its first sample, interpolated between, its last after."""
    if not series or when < series[0][0]:
        return 0.0
    for (t0, c0), (t1, c1) in pairwise(series):
        if t0 <= when <= t1:
            return c0 + (c1 - c0) * ((when - t0) / (t1 - t0) if t1 > t0 else 0.0)
    return float(series[-1][1])


def generation_bounds(sampler: SamplerLike, wall_ms: Sequence[int]) -> list[float]:
    """The clock readings that end the cold generation and each later one: the play driver's first sample plus the walls."""
    drivers = [
        s[0][0] for pid, s in sampler.series.items() if sampler.roles.get(pid) == "driver" and s
    ]
    starts = drivers or [s[0][0] for s in sampler.series.values() if s]
    if not starts:
        return []
    bounds = [min(starts)]
    for wall in wall_ms:
        bounds.append(bounds[-1] + wall / 1000)
    return bounds


def role_cpu(sampler: SamplerLike, bounds: Sequence[float]) -> list[dict[str, int]]:
    """CPU in ms per role for each generation (between consecutive bounds)."""
    out: list[dict[str, int]] = []
    for lo, hi in pairwise(bounds):
        roles: dict[str, float] = {}
        for pid, series in sampler.series.items():
            ticks = cpu_at(series, hi) - cpu_at(series, lo)
            if ticks > 0:
                role = sampler.roles.get(pid, "process")
                roles[role] = roles.get(role, 0.0) + ticks * 1000 / sampler.hz
        out.append({role: round(ms) for role, ms in sorted(roles.items())})
    return out


# ---- the Node CPU profile ----

#: (bucket, pattern over the function name or the url), first match wins.
PROFILE_RULES: tuple[tuple[str, str, str], ...] = (
    ("idle", "name", r"^\(idle\)$"),
    ("gc", "name", r"^\(garbage collector\)$"),
    ("program", "name", r"^\((program|root)\)$"),
    ("canonical_json", "name", r"(?i)jcs|canonical"),
    ("hashing", "name", r"(?i)sha256|createhash|digest|hashof"),
    ("json", "name", r"^(JSON\.)?(parse|stringify)$"),
    ("launcher_harness", "url", r"/throughput/|mc-generations"),
    ("showdown_engine", "url", r"vendor/pokemon-showdown"),
    ("showdown_bridge", "url", r"packages/showdown-bridge"),
    ("public_state", "url", r"packages/public-state"),
    ("team_dataset", "url", r"packages/team-dataset"),
    ("other_packages", "url", r"/packages/"),
    ("node_modules", "url", r"node_modules"),
    ("node_internal", "url", r"^node:"),
)


def bucket_of(function: str, url: str) -> str:
    for bucket, field_name, pattern in PROFILE_RULES:
        if re.search(pattern, function if field_name == "name" else url):
            return bucket
    return "native_builtin" if not url else "other"


def bucket_profile(profile: Mapping[str, Any], top: int = 8) -> dict[str, Any]:
    """Self time of a `.cpuprofile`, in ms, by subsystem, and its heaviest functions."""
    nodes = {n["id"]: n["callFrame"] for n in profile["nodes"]}
    samples: list[int] = profile.get("samples", [])
    deltas: list[int] = profile.get("timeDeltas", [])
    micros: dict[int, int] = {}
    # a sample's weight is the time to the next sample (the last one has none)
    for index, node_id in enumerate(samples[:-1]):
        micros[node_id] = micros.get(node_id, 0) + deltas[index + 1]
    buckets: dict[str, int] = {}
    heavy: dict[str, int] = {}
    for node_id, us in micros.items():
        if us <= 0:
            continue
        frame = nodes[node_id]
        function = frame.get("functionName") or "(anonymous)"
        url = frame.get("url", "")
        bucket = bucket_of(function, url)
        buckets[bucket] = buckets.get(bucket, 0) + us
        if bucket not in ("idle", "program"):
            key = f"{function} {url.rsplit('/', 1)[-1]}:{frame.get('lineNumber', 0) + 1}".strip()
            heavy[key] = heavy.get(key, 0) + us
    ranked = sorted(heavy.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return {
        "buckets_ms": {k: round(v / 1000) for k, v in sorted(buckets.items())},
        "top_ms": {k: round(v / 1000) for k, v in ranked},
    }


def merge_profiles(parts: Sequence[Mapping[str, Any]], top: int = 8) -> dict[str, Any]:
    """Adds several processes' bucketed profiles together."""
    buckets: dict[str, int] = {}
    heavy: dict[str, int] = {}
    for part in parts:
        for key, ms in part["buckets_ms"].items():
            buckets[key] = buckets.get(key, 0) + ms
        for key, ms in part["top_ms"].items():
            heavy[key] = heavy.get(key, 0) + ms
    ranked = sorted(heavy.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    active = sum(ms for key, ms in buckets.items() if key != "idle")
    return {
        "buckets_ms": dict(sorted(buckets.items())),
        "top_ms": dict(ranked),
        "active_ms": active,
        "processes": len(parts),
    }


def load_profiles(directory: Path) -> dict[str, Any] | None:
    """Every `.cpuprofile` the run's Node processes left in a directory, bucketed and added; None when there is none."""
    parts = []
    for path in sorted(directory.glob("*.cpuprofile")):
        try:
            parts.append(bucket_profile(json.loads(path.read_text())))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return merge_profiles(parts) if parts else None


# ---- one run ----


@dataclass
class Context:
    root: Path
    out: Path
    config: Path
    plan: Path
    run_dir: Path
    ledger: Path
    node_bin: Path
    env: Mapping[str, str]
    checkpoint_a: int
    checkpoint_b: int
    launcher: Sequence[str] = ("node", "packages/team-dataset/scripts/mc-generations.ts")


def launcher_argv(ctx: Context, spec: RunSpec) -> list[str]:
    py = str(ctx.root / ".venv/bin/python")
    argv = [
        *ctx.launcher,
        "--arm",
        spec.arm,
        "--setting",
        str(spec.setting),
        "--run-id",
        spec.run_id,
        "--out",
        str(ctx.out),
        "--work-dir",
        str(ctx.out / "work" / spec.run_id),
        "--plan",
        str(ctx.plan),
        "--config",
        str(ctx.config),
        "--run-dir",
        str(ctx.run_dir),
        "--engine-data",
        str(engine_data(ctx.root)),
        "--worker-python",
        py,
        "--ids-python",
        py,
        "--checkpoint-a",
        str(ctx.checkpoint_a),
        "--checkpoint-b",
        str(ctx.checkpoint_b),
        "--shared-machine",
    ]
    if spec.arm == "native-wave":
        argv += ["--backend-ledger", str(ctx.ledger)]
    return argv


def run_one(
    ctx: Context,
    spec: RunSpec,
    variants: Mapping[str, Mapping[str, str]],
    *,
    spawn: Callable[..., Any] = subprocess.Popen,
    sampler_factory: Callable[[int], SamplerLike] = Sampler,
) -> dict[str, Any]:
    """Runs one launcher call under a sampler (and, for a profile run, the Node CPU profiler) and reads its record."""
    if not RUN_ID.fullmatch(spec.run_id):
        raise Refused("the run id is letters, digits, dots, dashes and underscores")
    env = {**os.environ, **ctx.env, **variants[spec.variant]}
    profile_dir = ctx.out / "profile" / spec.run_id
    if spec.profile:
        profile_dir.mkdir(parents=True, exist_ok=True)
        env["NODE_OPTIONS"] = f"--cpu-prof --cpu-prof-dir={profile_dir}"
    process = spawn(
        launcher_argv(ctx, spec),
        cwd=ctx.root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    sampler = sampler_factory(process.pid)
    sampler.start()
    try:
        output, _ = process.communicate()
    finally:
        sampler.stop()
    run_dir = ctx.out / spec.run_id
    record_path, void_path = run_dir / "generation-run.json", run_dir / "generation-void.json"
    result: dict[str, Any] = {"spec": spec, "exit": process.returncode}
    if process.returncode == 0 and record_path.is_file():
        record = json.loads(record_path.read_text())
        result["record"] = record
        bounds = generation_bounds(sampler, [g["wall_ms"] for g in record["generations"]])
        result["roles"] = (
            role_cpu(sampler, bounds) if len(bounds) == len(record["generations"]) + 1 else []
        )
    else:
        reason = "the launcher gave no record"
        if void_path.is_file():
            reason = str(json.loads(void_path.read_text()).get("reason", reason))
        result["void"] = reason[:300]
        result["tail"] = (output or "")[-300:]
    if spec.profile:
        result["profile"] = load_profiles(profile_dir)
    return result


# ---- the result ----


def _median(values: Sequence[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


def ms_per_decision(generation: Mapping[str, Any]) -> float:
    return generation["cpu_ms"] / generation["decisions"] if generation["decisions"] else 0.0


def summarise(
    results: Sequence[Mapping[str, Any]],
    *,
    commit: str,
    machine: Mapping[str, Any],
    variants: Mapping[str, Mapping[str, str]],
    plan: Mapping[str, Any],
    games: int,
) -> dict[str, Any]:
    """The one JSON the notebook prints: per run, per generation CPU (the launcher's tree figure and the sampler's roles),
    ms of CPU per decision per arm and variant (cold and warm medians over the timed runs), the ratios and the profiles."""
    runs: list[dict[str, Any]] = []
    voids: list[dict[str, str]] = []
    cold: dict[tuple[str, str], list[float]] = {}
    warm: dict[tuple[str, str], list[float]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    for result in results:
        spec: RunSpec = result["spec"]
        if "record" not in result:
            voids.append({"run": spec.run_id, "reason": result.get("void", "")})
            continue
        generations = result["record"]["generations"]
        roles = result.get("roles") or [{} for _ in generations]
        rows = []
        for index, gen in enumerate(generations):
            sampled = sum(roles[index].values())
            rows.append(
                {
                    "cpu_ms": gen["cpu_ms"],
                    "wall_ms": gen["wall_ms"],
                    "games": gen["games"],
                    "decisions": gen["decisions"],
                    "ms_per_decision": round(ms_per_decision(gen), 3),
                    "roles_ms": roles[index],
                    "sampled_permille": round(sampled * 1000 / gen["cpu_ms"])
                    if gen["cpu_ms"]
                    else 0,
                }
            )
        runs.append(
            {
                "id": spec.run_id,
                "arm": spec.arm,
                "variant": spec.variant,
                "setting": spec.setting,
                "profile_run": spec.profile,
                "teardown_cpu_ms": result["record"]["teardown"]["cpu_ms"],
                "generations": rows,
            }
        )
        if spec.profile:
            if result.get("profile") is not None:
                profiles.setdefault(spec.arm, {})[spec.variant] = result["profile"]
            continue
        key = (spec.arm, spec.variant)
        cold.setdefault(key, []).append(rows[0]["ms_per_decision"])
        warm.setdefault(key, []).extend(r["ms_per_decision"] for r in rows[1:])
    arms: dict[str, dict[str, dict[str, float]]] = {}
    for (arm, variant), values in sorted(warm.items()):
        arms.setdefault(arm, {})[variant] = {
            "cold_ms_per_decision": _median(cold[(arm, variant)]),
            "warm_ms_per_decision": _median(values),
            "timed_runs": len(cold[(arm, variant)]),
        }
    ratios: dict[str, Any] = {}
    native, showdown = arms.get("native-wave", {}), arms.get("showdown", {})
    control = next(iter(showdown.values()), None)
    if control is not None and control["warm_ms_per_decision"]:
        ratios["native_over_showdown_warm"] = {
            v: round(control["warm_ms_per_decision"] / m["warm_ms_per_decision"], 3)
            for v, m in native.items()
            if m["warm_ms_per_decision"]
        }
    names = list(native)
    if len(names) > 1 and native[names[0]]["warm_ms_per_decision"]:
        ratios["native_warm_speedup_vs_first_variant"] = {
            v: round(
                native[names[0]]["warm_ms_per_decision"] / native[v]["warm_ms_per_decision"], 3
            )
            for v in names[1:]
            if native[v]["warm_ms_per_decision"]
        }
    return {
        "format": FORMAT,
        "commit": commit,
        "machine": dict(machine),
        "plan": {
            "games_per_generation": games,
            "cold": 1,
            "warm": plan["generations"]["warm"],
            "native_workers": plan["native_workers"],
        },
        "variants": {k: dict(v) for k, v in variants.items()},
        "ms_per_decision": arms,
        "ratios": ratios,
        "driver_profile": profiles,
        "runs": runs,
        "void": voids,
    }


def compact(result: Mapping[str, Any]) -> str:
    return json.dumps(result, sort_keys=True, separators=(",", ":"))


def delete_weights(paths: Sequence[Path]) -> list[str]:
    """Removes the run directory, the work directories and the profile files this notebook made (weights included)."""
    removed = []
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
            removed.append(path.name)
        elif path.exists() or path.is_symlink():
            path.unlink()
            removed.append(path.name)
    return removed
