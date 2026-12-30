"""The speed test of the native arm against the Showdown arm on a rented machine (standard library only).

`notebooks/speed-test.ipynb` clones the repository at a pinned commit and imports this module before anything of the
project is installed. It builds on `scripts/native_profile.py` (installing a runtime, the launcher call) and adds:

* the pins: the native module's public Release, the damage-aware seat's admission record, the run config and the plan;
* early refusals: too few vCPUs, too little memory or disk, a wrong pin, games routed to Showdown;
* the runs as pairs (one native, one Showdown run of the same games beside each other in time on one machine, the order
  alternating, every pair on games of its own; beside each pair one more native run of its games that plays both sheet
  regimes at the same time, before the pair or after it), each finished run written at once to a results directory, so a later
  session goes on where an earlier one stopped;
* the figures: decisions per host-core-hour of each arm, the ratio per pair with an interval over the pairs, the
  amortised ratio, games per hour, CPU by process role, the learner's seconds per generation.

A pair is only ever two runs of one machine. The result is a measurement on that machine: it is not the window's verdict,
which needs every setting of its plan. Synthetic data only; the weights made here are deleted at the end.
"""

# ruff: noqa: E501, PLR0913, PLR0917  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts import native_profile as base

Refused = base.Refused

FORMAT = "speed-test/1"
LABEL = "a measurement on this rented machine, not a window verdict, and not comparable with any other machine"
#: The one run config of both arms, the smoke and the training loop. What the network reads is its encoder options.
CONFIG = "config/training/colab-speed-test-inputs-2.json"
PLAN = "config/throughput/colab-speed-test-inputs-2.json"

#: What the native module is built from: a checkout may use the module of another commit exactly when these are equal.
MODULE_SOURCES = ("crates", "vendor/ninjask")
#: The damage-aware seat's admission record: a public Release asset held to its SHA-256.
SEAT_TAG = "native-seat-admission-2644900082e5"
SEAT_SHA256 = "fae8503d27cf8ad9555bf11ea51b9eae6323b1eb576a41cfb96d06c76e558001"

NATIVE, SHOWDOWN = "native-wave", "showdown"
ARMS = (NATIVE, SHOWDOWN)
#: The native arm once more, with the closed and the open games of a worker played at the same time and not one regime
#: after the other.
TOGETHER = "native-wave-together"
#: What the runs of a pair's games are called.
RUN_NAMES = {NATIVE: "native", TOGETHER: "native-together", SHOWDOWN: "showdown"}
REGIMES_ENV = "ARENEON_NATIVE_REGIMES"
#: A worker process as the kernel names it: the first 15 letters of its program.
WORKER_COMM = "areneon-wave-worker"[:15]
#: The settings of the native arm and of the training loop: one named file, which both read themselves.
NATIVE_PROFILE = "config/native-play/colab-l4-v4.json"
#: The settings of the extra native run: the same with more engine threads for each worker.
MORE_THREADS_PROFILE = "config/native-play/colab-l4-6-threads-v4.json"
#: The Showdown arm's setting in the pairs: the one that makes more decisions per core-hour.
SHOWDOWN_PROCESSES = 4
#: The setting of the extra Showdown run: more games per hour, for more processor time per decision.
MORE_PROCESSES = 6
#: What the time limit reserves before anything was timed here: the training loop's generations and one pair.
TRAINING_SECONDS = 35 * 60
PAIR_SECONDS = 30 * 60
#: The learner takes a minibatch in parts of this many decisions, so that its memory stays far below the card's beside
#: the inference service. It changes the rounding of the weights, so runs that are compared need the same number.
LEARNER_MICRO_BATCH = 64
MEMORY_CHECK = "scripts/learner_memory_check.py"
#: The most the inference service was seen to hold on an L4 at the real size (three workers of 512 slots, no learner). The
#: smoke's service has the same slots, but fewer games may leave it with less.
SERVICE_MIB = 10_288
#: What has to be left on the card. The largest minibatch, a full store and the service are all counted, so this is for
#: what the check cannot see: memory in pieces too small to use, what else a longer run keeps, and the learner's own CUDA
#: context where the service's figure is the larger one.
LEAST_LEFT_MIB = 2048
#: From this many vCPUs on, the Showdown arm's busy processes each have a physical core of their own.
COMFORTABLE_VCPUS = 12
#: More games routed to Showdown than this stops the test: the native arm would not be what is measured.
MAX_ROUTED_SHARE = Fraction(1, 100)
ATTEMPTS = 2
#: The extra runs' names in the results.
THREADS_RUN = "extra-native-threads"
PROCESSES_RUN = "extra-showdown-processes"
MS_PER_HOUR = 3_600_000
#: Two-sided 95% points of Student's t by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


#: Rows, checks and views of the inference service on a machine with no GPU: its fixed batches of a GPU's size take a CPU
#: more than half an hour for a handful of games.
CPU_SERVICE = ("--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4")


# ---- the machine ----


@dataclass(frozen=True)
class Limits:
    vcpus: int
    ram_gib: float
    ram_available_gib: float
    disk_gib: float


#: What the whole test needs, and what the smoke alone needs. The memory has room for a settings file with four writers,
#: which took about 3 GB more than two where that was measured.
FULL_LIMITS = Limits(vcpus=8, ram_gib=28, ram_available_gib=22, disk_gib=40)
SMOKE_LIMITS = Limits(vcpus=4, ram_gib=14, ram_available_gib=11, disk_gib=10)


def read_machine(where: Path) -> dict[str, Any]:
    """The cores, processor, memory (in all and available) and free disk of this machine, before anything is installed."""
    memory = Path("/proc/meminfo").read_text()
    available = re.search(r"^MemAvailable:\s+(\d+) kB", memory, re.MULTILINE)
    return {
        "vcpus": base.vcpu_count(),
        "cpu_count": os.cpu_count(),
        "cpu": base.cpu_model(Path("/proc/cpuinfo").read_text()),
        "ram_gib": base.meminfo_gib(memory),
        "ram_available_gib": round(int(available[1]) / (1 << 20), 1) if available else 0.0,
        "disk_free_gib": round(shutil.disk_usage(where).free / (1 << 30), 1),
    }


def check_machine(machine: Mapping[str, Any], limits: Limits) -> list[str]:
    """Refuses a machine under the limits, naming every one it misses; returns warnings that do not stop the test."""
    missing = [
        f"{what}: this runtime has {machine[key]}, the test needs at least {need}"
        for what, key, need in (
            ("vCPUs", "vcpus", limits.vcpus),
            ("main memory (GiB)", "ram_gib", limits.ram_gib),
            ("available main memory (GiB)", "ram_available_gib", limits.ram_available_gib),
            ("free disk (GiB)", "disk_free_gib", limits.disk_gib),
        )
        if machine[key] < need
    ]
    if missing:
        raise Refused(
            "; ".join(missing) + ". Pick a high-RAM L4 runtime (Runtime > Change runtime type)."
        )
    if machine["vcpus"] < COMFORTABLE_VCPUS:
        return [
            f"{machine['vcpus']} vCPUs: both arms fit, but the Showdown arm shares physical cores more than the native "
            f"arm does, which can make the ratio look better than on a machine with {COMFORTABLE_VCPUS} or more"
        ]
    return []


def require_gpu(profile: Mapping[str, Any], gpu: str) -> None:
    """Refuses another GPU than the one the native settings were made for. `gpu` is nvidia-smi's `name, memory` line."""
    wanted, name = profile["machine"]["gpu_name"], gpu.strip().rpartition(",")[0]
    if re.search(rf"\b{re.escape(wanted)}\b", name) is None:
        raise Refused(
            f"this runtime has the GPU {name}, and the test is made for an {wanted}: pick an {wanted} (Runtime > Change "
            "runtime type). Another GPU costs more units an hour and its figures would not describe the same setup"
        )


def require_time(
    deadline: float, seconds: float, what: str, clock: Callable[[], float] = time.monotonic
) -> None:
    """Refuses to start what would probably not finish by the time limit."""
    if clock() + seconds > deadline:
        raise Refused(
            f"{what} would pass the time limit, so the test stops here. Run all again goes on from here"
        )


def gpu_index(run: base.Runner, *, smoke_only: bool) -> str:
    """The PyTorch wheel index for this machine's GPU; `cpu` for a smoke on a machine with none."""
    try:
        return base.cuda_index(run(["nvidia-smi"]))
    except (Refused, OSError):
        if smoke_only:
            return "cpu"
        raise Refused(
            "this runtime has no usable GPU: pick an L4 (Runtime > Change runtime type)"
        ) from None


def machine_notes(profile: Mapping[str, Any], cpus: int, gpu: str) -> list[str]:
    """How this machine differs from the one the native settings were made for: warnings, never a refusal. `gpu` is
    nvidia-smi's `name, memory.total` line without units; GPU memory within 10% is the same."""
    made = profile["machine"]
    memory = gpu.strip().rpartition(",")[2]
    notes = []
    if cpus != made["logical_cpus"]:
        notes.append(f"{cpus} vCPUs, not {made['logical_cpus']}")
    if abs(int(memory) - made["gpu_memory_mib"]) * 10 > made["gpu_memory_mib"]:
        notes.append(f"{int(memory)} MiB of GPU memory, not {made['gpu_memory_mib']}")
    return [
        f"the native settings ({profile['name']}) were made for another machine: {note}"
        for note in notes
    ]


def machine_name(path: Path) -> str:
    """A name for this machine, made once and kept on its own disk: two runs are a pair only under the same one."""
    if not path.is_file():
        path.write_text(uuid.uuid4().hex[:12])
    return path.read_text().strip()


def cpu_ticks(stat: str) -> tuple[int, int]:
    """(stolen, total) ticks of the machine from the first line of /proc/stat."""
    values = [int(v) for v in stat.splitlines()[0].split()[1:9]]
    return values[7], sum(values)


def idle_ticks(stat: str) -> tuple[int, int]:
    """(idle or waiting for a disk, total) ticks of the machine from the first line of /proc/stat."""
    values = [int(v) for v in stat.splitlines()[0].split()[1:9]]
    return values[3] + values[4], sum(values)


# ---- the results directory ----


class Store:
    """Small JSON files, each written whole: what a finished run leaves for a later session."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, value: Mapping[str, Any]) -> None:
        target = self.directory / f"{name}.json"
        partial = target.with_suffix(".partial")
        partial.write_text(json.dumps(value, sort_keys=True))
        partial.replace(target)

    def load(self, name: str) -> dict[str, Any] | None:
        """The value saved under this name; None when there is none or it cannot be read (the run is then played again)."""
        try:
            value = json.loads((self.directory / f"{name}.json").read_text())
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def names(self, prefix: str) -> list[str]:
        return sorted(p.stem for p in self.directory.glob(f"{prefix}*.json"))


def results_root(mount: Callable[[], Path] | None, local: Path) -> Path:
    """The mounted Drive when the owner allows it, else the runtime's own disk (lost when the runtime ends)."""
    if mount is not None:
        try:
            return mount() / "areneon-speed-test"
        except Exception as exc:  # every refusal of the mount has the same answer
            print(f"Drive is not available ({type(exc).__name__}): results stay on this runtime")
    return local


def identity(root: Path, commit: str) -> str:
    """Names the results directory: a change of the commit, the run config or the plan never mixes with older results."""
    digest = hashlib.sha256()
    for path in (CONFIG, PLAN):
        digest.update((root / path).read_bytes())
    return f"{commit[:12]}-{digest.hexdigest()[:8]}"


# ---- a command's output, kept for the case that it fails ----

#: How much of a failed command's last output its reason holds, and of each file what is kept beside the results.
REASON_CHARS = 1500
#: How long a command that is told to end may take before it is killed.
END_SECONDS = 120.0
EVIDENCE_BYTES = 4 * 1024 * 1024
#: What the loop's metrics of a generation say about the GPU: what PyTorch had allocated and reserved at most, and what
#: every process on the card held when the training ended.
MEMORY_METRICS = (
    "peak_accelerator_memory_bytes",
    "peak_accelerator_reserved_bytes",
    "device_memory_at_end",
)
INSTALL_LOG = "speed-test-install.log"
TRAINING_LOG = "training.log"
SERVICE_LOG = "service-memory.log"
#: What shows why a step failed, below the checkout's `.tmp`: logs, times and counts. No weights and no games.
EVIDENCE = (
    INSTALL_LOG,
    f"speed-test-*/{TRAINING_LOG}",
    "speed-test-*/memory.json",
    "speed-test-*/training-phases.jsonl",
    "speed-test-*/training-gpu.csv",
    "speed-test-*/run/metrics/*.json",
    "speed-test-*/out/*/launcher.log",
    "speed-test-*/out/*/generation-void.json",
    "speed-test-*/out/*/phases.jsonl",
    "speed-test-*/out/*/gpu.csv",
    "speed-test-*/gpu-memory.csv",
    f"speed-test-*/{SERVICE_LOG}",
)


class CommandFailed(RuntimeError):
    """A command ended with another exit status than 0. The message begins with the last line it wrote, which says why."""

    def __init__(self, name: str, status: int, seconds: float, last: str) -> None:
        self.name, self.status, self.seconds, self.last = name, status, seconds, last
        reason = last.rsplit("\n", 1)[-1] or "it wrote nothing"
        super().__init__(f"{shortened(reason)} (exit status {status} of: {name})")


def show(text: str) -> None:
    print(text, end="", flush=True)


def shortened(text: str) -> str:
    """A long text without its middle: a reason's first words name the step, its last ones say why."""
    if len(text) <= REASON_CHARS:
        return text
    return f"{text[:200]} ... {text[-REASON_CHARS:]}"


def last_words(text: str) -> str:
    """The end of a command's output. Node writes an error's stack frames and its own version below the error: left out."""
    lines = [line for line in text.splitlines() if not re.match(r"\s+at |Node\.js v\d", line)]
    return "\n".join(lines).strip()[-REASON_CHARS:]


def logged(log: Path, tick: Callable[[], None] | None = None) -> Callable[[base.Step], str]:
    """Runs a step with its output shown as it comes and added to `log`; a failure raises with the last of it.
    `tick` is called again and again while it runs; when it raises, the command is ended.

    The command writes to the file itself, so its output is complete whatever becomes of this process, and a process it
    leaves behind keeps nothing waiting.
    """

    def run(step: base.Step) -> str:
        print(f"== {step.name}", flush=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as out, log.open("rb") as back:
            begin, started = back.seek(0, os.SEEK_END), time.monotonic()
            done = subprocess.Popen(
                list(step.argv),
                cwd=step.cwd,
                # a Python program would keep its output back and write it after the reason it failed for
                env={**os.environ, "PYTHONUNBUFFERED": "1", **step.env},
                stdout=out,
                stderr=subprocess.STDOUT,
            )
            try:
                ended = False
                while not ended:
                    with suppress(subprocess.TimeoutExpired):
                        done.wait(POLL_SECONDS)
                        ended = True
                    if new := back.read():
                        show(new.decode(errors="replace"))
                    if tick is not None and not ended:
                        tick()
            finally:
                if done.poll() is None:
                    done.terminate()
                    with suppress(subprocess.TimeoutExpired):
                        done.wait(END_SECONDS)
                    done.kill()  # nothing when it has ended
                    done.wait()
            back.seek(max(begin, back.tell() - 20 * REASON_CHARS))
            last = last_words(back.read().decode(errors="replace"))
        if done.returncode != 0:
            raise CommandFailed(step.name, done.returncode, time.monotonic() - started, last)
        return ""

    return run


def gpu_memory(csv: Path) -> dict[str, int]:
    """The GPU memory (MiB) in use at the end of a `utilisation, memory` file and the most in it; empty without a sample."""
    try:
        rows = [line.split(",") for line in csv.read_text().splitlines() if line.count(",") == 1]
    except OSError:
        return {}
    used = [int(memory) for _, memory in rows if memory.strip().isdigit()]
    return {"last_used_mib": used[-1], "most_used_mib": max(used)} if used else {}


def loop_reached(log: Path) -> dict[str, Any]:
    """How far a training loop came, from its phase log: the generation it was in and the last step it wrote. A step
    that fails is written too, so after a failure in a phase this is the one."""
    try:
        text = log.read_text()
    except OSError:
        text = ""
    phases = []
    for line in text.splitlines():
        with suppress(ValueError, KeyError, TypeError):
            row = json.loads(line)
            step = row["process"] == "loop" and row["phase"] in LOOP_STEPS
            phases += [row["phase"]] if step else []
    whole = phases.count("seal")
    return {
        "generation": whole + (phases[-1:] != ["seal"]),
        "last_phase": phases[-1] if phases else None,
    }


def failure_facts(root: Path, stage: str, gpu_csv: Path, error: Exception) -> dict[str, Any]:
    """What a reader needs to find out why a step failed, for the printed result; `stage` names the folder it ran in."""
    directory = root / f".tmp/speed-test-{stage}"
    facts: dict[str, Any] = {"error": type(error).__name__, "reason": shortened(str(error))}
    if isinstance(error, CommandFailed):
        facts |= {"exit_status": error.status, "minutes": round(error.seconds / 60, 1)}
        facts["last_output"] = error.last
    log = directory / "training-phases.jsonl"
    if log.is_file():
        facts["training_loop"] = loop_reached(log)
    facts["gpu_memory"] = gpu_memory(gpu_csv)
    with suppress(OSError, ValueError, IndexError):
        newest = read_json(sorted((directory / "run/metrics").glob("g*.json"))[-1])
        facts["last_whole_generation"] = {
            key: newest[key] for key in ("generation", *MEMORY_METRICS) if key in newest
        }
    now = read_machine(root)
    facts |= {key: now[key] for key in ("disk_free_gib", "ram_available_gib")}
    return dict(json.loads(json.dumps(facts).replace(str(root), ".")))


def keep_evidence(root: Path, to: Path, also: Sequence[Path] = ()) -> list[str]:
    """Copies what shows why a step failed to `to`, of each file at most its last part; gives the names copied."""
    tmp = root / ".tmp"
    found = {str(p.relative_to(tmp)): p for glob in EVIDENCE for p in tmp.glob(glob)}
    found |= {path.name: path for path in also}
    names = sorted(name for name, path in found.items() if path.is_file())
    for name in names:
        with found[name].open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - EVIDENCE_BYTES))
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            (to / name).write_bytes(handle.read())
    return names


# ---- the pins and the installation ----


def read_json(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


def git_id(root: Path, spec: str) -> str:
    return base.shell(["git", "rev-parse", spec], cwd=root).strip()


def fetch_commit(root: Path, commit: str) -> None:
    """Fetches one commit's trees (no file contents), so its directories can be compared with the checkout's."""
    argv = ["git", "fetch", "-q", "--depth=1", "--filter=blob:none", "--no-recurse-submodules"]
    base.shell([*argv, "origin", commit], cwd=root)


def check_pins(
    root: Path,
    commit: str,
    module_commit: str,
    ids: Callable[[Path, str], str] = git_id,
) -> dict[str, str]:
    """Holds the checkout to the pins the config, the module and the ledger were made for; returns them."""
    config = read_json(root / CONFIG)
    backend = config["generation"]["backends"][0]
    form = base.ledger_form(root, backend["admission_hash"][:12])
    header = json.loads(form.read_text().splitlines()[0])["header"]
    table = base.engine_data(root)
    engine = read_json(table)
    showdown = ids(root, "HEAD:vendor/pokemon-showdown")
    ninjask = ids(root, "HEAD:vendor/ninjask")
    rules = (
        (ids(root, "HEAD") == commit, "the checkout is not the pinned commit"),
        (
            all(
                ids(root, f"HEAD:{path}") == ids(root, f"{module_commit}:{path}")
                for path in MODULE_SOURCES
            ),
            "the native module was built from other sources than this commit's",
        ),
        (
            config["format_id"] == base.format_id(root),
            "the run config is not of the active regulation",
        ),
        (
            config["team_dataset"]["dataset_hash"] == base.DATASET_HASH,
            "the run config names another team dataset",
        ),
        (ninjask == backend["backend_commit"], "the run config names another native engine commit"),
        (
            (header["admission_hash"], header["tier"])
            == (backend["admission_hash"], backend["tier"]),
            "the run config's ledger is not the committed routing form's",
        ),
        (header["showdown_commit"] == showdown, "the ledger was made for another Showdown commit"),
        (
            engine["showdown_commit"] == showdown,
            "the engine tables were made for another Showdown commit",
        ),
    )
    broken = [message for ok, message in rules if not ok]
    if broken:
        raise Refused("wrong pin: " + "; ".join(broken))
    return {
        "showdown": showdown,
        "ninjask": ninjask,
        "ledger": backend["admission_hash"],
        "module": module_commit,
        "engine_data": f"{table.name}, schema version {engine['schema_version']}",
    }


def fetch_seat_record(
    root: Path, repo: str, opener: Callable[[str], Any] | None = None, host: str = base.GITHUB
) -> Path:
    """Downloads the seat's admission record and checks its SHA-256."""
    url = f"{host}/{repo}/releases/download/{SEAT_TAG}/seat-record.json"
    data = base.read_url(url, 1 << 20, opener)
    if hashlib.sha256(data).hexdigest() != SEAT_SHA256:
        raise Refused("the seat's admission record does not match its pinned SHA-256")
    path = root / ".tmp/seat-record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def seat_config(
    root: Path, record: Path, plan: Mapping[str, Any], pins: Mapping[str, str]
) -> dict[str, Any]:
    """The damage-aware seat's configuration the wave workers read (docs/training-run.md, "The seat's configuration")."""
    fmt = base.format_id(root)
    module = root / ".tmp/ninjask"
    suffix = f"{pins['showdown'][:8]}-{pins['ninjask'][:8]}"
    bridge = root / "packages/showdown-bridge/scripts"
    return {
        "root": str(root),
        "backend_commit": json.loads(record.read_text())["record"]["backend"]["backend_commit"],
        "probe_commit": pins["ninjask"],
        "showdown_commit": pins["showdown"],
        "probe_bin": str(module / "target/release/ninjask-probe"),
        "probe_dex": str(module / f"data/format/{fmt}.json"),
        "mechanics": str(root / f"config/mechanics/{fmt}.json"),
        "ledger": str(root / f"config/backends/{fmt}.native-probe.admission.{suffix}.jsonl"),
        "admission": str(record),
        "form_table": str(root / f"fixtures/showdown/{fmt}/form-table.json"),
        "pinned": {"program": "node", "args": [str(bridge / "probe-service.ts")]},
        "legality": {"program": "node", "args": [str(bridge / "legality-service.ts")]},
        **base.damage_aware_stub(plan),
    }


def seat_step(root: Path, seat: Mapping[str, Any], node_bin: Path) -> base.Step:
    """The admission tool's own check of the record against this checkout's ledger and forme table."""
    argv = ["node", "packages/team-dataset/scripts/differential-native-seat.ts", "verify"]
    for flag, key in (
        ("backend-commit", "backend_commit"),
        ("probe-commit", "probe_commit"),
        ("showdown-commit", "showdown_commit"),
        ("ledger", "ledger"),
        ("forms", "form_table"),
        ("record", "admission"),
    ):
        argv += [f"--{flag}", seat[key]]
    env = {"PATH": f"{node_bin}:{os.environ.get('PATH', '')}"}
    return base.Step("the seat's admission record", tuple(argv), str(root), env)


#: What an installation puts under the checkout's `.tmp`.
INSTALLED_FILES = (
    "node",
    "gpu-venv",
    "ninjask",
    "loop-py",
    "native-ledger.jsonl",
    "datasets",
    "seat-record.json",
    "damage-aware.json",
)


@dataclass(frozen=True)
class Installed:
    node_bin: Path
    ledger: Path
    seat: Path


def install(
    root: Path,
    *,
    repo: str,
    index: str,
    pins: Mapping[str, str],
    run_step: Callable[[base.Step], str] | None = None,
) -> Installed:
    """Everything the arms need, in order; a second call on the same runtime reuses what the first one finished.

    An installation that stopped half way is taken away and made again. Only what this function itself began is ever
    deleted: it leaves a note before its first step, and refuses a checkout that already holds such files without one.
    """
    run_step = run_step or logged(root / ".tmp" / INSTALL_LOG)
    marker = root / ".tmp/speed-test-installed.json"
    begun = root / ".tmp/speed-test-installing"
    if marker.is_file():
        print("already installed on this runtime")
        return Installed(**{key: Path(value) for key, value in read_json(marker).items()})
    present = [root / ".tmp" / name for name in INSTALLED_FILES if (root / ".tmp" / name).exists()]
    if begun.is_file():
        print("an earlier installation stopped half way: starting it again")
        base.delete_weights(present)
    elif present:
        raise Refused(f"this checkout already holds .tmp/{present[0].name}: use a fresh one")
    begun.parent.mkdir(parents=True, exist_ok=True)
    begun.touch()
    node_bin = base.install_node(root, root / ".tmp/node", base.shell)
    steps = base.setup_steps(
        root,
        repo=repo,
        commit=pins["module"],
        cuda=index,
        requirements=base.runtime_requirements(root),
        torch=base.torch_requirement(root),
        admission12=pins["ledger"][:12],
        node_bin=node_bin,
    )
    base.execute(steps, run_step)
    base.fetch_dataset(root / ".tmp/datasets", repo)
    seat = seat_config(root, fetch_seat_record(root, repo), read_json(root / PLAN), pins)
    run_step(seat_step(root, seat, node_bin))
    seat_path = root / ".tmp/damage-aware.json"
    seat_path.write_text(json.dumps(seat))
    paths = {
        "node_bin": str(node_bin),
        "ledger": str(root / ".tmp/native-ledger.jsonl"),
        "seat": str(seat_path),
    }
    marker.write_text(json.dumps(paths))
    return Installed(**{key: Path(value) for key, value in paths.items()})


# ---- the run config ----


def node_path(node_bin: Path) -> dict[str, str]:
    return {"PATH": f"{node_bin}:{os.environ.get('PATH', '')}"}


def with_sheet_source(
    root: Path,
    config: Mapping[str, Any],
    node_bin: Path,
    run: Callable[..., str] = base.shell,
) -> dict[str, Any]:
    """The run config with the opponent sheet source of this checkout: its hash moves with the code, so the committed
    config holds a placeholder."""
    out: dict[str, Any] = json.loads(json.dumps(config))
    argv = ["node", "packages/team-dataset/scripts/opponent-sheet-source.ts"]
    option = json.loads(run(argv, cwd=root, env=node_path(node_bin)))
    out["model"]["encoder"]["options"]["opponent_sheet"] = option
    return out


# ---- the smoke's own config and plan ----


def smoke_config(config: Mapping[str, Any], *, cpu: bool) -> dict[str, Any]:
    """The run config with a handful of games; on a machine with no GPU also a tiny network trained on the CPU."""
    out: dict[str, Any] = json.loads(json.dumps(config))
    out["seeds"]["run_key"] = "colab-speed-test-smoke"
    out["generation"]["games"] = 64
    for entry in out["generation"]["baseline_games"]:
        entry["games"] = 16
    if cpu:
        out["learner"]["device"] = "cpu"
        out["model"].update({"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64})
    return out


def smoke_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """The plan with one warm generation, one pair and floors a handful of games can reach."""
    return {
        **plan,
        "repeats": 1,
        "generations": {"cold": 1, "warm": 1},
        "min_games": 1,
        "min_decisions": 1,
        "min_native_games_per_generation": 32,
        "shadow_min_games": 1,
        "audit_min_decisions": 1,
        "audit_min_share_permille": 1,
        "cpu_tolerance_floor_ms": 5000,
    }


# ---- where a generation's time goes ----

#: A line of the phase log is seen at most this many seconds after its phase ended.
POLL_SECONDS = 0.5
#: Writes the GPU's use twice a second, each line with its time.
GPU_SAMPLER = (
    *("nvidia-smi", "--query-gpu=timestamp,utilization.gpu"),
    *("--format=csv,noheader,nounits", "-lms", "500"),
)
PHASE_LOG_ENV = "ARENEON_PHASE_LOG"
#: The processes whose phases are read, and the last line each writes for a generation: the whole of it. The line before,
#: `generation_unnamed`, is the part of it in which none of its phases ran.
PLAY_PHASES = ("play", "generation")
LOOP_PHASES = ("loop", "generation")
#: The phases of the training loop a run's metrics have too; its other lines are parts of these or stand between them.
LOOP_STEPS = ("play", "load", "train", "learn", "write", "seal")
#: The parts of the training loop's load phase: seconds added up over its worker processes, not time on the clock.
LOAD_PARTS = ("load", "encode")


@dataclass(frozen=True)
class Span:
    process: str
    phase: str
    start: float
    end: float


class PhaseWatch:
    """Reads a phase log while a run writes it, and beside it the use of the GPU and of the machine's processors, and the
    workers' highest memory.

    The log's lines hold durations only. The time a line appears is the end of its phase, to `POLL_SECONDS`, so its start
    is that less its duration. Nothing of this reaches a record of the run.
    """

    def __init__(
        self,
        log: Path,
        gpu_log: Path,
        sampler: Sequence[str] = GPU_SAMPLER,
        proc: Path = Path("/proc"),
    ) -> None:
        self._proc, self._peaks = proc, dict[str, int]()
        self._log, self._gpu_log, self._sampler = log, gpu_log, sampler
        self._read = 0
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._gpu: subprocess.Popen[bytes] | None = None
        self.spans: list[Span] = []
        #: Lines of the log that could not be read. They are left out: a lost line ends no measurement.
        self.bad_lines = 0
        self.gpu: list[tuple[float, int]] = []
        #: The time and the use in percent of all processors together since the sample before.
        self.cpu: list[tuple[float, int]] = []
        self._ticks: tuple[int, int] | None = None

    def __enter__(self) -> PhaseWatch:
        self._log.unlink(missing_ok=True)
        self._gpu_log.unlink(missing_ok=True)
        if shutil.which(self._sampler[0]) is not None:
            with self._gpu_log.open("w") as handle:
                self._gpu = subprocess.Popen(list(self._sampler), stdout=handle)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._ended.set()
        self._thread.join()
        self._take()
        if self._gpu is not None:
            self._gpu.terminate()
            self._gpu.wait()
            self.gpu = gpu_samples(self._gpu_log.read_text())

    def _poll(self) -> None:
        while not self._ended.wait(POLL_SECONDS):
            self._take()
            self._peaks |= worker_peaks(self._proc)
            self._take_processors()

    def _take_processors(self) -> None:
        try:
            idle, total = idle_ticks((self._proc / "stat").read_text())
        except (OSError, IndexError, ValueError):
            return
        before, self._ticks = self._ticks, (idle, total)
        if before is not None and total > before[1]:
            waited = (idle - before[0]) / (total - before[1])
            self.cpu.append((time.time(), round(100 * (1 - waited))))

    @property
    def workers_peak_mib(self) -> int | None:
        """The highest memory of each worker process, added up; None when none was seen."""
        return round(sum(self._peaks.values()) / 1024) if self._peaks else None

    def _take(self) -> None:
        try:
            with self._log.open("rb") as handle:
                handle.seek(self._read)
                new = handle.read()
        except FileNotFoundError:
            return
        whole = new[: new.rfind(b"\n") + 1]
        self._read += len(whole)
        now = time.time()
        for line in whole.splitlines():
            try:
                row = json.loads(line)
                span = Span(
                    str(row["process"]), str(row["phase"]), now - row["wall_ms"] / 1000, now
                )
            except (ValueError, KeyError, TypeError):
                self.bad_lines += 1
                continue
            self.spans.append(span)

    def generations(self, of: tuple[str, str]) -> list[dict[str, dict[str, Any]]]:
        return phases_by_generation(self.spans, self.gpu, of, self.cpu)


def worker_peaks(proc: Path) -> dict[str, int]:
    """The highest resident memory (KiB) so far of every worker process that runs now, by its id."""
    found = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (entry / "comm").read_text().strip() != WORKER_COMM:
                continue
            peak = re.search(r"^VmHWM:\s+(\d+) kB", (entry / "status").read_text(), re.MULTILINE)
        except OSError:
            continue  # it ended meanwhile
        if peak is not None:
            found[entry.name] = int(peak[1])
    return found


def gpu_samples(text: str) -> list[tuple[float, int]]:
    """The time and the use in percent of each `timestamp, utilisation` line; any other line is left out."""
    out = []
    for line in text.splitlines():
        stamp, _, used = line.partition(",")
        try:
            out.append(
                (datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(used))
            )
        except ValueError:
            continue
    return out


def phases_by_generation(
    spans: Sequence[Span],
    gpu: Sequence[tuple[float, int]],
    of: tuple[str, str],
    cpu: Sequence[tuple[float, int]] = (),
) -> list[dict[str, dict[str, Any]]]:
    """Per generation of one process: the seconds of each phase and the GPU's mean use while it lasted (None without a
    sample), and that of the machine's processors when they were watched. Phases may overlap. `waiting_for_slowest_worker` is the part of the wave after the first worker was done."""
    process, last = of
    out: list[dict[str, dict[str, Any]]] = []
    found: dict[str, list[Span]] = {}
    first_done: float | None = None
    for span in spans:
        if span.process != process:
            continue
        if span.phase == "wave_first_worker":
            first_done = span.end
            continue
        found.setdefault(span.phase, []).append(span)
        if span.phase == "wave" and first_done is not None:
            waited = Span(process, "waiting_for_slowest_worker", first_done, span.end)
            found.setdefault(waited.phase, []).append(waited)
            first_done = None
        if span.phase == last:
            out.append({name: _cost(parts, gpu, cpu) for name, parts in found.items()})
            found = {}
    return out


def _cost(
    parts: Sequence[Span], gpu: Sequence[tuple[float, int]], cpu: Sequence[tuple[float, int]]
) -> dict[str, Any]:
    def mean(samples: Sequence[tuple[float, int]]) -> int | None:
        used = [use for at, use in samples if any(p.start <= at <= p.end for p in parts)]
        return round(statistics.fmean(used)) if used else None

    return {
        "seconds": round(sum(part.end - part.start for part in parts), 1),
        "gpu_percent": mean(gpu),
        **({"cpu_percent": mean(cpu)} if cpu else {}),
    }


# ---- a stage: one config and plan, its checkpoints and its runs ----


def threads_per_worker(profile: Mapping[str, Any]) -> int:
    """The engine threads each worker gets: they are shared out in whole numbers, at least one each."""
    return max(1, int(profile["native_threads"]) // int(profile["native_workers"]))


def check_threads(fewer: Mapping[str, Any], more: Mapping[str, Any]) -> None:
    """Refuses a comparison of two thread settings that give every worker the same number of threads."""
    each = threads_per_worker(fewer)
    if threads_per_worker(more) <= each:
        raise Refused(
            f"{more['native_threads']} engine threads do not give a worker more than {fewer['native_threads']} do "
            f"({each} each), so the run with more threads would measure the same setting again"
        )


@dataclass(frozen=True)
class Stage:
    ctx: base.Context
    plan: Mapping[str, Any]
    #: Held to the settings file by the launcher and the loop. A smoke with no GPU is not: its service command has flags
    #: they refuse, so it plays with the same workers and threads, unchecked, and with the play's own number of writers.
    held: bool = True
    #: The training loop runs a generation's check against Showdown and its re-score at the same time (`checks` in
    #: `play_phases`), not one after the other. The arms of the pairs are played by the launcher and do not know it.
    parallel_checks: bool = False
    #: How many parts each of the two checks is divided into in the training loop.
    check_processes: int = 1


def make_stage(
    root: Path,
    name: str,
    config: Mapping[str, Any],
    plan: Mapping[str, Any],
    installed: Installed,
    *,
    cpu: bool = False,
    parallel_checks: bool = False,
    check_processes: int = 1,
    run: Callable[..., str] = base.shell,
) -> Stage:
    """Writes the stage's config, plan and sheet configuration and makes the context its launcher calls run in.

    The open format's export and the sheet configuration are in the service command, as in a training run's, because
    the config plays and reads open sheets.
    """
    check_threads(read_json(root / NATIVE_PROFILE), read_json(root / MORE_THREADS_PROFILE))
    directory = root / ".tmp" / f"speed-test-{name}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=1))
    (directory / "plan.json").write_text(json.dumps(plan, indent=1))
    service = base.service_command(root, plan, installed.seat)
    # the play names the run directory itself, and a command held to a settings file may not
    at = service.index("--run-dir")
    del service[at : at + 2]
    sheet = directory / "sheet-config.json"
    argv = ["node", "packages/team-dataset/scripts/native-sheet-config.ts"]
    argv += ["--config", str(directory / "config.json"), "--out", str(sheet)]
    run(argv, cwd=root, env=node_path(installed.node_bin))
    open_format = config["sheet_regimes"]["open_format"]
    open_dex = root / f".tmp/ninjask/data/format/{open_format}.json"
    service += ["--open-dex", str(open_dex), "--sheet-config", str(sheet)]
    service += CPU_SERVICE if cpu else ()
    audit = {"ARENEON_NATIVE_AUDIT": plan["audit_mode"]}
    ctx = base.Context(
        root=root,
        out=directory / "out",
        config=directory / "config.json",
        plan=directory / "plan.json",
        run_dir=directory / "run",
        ledger=installed.ledger,
        node_bin=installed.node_bin,
        env=base.session_env(root, installed.node_bin, service, audit),
        checkpoint_a=1,
        checkpoint_b=2,
    )
    return Stage(
        ctx,
        plan,
        held=not cpu,
        parallel_checks=parallel_checks,
        check_processes=check_processes,
    )


def checkpoint_step(stage: Stage) -> base.Step:
    """Two generations of the stage's config, played and trained as a training run does it: one inference service and its
    workers stay for both, and the learner trains between them (a rerun goes on after the last finished one)."""
    ctx = stage.ctx
    step = base.lineage_step(ctx.root, ctx.config, ctx.run_dir, ctx.ledger, ctx.node_bin, 2)
    extra = ["--native-wave", "--native-profile", str(ctx.root / NATIVE_PROFILE)]
    if not stage.held:
        profile = read_json(ctx.root / NATIVE_PROFILE)
        extra = ["--native-wave", "--native-workers", str(profile["native_workers"])]
        extra += ["--native-threads", str(profile["native_threads"])]
    extra += ["--load-processes", "auto"]  # half the cores, fewer when the memory is short
    extra += ["--learner-micro-batch", str(LEARNER_MICRO_BATCH)]
    if stage.held:  # there is a GPU
        extra += ["--learner-resident-mb", "4096"]
    extra += ["--parallel-checks"] if stage.parallel_checks else []
    if stage.check_processes > 1:
        extra += ["--check-processes", str(stage.check_processes)]
    # The profile notebook's loop plays without the wave, unaudited, and says so; this one is audited, and the loop refuses
    # both flags together.
    argv = [argument for argument in step.argv if argument != "--unaudited-experiment"]
    return replace(step, argv=(*argv, *extra), env=ctx.env)


def checked_step(step: base.Step, out: Path) -> base.Step:
    """The loop's step with a check that measures the learner's largest minibatch for each size of its parts."""
    at = step.argv.index("-m")
    return replace(step, argv=(*step.argv[:at], MEMORY_CHECK, str(out), *step.argv[at + 2 :]))


def memory_verdict(facts: Mapping[str, Any]) -> dict[str, Any]:
    """One size's facts with the memory left on the card at the learner's largest minibatch, and whether that is enough.
    Without a GPU nothing was measured, and nothing is left out for it."""
    if "total_mib" not in facts:
        return {**facts, "left_mib": None, "enough": bool(facts["fits"])}
    if not facts["fits"]:
        return {**facts, "left_mib": 0, "enough": False}
    left = facts["total_mib"] - max(facts["others_mib"], SERVICE_MIB) - facts["allocated_mib"]
    return {**facts, "left_mib": left, "enough": left >= LEAST_LEFT_MIB}


def memory_line(found: Mapping[str, Any]) -> str:
    said = f"The learner's largest minibatch in parts of {found['micro_batch']}: "
    if not found["fits"]:
        return f"{said}the GPU's memory did not suffice"
    if found["left_mib"] is None:
        return f"{said}taken, on a machine without a GPU, so its memory was not measured"
    return (
        f"{said}{found['allocated_mib']} MiB in use, {found['reserved_mib']} MiB reserved, {found['left_mib']} MiB of the "
        f"card's {found['total_mib']} left (at least {LEAST_LEFT_MIB} are asked for)"
    )


def require_memory(
    verdicts: Sequence[Mapping[str, Any]], micro_batch: int = LEARNER_MICRO_BATCH
) -> None:
    """Says what each size needs, and refuses the test when the size it trains with leaves too little."""
    for found in verdicts:
        print(memory_line(found))
    [own] = [found for found in verdicts if found["micro_batch"] == micro_batch]
    if not own["enough"]:
        raise Refused(f"the test does not start. {memory_line(own)}")


def train(
    stage: Stage, run: Callable[[base.Step], str] | None = None, *, check_memory: bool = False
) -> dict[str, Any]:
    """Runs the checkpoint step and gives what its generations cost, with the time and the GPU's use of each phase of
    the training loop (`phases`) and of the play inside it (`play_phases`), and the seconds each part of the load took,
    added up over its workers (`load_seconds`). With `check_memory` the first generation also measures the learner's
    largest minibatch (`memory_check`), and the weights are only good for a smoke."""
    step, directory = checkpoint_step(stage), stage.ctx.run_dir.parent
    measured = directory / "memory.json"
    if check_memory:
        step = checked_step(step, measured)
    run = run or logged(directory / TRAINING_LOG)
    log = directory / "training-phases.jsonl"
    with PhaseWatch(log, directory / "training-gpu.csv") as watch:
        run(replace(step, env={**step.env, PHASE_LOG_ENV: str(log)}))
    checked: dict[str, Any] = {}
    if check_memory:
        checked["memory_check"] = [memory_verdict(f) for f in json.loads(measured.read_text())]
    return (
        learner_facts(stage.ctx.run_dir)
        | checked
        | {
            "phases": [g for g in watch.generations(LOOP_PHASES) if "play" in g],
            "play_phases": watch.generations(PLAY_PHASES),
            "parallel_checks": stage.parallel_checks,
            "check_processes": stage.check_processes,
            "load_seconds": [
                {part: cost["seconds"] for part, cost in parts.items()}
                for parts in watch.generations(LOAD_PARTS)
            ],
            "bad_phase_lines": watch.bad_lines,
        }
    )


def learner_facts(run_dir: Path) -> dict[str, Any]:
    """What each generation of the training loop cost, from the loop's own metrics: the seconds of each phase and, from
    the second generation on, its whole wall time (from the last generation's metrics file to its own) and the part of it
    no phase covers. The first one's wall time is left out: it holds the start of the service."""
    out: list[dict[str, Any]] = []
    before: float | None = None
    for path in sorted((run_dir / "metrics").glob("g*.json")):
        metrics = read_json(path)
        phases, counts = metrics["phase_ms"], metrics["counts"]
        if not counts.get("games"):
            continue  # generation 0 is the untrained pair
        ended, worked = path.stat().st_mtime, sum(phases.values()) / 1000
        wall = (
            {} if before is None else {"wall": ended - before, "waiting": ended - before - worked}
        )
        before = ended
        out.append(
            {
                "generation": metrics["generation"],
                "device": metrics["device"],
                "decisions": counts["decisions"],
                "optimiser_steps": counts["optimiser_steps"],
                "games": counts["games"],
                "seconds": {key: round(ms / 1000, 1) for key, ms in sorted(phases.items())}
                | {key: round(seconds, 1) for key, seconds in wall.items()},
                "audit": metrics.get("tensor_audit"),
                "sheet_blocks": metrics.get("sheet_blocks"),
                "sheet_cost": metrics.get("sheet_cost"),
                "rescore": rescore_figures(run_dir / "native" / path.name),
                "passes": metrics.get("learner_passes"),
                "early_load": metrics.get("early_load"),
                "shared_parts": metrics.get("learner_shared_parts", False),
                "micro_batch": metrics.get("learner_micro_batch"),
                "memory": {key: metrics[key] for key in MEMORY_METRICS if key in metrics},
            }
        )
    return {"generations": out}


# ---- one run ----


def routed_share(record: Mapping[str, Any]) -> Fraction:
    """The share of a native run's games that Showdown played."""
    games = sum(g["games"] for g in record["generations"])
    native = sum(g["native_games"] for g in record["generations"])
    return Fraction(games - native, games) if games else Fraction(0)


def native_problems(plan: Mapping[str, Any], g: Mapping[str, Any]) -> list[str]:
    """What a native generation misses of the plan's floors for native games, the battle shadow and the audit."""
    shadow_floor = max(
        math.ceil(g["native_games"] * plan["shadow_min_share_permille"] / 1000),
        plan["shadow_min_games"],
    )
    audit_floor = max(
        math.ceil(g["audit_eligible"] * plan["audit_min_share_permille"] / 1000),
        plan["audit_min_decisions"],
    )
    rules = (
        (
            g["native_games"] >= plan["min_native_games_per_generation"],
            "fewer native games than the plan's",
        ),
        (g["shadow_games"] >= shadow_floor, "the battle shadow checked too few games"),
        (g["shadow_diffs"] == 0, "the battle shadow found a difference"),
        (
            f"sampled:{g['audit_stride']}" == plan["audit_mode"],
            "the audit mode is not the plan's",
        ),
        (g["audit_checked"] >= audit_floor, "too few decisions were audited"),
    )
    return [message for ok, message in rules if not ok]


def run_problems(plan: Mapping[str, Any], record: Mapping[str, Any]) -> list[str]:
    """Why a run cannot be read as a measurement: the window verdict's rules for one run, on this plan's floors."""
    gens, shape = record["generations"], plan["generations"]
    if len(gens) != shape["cold"] + shape["warm"]:
        return [f"{len(gens)} generations are not the plan's"]
    warm = gens[shape["cold"] :]
    out = []
    if any(sum(g[key] for g in warm) < plan[f"min_{key}"] for key in ("games", "decisions")):
        out.append("the warm generations are below the plan's games or decisions")
    for index, g in enumerate(gens, 1):
        found = []
        if min(g["games"], g["decisions"], g["cpu_ms"], g["wall_ms"]) <= 0:
            found.append("no games, decisions, CPU or wall time")
        if record["arm"] == NATIVE:
            found += native_problems(plan, g)
        out += [f"generation {index}: {message}" for message in found]
    return out


def stop_leftovers(
    root: Path,
    proc: Path = Path("/proc"),
    kill: Callable[[int, int], None] = os.kill,
) -> int:
    """Ends processes an interrupted run of this checkout left (their command lines name it); returns how many."""
    own = {os.getpid(), os.getppid()}
    stopped = 0
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) in own:
            continue
        try:
            command = (entry / "cmdline").read_bytes().decode("utf-8", "replace")
            if f"{root}/" in command:
                kill(int(entry.name), signal.SIGKILL)
                stopped += 1
        except OSError:
            continue  # it ended meanwhile
    return stopped


def games_by_sheet(work: Path) -> list[dict[str, int]]:
    """How many games of each generation were played with open and with closed team sheets, from its own record."""
    records = work.glob("play/g*/league-run.json")
    played = sorted(records, key=lambda path: int(path.parent.name.removeprefix("g")))
    return [read_json(path)["regimes"] for path in played]


def native_summaries(work: Path) -> list[Path]:
    """The summary file of each native generation a launcher call left, in the order they were played."""
    return sorted(
        work.glob("play/summary-g*.json"), key=lambda path: int(path.stem.removeprefix("summary-g"))
    )


def rescore_figures(summary: Path) -> dict[str, int] | None:
    """What the re-score of a native generation saw, from its summary: how many decisions there were and were scored
    again (`sampled`), how many took another action (`differing`), the largest difference of a probability and its
    bound in parts per million, and the milliseconds. Whole numbers only; None when it was not re-scored."""
    seen = (read_json(summary).get("rescore") if summary.is_file() else None) or {}
    return {key: value for key, value in seen.items() if type(value) is int} or None


def attempts_seen(summary: Path) -> dict[str, Any]:
    """Why a native generation was not committed at its first attempt, from its summary: the attempts that failed and by
    which check, and why the run left native play (`left_native`). Names of rules and counts only: what the host said of
    a failure and which games differed are left out."""
    try:
        read = read_json(summary)
        shadow = {seen["attempt"]: len(seen["differences"]) for seen in read.get("shadow") or []}
        return {
            "generation": summary.stem.removeprefix("summary-"),
            "aborted": read.get("aborted") is True,
            "attempts": [
                {
                    "attempt": one["attempt"],
                    "then": one["decision"]["kind"],
                    "canary_failed": one["canary_failed"],
                    "host_failed": one.get("host_failed", False),
                    "shadow_differences": shadow.get(one["attempt"], 0),
                }
                for one in read.get("attempts") or []
            ],
            "left_native": [e["cause"] for e in read.get("events") or [] if e["kind"] == "mode"],
        }
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
        return {
            "generation": summary.stem.removeprefix("summary-"),
            "unreadable": type(error).__name__,
        }


def policy_requests(work: Path) -> list[int]:
    """How many batches of rows the workers sent to the inference service in each native generation."""
    waves = [read_json(path).get("wave", {}) for path in native_summaries(work)]
    return [wave["host_stats"]["replays"] for wave in waves if "host_stats" in wave]


def run_arm(
    stage: Stage,
    pair: int,
    arm: str,
    *,
    profile: str = NATIVE_PROFILE,
    processes: int = SHOWDOWN_PROCESSES,
    name: str | None = None,
) -> dict[str, Any]:
    """One launcher call: its record and the machine's stolen time, or why it is void. `TOGETHER` is the native arm with
    one more setting, which the environment carries."""
    ctx, run_id = stage.ctx, name or run_name(pair, arm)
    threads = read_json(ctx.root / profile)["native_threads"]
    launched = SHOWDOWN if arm == SHOWDOWN else NATIVE
    setting = threads if launched == NATIVE else processes
    regimes = {REGIMES_ENV: "together" if arm == TOGETHER else "apart"}
    held = ["--native-profile", str(ctx.root / profile)] if stage.held else []
    spec = base.RunSpec(run_id, launched, setting, "A", 1, False)
    stop_leftovers(ctx.root)
    out = ctx.out / run_id
    out.mkdir(parents=True, exist_ok=True)
    stolen0, total0 = cpu_ticks(Path("/proc/stat").read_text())
    log = out / "launcher.log"
    work = ctx.out / "work" / run_id
    watch = PhaseWatch(work / "phases.jsonl", out / "gpu.csv")
    with log.open("w") as handle, watch:
        done = subprocess.run(
            [
                *base.launcher_argv(ctx, spec),
                *held,
                "--skip-generations",
                str(skipped_generations(stage.plan, pair)),
            ],
            cwd=ctx.root,
            env={**os.environ, **ctx.env, **regimes},
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    stolen1, total1 = cpu_ticks(Path("/proc/stat").read_text())
    sheets, requests = games_by_sheet(work), policy_requests(work)
    rescored = [rescore_figures(path) for path in native_summaries(work)]
    attempts = [attempts_seen(path) for path in native_summaries(work)]
    with suppress(OSError):  # only a run that left none has nothing to keep
        shutil.copyfile(work / "phases.jsonl", out / "phases.jsonl")
    shutil.rmtree(work, ignore_errors=True)
    result: dict[str, Any] = {
        "arm": arm,
        "sheets": sheets,
        "phases": watch.generations(PLAY_PHASES),
        "bad_phase_lines": watch.bad_lines,
        "policy_requests": requests,
        "rescore": rescored,
        "workers_peak_mib": watch.workers_peak_mib,
        "steal_permille": round((stolen1 - stolen0) * 1000 / max(1, total1 - total0)),
    }
    if (out / "native-profile.json").is_file():
        result["profile"] = read_json(out / "native-profile.json")
    path, void = out / "generation-run.json", out / "generation-void.json"
    if done.returncode == 0 and path.is_file():
        result["record"] = read_json(path)
        problems = run_problems(stage.plan, result["record"])
        if problems:
            result["void"] = "; ".join(problems)[:600]
    else:
        reason = read_json(void)["reason"] if void.is_file() else "the launcher left no record"
        result["void"] = str(reason)[:600]
        result["tail"] = log.read_text(errors="replace")[-1500:]
    if "void" in result:
        result["attempts"] = attempts
    return result


# ---- the pairs ----


def pair_order(pair: int) -> tuple[str, str]:
    """Odd pairs play the native arm first (the cheap one, so a wrong setup shows early), even pairs the Showdown arm."""
    return (NATIVE, SHOWDOWN) if pair % 2 == 1 else (SHOWDOWN, NATIVE)


def run_name(pair: int, arm: str) -> str:
    return f"pair{pair}-{RUN_NAMES[arm]}"


def skipped_generations(plan: Mapping[str, Any], pair: int) -> int:
    """How far a pair's generations start past the checkpoints': a generation's games are drawn from its number, so both
    runs of a pair play the same games and every pair plays others."""
    return pair * int(plan["generations"]["cold"] + plan["generations"]["warm"])


def finished_pair(store: Store, pair: int) -> dict[str, dict[str, Any]] | None:
    """Both runs of a pair when both are finished and of one machine, else None."""
    runs = {arm: store.load(run_name(pair, arm)) for arm in ARMS}
    found = {arm: run for arm, run in runs.items() if run is not None}
    if len(found) < len(ARMS) or len({run["host"] for run in found.values()}) > 1:
        return None
    return found


def arms_to_run(store: Store, pair: int, host: str) -> list[str]:
    """The runs of a pair still to play here: none of a finished pair; a half pair of another machine starts again."""
    if finished_pair(store, pair) is not None:
        return []
    return [
        arm
        for arm in pair_order(pair)
        if (store.load(run_name(pair, arm)) or {}).get("host") != host
    ]


Run = Callable[[Stage, int, str], dict[str, Any]]


def play_run(
    stage: Stage,
    store: Store,
    pair: int,
    arm: str,
    host: str,
    run: Run,
    deadline: float,
    clock: Callable[[], float],
) -> None:
    """Plays one run and saves it; a void run is played once more if the time allows, then stops the test."""
    name = run_name(pair, arm)
    for attempt in range(1, ATTEMPTS + 1):
        if attempt > 1:
            require_time(deadline, PAIR_SECONDS / 2, f"a second attempt at {name}", clock)
        done = {**run(stage, pair, arm), "host": host, "pair": pair}
        if arm == NATIVE and "record" in done:
            share = routed_share(done["record"])
            if share > MAX_ROUTED_SHARE:
                raise Refused(
                    f"{name}: {float(share):.1%} of the native arm's games were routed to Showdown, above the "
                    f"{float(MAX_ROUTED_SHARE):.0%} allowed: the test would not measure the native arm"
                )
        if "void" not in done:
            store.save(name, done)
            print(f"{name}: finished", flush=True)
            return
        store.save(f"void-{name}-{attempt}-{host}", done)
        print(f"{name}: void, {done['void']}\n{done.get('tail', '')}", flush=True)
    raise Refused(f"{name} was void {ATTEMPTS} times, so the test stops")


def together_run(store: Store, pair: int) -> dict[str, Any] | None:
    """The run of a finished pair's games with both sheet regimes at the same time, when it was played on its machine."""
    run, first = store.load(run_name(pair, TOGETHER)), finished_pair(store, pair)
    same = run is not None and first is not None and run["host"] == first[NATIVE]["host"]
    return run if same else None


def play_together(
    stage: Stage,
    store: Store,
    pair: int,
    host: str,
    run: Run,
    deadline: float,
    clock: Callable[[], float],
) -> bool:
    """Plays a pair's games once more on the native arm, with both sheet regimes at the same time; whether it did.

    It never stops the test: after its pair it is left out when it may pass the deadline (the pair's native run is the
    estimate) or the pair is another machine's, and a void one is only reported. Before its pair the caller has looked at
    the time.
    """
    name, first = run_name(pair, TOGETHER), finished_pair(store, pair)
    needed, pairs_host = 0.0, host
    if first is not None:
        needed = sum(g["wall_ms"] for g in first[NATIVE]["record"]["generations"]) / 1000
        pairs_host = first[NATIVE]["host"]
    if (store.load(name) or {}).get("host") == pairs_host:
        return False
    if pairs_host != host or clock() + needed > deadline:
        print(f"{name} is left out")
        return False
    done = {**run(stage, pair, TOGETHER), "host": host, "pair": pair, "first": first is None}
    if "void" not in done and routed_share(done["record"]) > MAX_ROUTED_SHARE:
        done["void"] = "too many of its games were routed to Showdown"
    if "void" in done:
        store.save(f"void-{name}-{host}", done)
        print(f"{name}: void, {done['void']}\n{done.get('tail', '')}", flush=True)
        return False
    store.save(name, done)
    print(f"{name}: finished", flush=True)
    return True


def play_pairs(
    stage: Stage,
    store: Store,
    host: str,
    *,
    deadline: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
    run: Run = run_arm,
    pairs: Sequence[int] | None = None,
    after: Callable[[int], None] = lambda _pair: None,
) -> None:
    """Plays the plan's pairs (or only `pairs`) until they are done or the next one would not finish by the deadline, and
    with each the native run with both sheet regimes together. That one comes after the pair, so that a session that ends
    early has whole pairs; only in even pairs it comes first when there is time for both, so that a slow drift of the
    machine does not always count against the same way. `after` is called when one of a pair's runs was played.

    The longest pair played here is the estimate for the ones after it; before there is one, `PAIR_SECONDS` is.
    """
    longest = 0.0
    for pair in pairs or range(1, stage.plan["repeats"] + 1):
        arms = arms_to_run(store, pair, host)
        if not arms:
            print(f"pair {pair}: already finished")
            if play_together(stage, store, pair, host, run, deadline, clock):
                after(pair)
            continue
        needed = longest or PAIR_SECONDS
        if clock() + needed > deadline:
            print(f"pair {pair} is left out: it would pass the time limit. Run all again to add it")
            return
        if pair % 2 == 0 and clock() + 2 * needed <= deadline:
            play_together(stage, store, pair, host, run, deadline, clock)
        started = clock()
        for arm in arms:
            play_run(stage, store, pair, arm, host, run, deadline, clock)
        longest = max(longest, clock() - started)
        ratio = next(p["warm"] for p in pairs_of(store, stage.plan) if p["pair"] == pair)
        print(f"pair {pair}: warm ratio {ratio:.2f}, {longest / 60:.0f} minutes", flush=True)
        play_together(stage, store, pair, host, run, deadline, clock)
        after(pair)


#: The extra runs: the arm, how its launcher call differs from the pairs', and what they are called.
EXTRAS: dict[str, tuple[str, dict[str, Any], str]] = {
    PROCESSES_RUN: (
        SHOWDOWN,
        {"processes": MORE_PROCESSES},
        f"the Showdown run with {MORE_PROCESSES} processes",
    ),
    THREADS_RUN: (NATIVE, {"profile": MORE_THREADS_PROFILE}, "the native run with more threads"),
}


def play_extra(
    stage: Stage,
    store: Store,
    host: str,
    name: str,
    *,
    deadline: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
    run: Callable[..., dict[str, Any]] = run_arm,
) -> None:
    """One extra run, of the first pair's games on that pair's machine, with another setting of its arm.

    It is left out when it may pass the deadline or the first pair is another machine's, and a void one is only
    reported. The first pair's run of the same arm is the estimate of its time.
    """
    arm, setting, label = EXTRAS[name]
    first = finished_pair(store, 1)
    if store.load(name) is not None or first is None:
        return
    needed = sum(g["wall_ms"] for g in first[arm]["record"]["generations"]) / 1000
    if first[arm]["host"] != host or clock() + needed > deadline:
        print(f"{label} is left out")
        return
    done = run(stage, 1, arm, name=name, **setting)
    if "void" in done:
        print(f"{label} is void: {done['void']}")
        return
    store.save(name, {**done, "host": host, "pair": 1})
    print(f"{label}: finished", flush=True)


def extra_run(store: Store, name: str) -> dict[str, Any] | None:
    """An extra run, when it was played on the first pair's machine."""
    more, first = store.load(name), finished_pair(store, 1)
    same = more is not None and first is not None and more["host"] == first[NATIVE]["host"]
    return more if same else None


# ---- the figures ----


def cold_fixed(record: Mapping[str, Any], key: str) -> int:
    """What the cold generation costs beyond its games at the warm median cost per game, in whole ms (rounded up)."""
    cold, *warm = record["generations"]
    median: Fraction = statistics.median(Fraction(g[key], g["games"]) for g in warm)
    return max(0, math.ceil(Fraction(cold[key]) - median * int(cold["games"])))


def rates(plan: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Fraction]:
    """Decisions per ms of CPU: the warm generations, the cold one, and a run of the plan's planned length.

    The planned run is one cold generation, the rest at the warm mean, and one more cold fixed cost for every restart,
    as the window verdict computes it.
    """
    gens = record["generations"]
    cold, *warm = gens
    length = plan["planned_run_generations"]
    decisions, cpu = sum(g["decisions"] for g in warm), sum(g["cpu_ms"] for g in warm)
    wall = Fraction(sum(g["wall_ms"] for g in gens), len(gens))
    restarts = length * wall // (plan["restart_hours"] * MS_PER_HOUR)
    planned_decisions = cold["decisions"] + Fraction((length - 1) * decisions, len(warm))
    planned_cpu = (
        cold["cpu_ms"]
        + Fraction((length - 1) * cpu, len(warm))
        + restarts * cold_fixed(record, "cpu_ms")
    )
    return {
        "warm": Fraction(decisions, cpu),
        "cold": Fraction(cold["decisions"], cold["cpu_ms"]),
        "amortised": planned_decisions / planned_cpu,
    }


def pairs_of(store: Store, plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The native-over-Showdown ratios of every finished pair."""
    out = []
    for pair in range(1, plan["repeats"] + 1):
        runs = finished_pair(store, pair)
        if runs is None:
            continue
        native, showdown = (rates(plan, runs[arm]["record"]) for arm in (NATIVE, SHOWDOWN))
        ratios = {key: round(float(native[key] / showdown[key]), 4) for key in native}
        out.append({"pair": pair, "host": runs[NATIVE]["host"], **ratios})
    return out


def interval(values: Sequence[float]) -> dict[str, Any]:
    """The geometric mean of the pairs' ratios and its 95% interval (Student's t on the logarithms; none for one pair).

    The pairs play different games, so the interval covers the machine's noise and the choice of games together.
    """
    if not values:
        return {"pairs": 0}
    logs = [math.log(v) for v in values]
    mean = statistics.fmean(logs)
    out: dict[str, Any] = {"pairs": len(values), "ratio": round(math.exp(mean), 3)}
    if len(values) > 1:
        half = T95[len(values) - 1] * statistics.stdev(logs) / math.sqrt(len(values))
        out["low"] = round(math.exp(mean - half), 3)
        out["high"] = round(math.exp(mean + half), 3)
    return out


def arm_figures(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One arm over its warm generations (the cold rate apart): rates, CPU per game, and the CPU by process role."""
    warm = [g for run in runs for g in run["record"]["generations"][1:]]
    games, decisions = sum(g["games"] for g in warm), sum(g["decisions"] for g in warm)
    cpu, wall = sum(g["cpu_ms"] for g in warm), sum(g["wall_ms"] for g in warm)
    cold = [run["record"]["generations"][0] for run in runs]
    cold_rate = Fraction(sum(g["decisions"] for g in cold), sum(g["cpu_ms"] for g in cold))
    roles: dict[str, list[int]] = {}
    for run in runs:
        for row in run["record"].get("startup", {}).get("roles", []):
            roles.setdefault(row["role"], []).append(row["warm_cpu_ms"])
    return {
        "setting": runs[0]["record"]["setting"],
        "decisions_per_core_hour": round(decisions * MS_PER_HOUR / cpu),
        "cold_decisions_per_core_hour": round(cold_rate * MS_PER_HOUR),
        "cpu_ms_per_decision": round(cpu / decisions, 3),
        "cpu_ms_per_game": round(cpu / games, 1),
        "games_per_hour": round(games * MS_PER_HOUR / wall),
        "mean_busy_cores": round(cpu / wall, 2),
        "warm_role_cpu_ms": {k: round(statistics.fmean(v)) for k, v in sorted(roles.items())},
    }


def thread_figures(store: Store) -> dict[str, Any] | None:
    """The native arm at both thread counts on the same games and machine; None without the extra run."""
    more, first = extra_run(store, THREADS_RUN), finished_pair(store, 1)
    if more is None or first is None:
        return None
    keys = ("decisions_per_core_hour", "games_per_hour", "mean_busy_cores")
    figures = [arm_figures([run]) for run in (first[NATIVE], more)]
    return {str(found["setting"]): {key: found[key] for key in keys} for found in figures}


def regimes_used(run: Mapping[str, Any]) -> str | None:
    """How a native run played the two sheet regimes, as the launcher wrote it down from the environment it ran in. None
    when it wrote nothing: a run that is not held to a settings file, or a Showdown run."""
    found = run.get("profile", {}).get("environment", {}).get(REGIMES_ENV)
    return None if found is None else str(found)


def together_problem(apart: Mapping[str, Any], together: Mapping[str, Any]) -> str | None:
    """Why the two native runs of a pair do not show what the setting does, or None. The names must be as asked, and in
    every generation the workers must have sent fewer batches together: that is what the setting is for, and without it
    the second run would be the first one again."""
    named = [regimes_used(run) for run in (apart, together)]
    if named != ["apart", "together"]:
        return f"the runs were recorded as {named[0]} and {named[1]}, not as apart and together"
    sent = [list(run.get("policy_requests", [])) for run in (apart, together)]
    whole = len(sent[0]) == len(sent[1]) == len(apart["record"]["generations"])
    if not whole or any(b >= a for a, b in zip(*sent, strict=True)):
        return f"the workers sent {sent[1]} batches together and {sent[0]} apart, not fewer in every generation"
    return None


def together_figures(store: Store, plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """Both sheet regimes at the same time against one after the other, on the native arm: per pair, the same games on the
    same machine. `games_per_hour` and `decisions_per_core_hour` are ratios of the warm generations, above 1 when together
    is better, over the pairs and in `pairs` one by one. `policy_requests` are the batches the workers sent in a warm
    generation. The memory is that of all workers added up, the highest of any run. Only `refused`, with the reason, when a pair does not show the setting at work. None
    before there is such a run."""
    apart, together = list[dict[str, Any]](), list[dict[str, Any]]()
    for number in range(1, plan["repeats"] + 1):
        pair, run = finished_pair(store, number), together_run(store, number)
        if pair is None or run is None:
            continue
        problem = together_problem(pair[NATIVE], run)
        if problem is not None:
            return {"refused": f"pair {number}: {problem}"}
        apart.append(pair[NATIVE])
        together.append(run)
    if not together:
        return None
    keys = ("games_per_hour", "decisions_per_core_hour")
    each = [
        {"pair": b["pair"], "together_first": b["first"]}
        | {key: round(arm_figures([b])[key] / arm_figures([a])[key], 4) for key in keys}
        for a, b in zip(apart, together, strict=True)
    ]
    sides = {"apart": apart, "together": together}
    peaks = {
        side: [run.get("workers_peak_mib") or 0 for run in runs] for side, runs in sides.items()
    }
    return {
        **{key: interval([row[key] for row in each]) for key in keys},
        "pairs": each,
        "policy_requests": {
            side: round(statistics.fmean(n for run in runs for n in run["policy_requests"][1:]))
            for side, runs in sides.items()
        },
        "workers_peak_mib": {side: max(found) or None for side, found in peaks.items()},
        "phases": native_phases(together),
    }


def clock_figures(store: Store, plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """Games per hour on the clock of every setting that was timed, and the faster native setting against the faster
    Showdown one; None before a pair is finished. A setting of an extra run was timed once, on the first pair's games."""
    pairs = [finished_pair(store, p["pair"]) or {} for p in pairs_of(store, plan)]
    if not pairs:
        return None
    rows: dict[str, list[dict[str, Any]]] = {}
    for arm, name in ((NATIVE, THREADS_RUN), (SHOWDOWN, PROCESSES_RUN)):
        more = extra_run(store, name)
        timed = [[pair[arm] for pair in pairs]] + ([[more]] if more is not None else [])
        keys = ("setting", "games_per_hour", "mean_busy_cores", "decisions_per_core_hour")
        rows[arm] = [
            {"runs": len(runs), "extra": index > 0} | {key: arm_figures(runs)[key] for key in keys}
            for index, runs in enumerate(timed)
        ]
    best = {arm: max(rows[arm], key=lambda row: float(row["games_per_hour"])) for arm in ARMS}
    return {
        "native": rows[NATIVE],
        "showdown": rows[SHOWDOWN],
        "best_native_setting": best[NATIVE]["setting"],
        "best_showdown_setting": best[SHOWDOWN]["setting"],
        "best_native_over_best_showdown": round(
            best[NATIVE]["games_per_hour"] / best[SHOWDOWN]["games_per_hour"], 2
        ),
    }


def micro_batch_note() -> str:
    return (
        f"The learner takes each minibatch in parts of {LEARNER_MICRO_BATCH} decisions, to stay within the GPU's memory. "
        "The training seconds here are therefore no figure for a real run, which may take larger parts and be faster. "
        "An earlier result without `micro_batch` was made with whole minibatches: its training seconds, and the weights "
        "its runs played with, are not directly comparable with these."
    )


def audit_note(learner: Mapping[str, Any]) -> str | None:
    """What the full tensor audit of a run's first generations costs, from the training loop's own generations."""
    audits = [
        g["audit"]
        for machine in learner.values()
        for g in (machine or {}).get("generations", [])
        if g.get("audit") and g["audit"]["mode"] == "full"
    ]
    checked = sum(a["checked"] for a in audits)
    if not checked:
        return None
    each = sum(a["ms"] for a in audits) / checked
    return (
        "The native arm was measured with the sampled audit, as a long run plays. A run's first five generations audit every "
        f"decision: the digests took {each:.1f} ms for each decision checked, added up over the writers, which work at the same "
        "time. Building a sheet block once more for an audited decision is timed with the other blocks."
    )


def native_timers(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Seconds per warm native generation, added up over the writers: the audit's digests, and building the played sheet
    blocks again."""
    warm = [g for run in runs for g in run["record"]["generations"][1:]]
    if not warm:
        return None
    per = 1000 * len(warm)
    return {
        "audit_digest_seconds": round(sum(g.get("audit_ms", 0) for g in warm) / per, 1),
        "sheet_rebuild_seconds": round(sum(g.get("audit_sheet_ms", 0) for g in warm) / per, 1),
        "note": "Both add up over the writers, which work at the same time, so they are not time on the clock. "
        "The rebuild is a part of what the opponent's sheet costs. The blocks built during play and the larger "
        "network input are not in it: the full sheet cost is not measured here, a session of its own measures it.",
    }


def native_phases(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The mean seconds, GPU use and (where it was noted) processor load of each phase of a warm native generation, and
    what no phase of the play covers."""
    seconds: dict[str, list[float]] = {}
    used: dict[str, list[float]] = {}
    busy: dict[str, list[float]] = {}
    count = 0
    for run in runs:
        generations, found = run["record"]["generations"], run.get("phases", [])
        if len(found) != len(generations):
            continue  # a phase log that lost a line is not read
        for generation, phases in list(zip(generations, found, strict=True))[1:]:
            count += 1
            outside = generation["wall_ms"] / 1000 - phases[PLAY_PHASES[1]]["seconds"]
            for name, cost in {**phases, "outside": {"seconds": outside}}.items():
                seconds.setdefault(name, []).append(cost["seconds"])
                if cost.get("gpu_percent") is not None:
                    used.setdefault(name, []).append(cost["gpu_percent"])
                if cost.get("cpu_percent") is not None:
                    busy.setdefault(name, []).append(cost["cpu_percent"])
    if not count:
        return None
    return {
        name: {
            "seconds": round(sum(values) / count, 1),
            "gpu_percent": round(statistics.fmean(used[name])) if name in used else None,
            **({"cpu_percent": round(statistics.fmean(busy[name]))} if name in busy else {}),
        }
        for name, values in seconds.items()
    }


def size_note(config: Mapping[str, Any]) -> str:
    """The size of the generations played, and what a smaller one than a training run's does to the figures."""
    generation = config["generation"]
    games = generation["games"] + sum(b["games"] for b in generation["baseline_games"])
    return (
        f"Each generation has {games} games. A training run's has more, and what a generation costs whatever its size then "
        "weighs less. That cost differs between the arms, so in a real run the ratio may be higher or lower than here."
    )


def input_facts(config: Mapping[str, Any]) -> dict[str, Any]:
    """The encoder options the test ran with, and what a reader must know about them."""
    options = sorted(config["model"]["encoder"].get("options", {}))
    notes = [f"What the network reads besides the public model's inputs: {', '.join(options)}."]
    if "candidate_features" not in options:
        notes.append(
            "Damage features (candidate_features) are not included: training with them will be slower than this."
        )
    if "history_facts" in options:
        notes.append(
            "history_facts still has small known reading errors. They are the same in both arms and do not matter for speed."
        )
    return {"encoder_options": options, "notes": notes}


GENERATION_FIELDS = (
    "games",
    "native_games",
    "decisions",
    "cpu_ms",
    "wall_ms",
    "audit_ms",
    "audit_sheet_ms",
)


def summarise(store: Store, plan: Mapping[str, Any], commit: str) -> dict[str, Any]:
    """The one JSON the notebook prints, from what the results directory holds."""
    pairs = pairs_of(store, plan)
    finished = [finished_pair(store, p["pair"]) or {} for p in pairs]
    by_arm = {arm: [pair[arm] for pair in finished] for arm in ARMS}
    by_arm[TOGETHER] = [run for p in pairs if (run := together_run(store, p["pair"])) is not None]
    native = [*by_arm[NATIVE], *by_arm[TOGETHER]]
    routed = [round(routed_share(run["record"]) * 1_000_000) for run in native]
    saved = {kind: store.names(f"{kind}-") for kind in ("machine", "learner", "void")}
    return {
        "format": FORMAT,
        "label": LABEL,
        "commit": commit,
        "plan": {"pairs": plan["repeats"], **plan["generations"]},
        "ratio": {key: interval([p[key] for p in pairs]) for key in ("warm", "amortised", "cold")},
        "amortised_generations": plan["planned_run_generations"],
        "routed_share_ppm": max(routed, default=None),
        "pairs": pairs,
        "arms": {arm: arm_figures(runs) for arm, runs in by_arm.items() if runs},
        "clock": clock_figures(store, plan),
        "native_threads": thread_figures(store),
        "more_threads_rescore": (extra_run(store, THREADS_RUN) or {}).get("rescore", []),
        "both_regimes_together": together_figures(store, plan),
        "native_timers": native_timers(by_arm[NATIVE]),
        "native_phases": native_phases(by_arm[NATIVE]),
        "bad_phase_lines": sum(run.get("bad_phase_lines", 0) for run in native),
        "native_profile": profile_facts(native),
        "generation_fields": list(GENERATION_FIELDS),
        "runs": [
            {
                "pair": run["pair"],
                "arm": arm,
                "steal_permille": run["steal_permille"],
                "sheets": run["sheets"],
                "regimes": regimes_used(run),
                "policy_requests": run.get("policy_requests", []),
                "rescore": run.get("rescore", []),
                "generations": [
                    [g.get(field) for field in GENERATION_FIELDS]
                    for g in run["record"]["generations"]
                ],
            }
            for arm, runs in by_arm.items()
            for run in runs
        ],
        "machines": {n.removeprefix("machine-"): store.load(n) for n in saved["machine"]},
        "learner": {n.removeprefix("learner-"): store.load(n) for n in saved["learner"]},
        "void": {n: (store.load(n) or {}).get("void") for n in saved["void"]},
        "void_attempts": {n: (store.load(n) or {}).get("attempts", []) for n in saved["void"]},
    }


def profile_facts(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The settings file each native run was held to, and how its machine differed (the service command and the files'
    hashes stay in the run's own file)."""
    kept = ("name", "sha256", "machine", "differs", "environment")
    found = [{key: run["profile"][key] for key in kept} for run in runs if "profile" in run]
    return [facts for index, facts in enumerate(found) if facts not in found[:index]]


NOT_COVERED = (
    "The interval does not cover another machine, other weights, another size of generation, or the step to a run of "
    "many generations."
)


def clock_lines(clock: Mapping[str, Any]) -> list[str]:
    """Games per hour of each setting, and plainly which arm is faster on the clock, each with its faster setting."""
    ratio = clock["best_native_over_best_showdown"]
    lines = ["2. TIME ON THE CLOCK, on this machine:"]
    for name, unit in (("native", "threads"), ("Showdown", "processes")):
        lines += [
            f"   {name}, {row['setting']} {unit}: {row['games_per_hour']:,} games per hour, {row['mean_busy_cores']} cores "
            "busy" + (" (one run, on the first pair's games)" if row["extra"] else "")
            for row in clock[name.lower()]
        ]
    best = f"Showdown with {clock['best_showdown_setting']} processes"
    native = f"The native arm with {clock['best_native_setting']} threads"
    if ratio > 1:
        lines.append(f"   {native} is FASTER on the clock: {ratio} times {best}.")
    elif ratio < 1:
        lines.append(f"   {native} is SLOWER on the clock: {ratio} times {best}.")
    else:
        lines.append(f"   {native} is as fast on the clock as {best}.")
    if len(clock["showdown"]) == 1:
        lines.append(
            f"   Showdown was not timed with {MORE_PROCESSES} processes, which is usually faster: "
            + ("this flatters the native arm." if ratio > 1 else "it would be faster still.")
        )
    if len(clock["native"]) == 1:
        lines.append("   The native arm was not timed with more threads.")
    return lines


def together_line(found: Mapping[str, Any]) -> str:
    """How the native arm does with both sheet regimes at the same time, against one after the other."""
    if "refused" in found:
        return f"3. BOTH SHEET REGIMES AT ONCE: not compared. {found['refused']}."
    clock, cpu, peak = (
        found[key] for key in ("games_per_hour", "decisions_per_core_hour", "workers_peak_mib")
    )
    pairs = ", ".join(
        f"{row['games_per_hour']:.2f} (together {'first' if row['together_first'] else 'last'})"
        for row in found["pairs"]
    )
    span = f" (95% interval {clock['low']} to {clock['high']})" if "low" in clock else ""
    memory = (
        f"; its workers took {peak['together']} MiB, not {peak['apart']}"
        if all(peak.values())
        else ""
    )
    return (
        f"3. BOTH SHEET REGIMES AT ONCE, native arm: {clock['ratio']} times the games per hour{span} and {cpu['ratio']} times "
        f"the decisions per core-hour of one regime after the other{memory}.\n   Games per hour, pair by pair: {pairs}."
    )


def headline(result: Mapping[str, Any]) -> str:
    """The result in plain lines: the processor time first, then the time on the clock, then what goes beyond them."""
    warm, cold, amortised = (result["ratio"][key] for key in ("warm", "cold", "amortised"))
    if not warm["pairs"]:
        return "No pair finished, so there is no result yet."
    arms = {arm: result["arms"][arm]["decisions_per_core_hour"] for arm in ARMS}
    span = f", 95% interval {warm['low']} to {warm['high']}" if "low" in warm else ", no interval"
    return "\n".join(
        [
            "1. PROCESSOR TIME, decisions per CPU core-hour in warm generations:",
            f"   native {arms[NATIVE]:,}, Showdown {arms[SHOWDOWN]:,}. The native arm makes {warm['ratio']} times as many "
            f"({warm['pairs']} of {result['plan']['pairs']} pairs{span}).",
            f"   {NOT_COVERED}"
            if "low" in warm
            else "   One pair says nothing about how much this varies.",
            *clock_lines(result["clock"]),
            *([together_line(together)] if (together := result["both_regimes_together"]) else []),
            f"Apart from that, in processor time: {cold['ratio']} times in the cold first generation, {amortised['ratio']} "
            f"times over a run of {result['amortised_generations']} generations.",
            f"This is {LABEL}.",
        ]
    )


def is_complete(store: Store, plan: Mapping[str, Any]) -> bool:
    return all(finished_pair(store, pair) for pair in range(1, plan["repeats"] + 1))
