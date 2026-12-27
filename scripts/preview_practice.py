"""The Team Preview practice experiment on a rented Colab machine (standard library only).

`notebooks/preview-practice.ipynb` clones the repository at a pinned commit and imports this module before anything of the project is
installed. The games are played by an OLDER checkout: the frozen network and the engine build it was trained on. This module

* packs the network and the evaluation teams into one file on the owner's machine (`pack`, below);
* checks that file, the machine and every pin before a game, and refuses in plain words;
* builds the older checkout from public sources, puts this commit's driver into it and starts it there as a separate process;
* copies the finished lines to the owner's Drive while it runs, so a later session goes on where an earlier one stopped;
* keeps count of the machine hours, so that no session goes past the limit of compute units;
* makes a tiny random network and a handful of games for the smoke, which needs no file of the owner's.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

from scripts import native_profile as base
from scripts import speed_test as st

Refused = base.Refused

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "config/experiments/preview-practice.json"
SCRIPT = "packages/team-dataset/scripts/preview-practice.ts"
#: The driver's own folders. Every other file it imports is the older checkout's.
OWN_FOLDER = re.compile(r"packages/team-dataset/src/preview-[^/]+/")
#: The folder in the owner's Drive, and the file the owner uploads into it.
DRIVE_FOLDER = "areneon-preview-practice"
PACK_NAME = "preview-practice-weights.zip"
MANIFEST = "manifest.json"
#: The one command that makes the file, run in the owner's clone of the repository, and where it looks by itself.
PACK_COMMAND = "uv run --no-sync python scripts/preview_practice.py pack"
RUN_DIR = ".tmp/runs/l1/public-l1-lineage-001"
DATASETS = ".tmp/datasets"
FEATURE_SET = "probe-outcome/1"

#: Memory of one game process with its policy worker, and what the system keeps.
GIB_PER_PROCESS = 1.6
GIB_FOR_SYSTEM = 4
COMFORTABLE_VCPUS = 12
EXIT_STOPPED = 75
#: The limit of the whole experiment, in Colab compute units.
UNIT_LIMIT = 50.0
SYNC_SECONDS = 120
#: Copies to Drive that may fail one after another (about half an hour) before the games are stopped.
MOST_FAILED_COPIES = 15


@dataclass(frozen=True)
class Limits:
    vcpus: int
    ram_gib: float
    disk_gib: float


FULL_LIMITS = Limits(vcpus=8, ram_gib=20, disk_gib=15)
SMOKE_LIMITS = Limits(vcpus=2, ram_gib=6, disk_gib=8)


def read_json(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_whole(path: Path, text: str) -> None:
    """Writes a file under another name first, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    partial.replace(path)


# ---- the commands of a session, and what is said when one fails ----


@dataclass
class Steps:
    """Runs a session's commands. What they write is shown as it comes and added to one log, and a failure raises
    `CommandFailed` with the last of it."""

    log: Path
    #: The words that stand for this machine's folders in what is sent back.
    places: Mapping[str, Path] = field(default_factory=dict)
    #: Where the log goes when a command fails; the smoke has no such folder.
    results: Results | None = None

    def run(self, step: base.Step, tick: Callable[[], None] | None = None) -> str:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as log:
            log.write(f"== {step.name}\n")
        return st.logged(self.log, tick)(step)

    def shell(self, name: str) -> base.Runner:
        """A runner for commands whose output is an answer: it is returned, and only their errors are shown and logged."""

        def run(argv: Sequence[str]) -> str:
            with tempfile.TemporaryDirectory() as folder:
                answer = Path(folder) / "answer"
                program = 'answer="$1"; shift; exec "$@" >"$answer"'
                self.run(base.Step(name, ("sh", "-c", program, "sh", str(answer), *argv)))
                return answer.read_text()

        return run


def failure_facts(step: str, error: Exception, places: Mapping[str, Path]) -> dict[str, Any]:
    """Why a step failed: the last lines of its command first, then exit status, minutes and name. Without a command, the
    error itself. `places` gives the words that stand for this machine's folders."""
    if isinstance(error, st.CommandFailed):
        facts: dict[str, Any] = {
            "last_output": error.last or "it wrote nothing",
            "exit_status": error.status,
            "minutes": round(error.seconds / 60, 1),
            "step": error.name,
        }
    else:
        facts = {"error": st.shortened(f"{type(error).__name__}: {error}"), "step": step}
    hidden = sorted({**places, "~": Path.home()}.items(), key=lambda item: -len(str(item[1])))
    for word, path in hidden:
        for key in ("last_output", "error"):
            if key in facts and path != Path("/"):
                facts[key] = facts[key].replace(str(path), word)
    return facts


def say_failure(facts: Mapping[str, Any]) -> None:
    print("STOPPED. Why, in the last lines of what failed:")
    print(facts.get("last_output") or facts["error"])
    if "exit_status" in facts:
        print(f"exit status {facts['exit_status']} after {facts['minutes']} minutes")
    print("step:", facts["step"], flush=True)


def keep_failure(step: str, error: Exception, steps: Steps, pause: float = 30) -> dict[str, Any]:
    """Says why a step failed, and copies the log to the results folder before anything is deleted. Returns the facts for the
    printed result. Nothing that goes wrong here hides the reason."""
    facts, results = failure_facts(step, error, steps.places), steps.results
    say_failure(facts)
    if results is None:
        return facts
    name = f"failed-{time.strftime('%Y%m%d-%H%M%S')}"
    facts["log"] = None
    try:
        retried(
            lambda: st.keep_evidence(steps.log.parent, results.folder / name, [steps.log]),
            "the log",
            attempts=4,
            pause=pause,
        )
        if steps.log.is_file():
            facts["log"] = f"{results.folder.name}/{name}/{steps.log.name}"
            print("The whole log is in the results folder:", facts["log"])
    except Refused as exc:
        print(exc)
    return facts


def print_result(result: Mapping[str, Any]) -> None:
    """The block the owner copies. A failure keeps its order: the reason comes first."""
    print("=== RESULT JSON BEGIN ===")
    print(json.dumps(result, separators=(",", ":")))
    print("=== RESULT JSON END ===", flush=True)


def retried(action: Callable[[], object], what: str, attempts: int = 10, pause: float = 30) -> None:
    """Writes to the results folder, tried again for a few minutes when Drive refuses."""
    for attempt in range(1, attempts + 1):
        try:
            action()
            return
        except OSError as exc:
            print(
                f"{what} could not be saved ({exc.strerror or exc}), attempt {attempt} of {attempts}"
            )
            if attempt < attempts:
                time.sleep(pause)
    raise Refused(f"{what} could not be saved in the results folder")


# ---- the file the owner uploads ----


def checkpoint_name(checkpoint: str) -> str:
    return f"checkpoints/{checkpoint}.safetensors"


def pack(design: Mapping[str, Any], run_dir: Path, datasets: Path, out: Path) -> dict[str, str]:
    """Writes the two checkpoints, the run config and the evaluation datasets to one zip file, with the SHA-256 of each."""
    if "private-data" in {part for p in (run_dir, datasets, out) for part in p.resolve().parts}:
        raise Refused("nothing under the private folder is ever packed")
    sources = {"run-config.json": run_dir / "run-config.json"}
    for role in ("preview", "battle"):
        name = checkpoint_name(design["pair"][role])
        sources[name] = run_dir / name
    for half in design["halves"]:
        directory = datasets / half["dataset_id"]
        if read_json(directory / MANIFEST).get("data_class") != "synthetic":
            raise Refused(f"{half['dataset_id']} is not a synthetic dataset")
        for path in sorted(p for p in directory.iterdir() if p.is_file()):
            sources[f"datasets/{half['dataset_id']}/{path.name}"] = path
    hashes = {name: sha256_file(path) for name, path in sources.items()}
    check_checkpoints(design, hashes)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST, json.dumps({"files": hashes}, indent=1, sort_keys=True))
        for name, path in sources.items():
            archive.write(path, name)
    partial.replace(out)
    return hashes


def check_checkpoints(design: Mapping[str, Any], hashes: Mapping[str, str]) -> None:
    """A checkpoint's name is the SHA-256 of its bytes, so the design's ids are also the file hashes."""
    for role in ("preview", "battle"):
        checkpoint = design["pair"][role]
        if hashes.get(checkpoint_name(checkpoint)) != checkpoint:
            raise Refused(f"the {role} checkpoint is missing or is not the one the design names")


def unpack(design: Mapping[str, Any], archive: Path, to: Path) -> Path:
    """Unpacks the owner's file onto the runtime's own disk and checks every file against its hash."""
    if not archive.is_file():
        raise Refused(
            f"{archive.name} is not in the folder {DRIVE_FOLDER}. Make it on your own machine, in your clone of the repository, with "
            f"`{PACK_COMMAND}`, upload it there, then choose Run all again"
        )
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as opened:
            hashes: dict[str, str] = json.loads(opened.read(MANIFEST))["files"]
            if sorted(opened.namelist()) != sorted([MANIFEST, *hashes]):
                raise Refused(f"{archive.name} holds other files than its list names")
            for name in hashes:
                parts = PurePosixPath(name).parts
                if name.startswith("/") or ".." in parts:
                    raise Refused(f"{archive.name} names a file outside its folder")
                opened.extract(name, to)
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise Refused(
            f"{archive.name} cannot be read: the upload may be cut short. Upload it again"
        ) from exc
    for name, expected in hashes.items():
        if sha256_file(to / name) != expected:
            raise Refused(f"{name} does not match its hash: upload {archive.name} again")
    check_checkpoints(design, hashes)
    return to


def forget(path: Path) -> None:
    """Deletes the weights: the uploaded file or an unpacked copy."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


# ---- the machine ----


def read_machine(where: Path) -> dict[str, Any]:
    return {
        "vcpus": base.vcpu_count(),
        "cpu": base.cpu_model(Path("/proc/cpuinfo").read_text()),
        "ram_gib": base.meminfo_gib(Path("/proc/meminfo").read_text()),
        "disk_free_gib": round(shutil.disk_usage(where).free / (1 << 30), 1),
    }


def check_machine(machine: Mapping[str, Any], limits: Limits) -> list[str]:
    """Refuses a machine under the limits; returns warnings that do not stop the run."""
    wanted = (
        ("vCPUs", "vcpus", limits.vcpus),
        ("memory (GiB)", "ram_gib", limits.ram_gib),
        ("free disk (GiB)", "disk_free_gib", limits.disk_gib),
    )
    short = [
        f"{what}: this runtime has {machine[key]}, the run needs at least {need}"
        for what, key, need in wanted
        if machine[key] < need
    ]
    if short:
        raise Refused("; ".join(short) + ". Pick an L4 runtime (Runtime > Change runtime type)")
    if machine["vcpus"] < COMFORTABLE_VCPUS:
        return [
            f"{machine['vcpus']} vCPUs: the run works but takes longer than on {COMFORTABLE_VCPUS}"
        ]
    return []


def process_count(machine: Mapping[str, Any]) -> int:
    """One game process for each vCPU, as far as the memory goes."""
    by_memory = int((machine["ram_gib"] - GIB_FOR_SYSTEM) / GIB_PER_PROCESS)
    return max(1, min(int(machine["vcpus"]), by_memory))


def machine_name(path: Path) -> str:
    """A name for this machine, made once and kept on its own disk."""
    if not path.is_file():
        path.write_text(uuid.uuid4().hex[:12])
    return path.read_text().strip()


# ---- the older checkout that plays ----


def fetch_code(design: Mapping[str, Any], to: Path, url: str, run: base.Runner) -> Path:
    """The commit the network was trained with, and the engine commit it names, from the public repository."""
    commit = design["code_commit"]
    if not (to / ".git").is_dir():
        to.mkdir(parents=True, exist_ok=True)
        run(["git", "init", "-q", str(to)])
        run(["git", "-C", str(to), "remote", "add", "origin", url])
    run(["git", "-C", str(to), "fetch", "-q", "--depth", "1", "origin", commit])
    run(["git", "-C", str(to), "checkout", "-q", "FETCH_HEAD"])
    module = ["submodule", "-q", "update", "--init", "--depth", "1", "vendor/pokemon-showdown"]
    run(["git", "-C", str(to), *module])
    found = run(["git", "-C", str(to), "rev-parse", "HEAD", "HEAD:vendor/pokemon-showdown"]).split()
    if found != [commit, design["showdown_commit"]]:
        raise Refused("the older checkout is not at the design's commit and engine commit")
    return to


def install_steps(code: Path, node_bin: Path) -> list[base.Step]:
    path = f"{node_bin}:{os.environ.get('PATH', '')}"
    env = {"PATH": path, "COREPACK_ENABLE_DOWNLOAD_PROMPT": "0"}
    python = (
        sys.executable,
        "-m",
        "uv",
        "sync",
        "--frozen",
        "--no-dev",
        "--all-packages",
        "--python",
        "3.12",
    )
    return [
        base.Step("the package index", ("apt-get", "update", "-qq")),
        base.Step("system packages", ("apt-get", "install", "-y", "-qq", "make", "xz-utils")),
        base.Step("pnpm through corepack", ("corepack", "enable"), str(code), env),
        base.Step("uv", (sys.executable, "-m", "pip", "install", "-q", "uv")),
        base.Step("the policy worker's Python (CPU torch)", python, str(code)),
        base.Step("node packages", ("pnpm", "install", "--frozen-lockfile"), str(code), env),
        base.Step("the pinned Showdown build", ("make", "showdown"), str(code), env),
    ]


def install(code: Path, steps: Steps) -> Path:
    """Installs what the older checkout needs; a second call on the same runtime reuses it. Returns Node's directory."""
    marker = code / ".tmp/preview-practice-installed.json"
    if marker.is_file():
        print("already installed on this runtime")
        return Path(read_json(marker)["node_bin"])
    node_bin = base.install_node(code, code / ".tmp/node", steps.shell("Node"))
    base.execute(install_steps(code, node_bin), steps.run)
    write_whole(marker, json.dumps({"node_bin": str(node_bin)}))
    return node_bin


class DriverFiles(NamedTuple):
    #: Copied from this commit.
    own: list[str]
    #: Imported by those from the older checkout.
    older: list[str]


def driver_files(root: Path) -> DriverFiles:
    """The driver's script and all it imports, found by following the imports."""
    own, older, waiting = set[str](), set[str](), [SCRIPT]
    while waiting:
        name = waiting.pop()
        if name in own:
            continue
        own.add(name)
        source = (root / name).read_text(encoding="utf-8")
        for target in re.findall(r'(?:from|import)\s*\(?"(\.[^"]+)"', source):
            found = os.path.normpath(f"{os.path.dirname(name)}/{target}")
            if OWN_FOLDER.match(found):
                waiting.append(found)
            else:
                older.add(found)
    return DriverFiles(sorted(own), sorted(older))


def place_driver(root: Path, code: Path) -> None:
    """Puts this commit's driver into the older checkout. Nothing else of that checkout changes."""
    files = driver_files(root)
    if absent := [name for name in files.older if not (code / name).is_file()]:
        raise Refused(f"the older checkout lacks what the driver imports: {', '.join(absent)}")
    for folder in (code / "packages/team-dataset/src").glob("preview-*/"):
        shutil.rmtree(folder)
    for name in files.own:
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, code / name)


def worker_python(code: Path) -> Path:
    """The policy worker's Python with one thread: the game processes already fill the cores."""
    script = code / ".tmp/worker-python.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    python = code / ".venv/bin/python"
    script.write_text(f'#!/bin/sh\nOMP_NUM_THREADS=1 MKL_NUM_THREADS=1 exec "{python}" "$@"\n')
    script.chmod(0o755)
    return script


# ---- the results in the owner's Drive ----


def identity(root: Path) -> str:
    """Names the results folder: another design or another driver never goes on from older lines."""
    digest = hashlib.sha256((root / DESIGN).read_bytes())
    for name in driver_files(root).own:
        digest.update(name.encode() + b"\0" + (root / name).read_bytes())
    return f"run-{digest.hexdigest()[:12]}"


class Results:
    """The folder of one run: the lines the driver writes, the hours of each session, the result."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def restore(self, local: Path) -> None:
        """Brings the lines of earlier sessions to this runtime, unless it already has as many."""
        local.parent.mkdir(parents=True, exist_ok=True)
        kept = self.folder / local.name
        stored = kept.stat().st_size if kept.is_file() else 0
        if stored > (local.stat().st_size if local.is_file() else 0):
            shutil.copyfile(kept, local)

    def keep(self, local: Path) -> None:
        """Copies the lines to the folder, whole or not at all."""
        if local.is_file():
            partial = self.folder / f"{local.name}.partial"
            shutil.copyfile(local, partial)
            partial.replace(self.folder / local.name)

    def record_hours(self, session: str, hours: float, units_per_hour: float) -> None:
        text = json.dumps(
            {"session": session, "hours": round(hours, 4), "units_per_hour": units_per_hour}
        )
        write_whole(self.folder / f"session-{session}.json", text)

    def sessions(self) -> list[dict[str, Any]]:
        return [read_json(path) for path in sorted(self.folder.glob("session-*.json"))]

    def units(self) -> float:
        """The units of every session so far, by its hours and its assumed rate: Colab tells a notebook no balance."""
        return math.fsum(s["hours"] * s["units_per_hour"] for s in self.sessions())


def kept_units(results: Results) -> dict[str, int] | None:
    """The finished units in the results folder, by file, counted there after the last copy. None when it cannot be read.
    The first line of a file names its design."""
    try:
        files = sorted(results.folder.glob("*.jsonl"))
        return {path.name: max(0, path.read_bytes().count(b"\n") - 1) for path in files}
    except OSError:
        return None


def older_runs(results: Results) -> list[str]:
    """A sentence for each other version's folder beside this one that holds finished units. Nothing in them is touched."""
    said = []
    for folder in sorted(results.folder.parent.glob("run-*/")):
        if folder.name == results.folder.name:
            continue
        older = Results(folder)
        if units := sum((kept_units(older) or {}).values()):
            said.append(
                f"{folder.name} holds {units} finished units of another version of this notebook. They are kept and not deleted, but "
                f"not counted in this run; nor are their {older.units():.0f} compute units."
            )
    return said


def minutes_left(
    results: Results, max_hours: float, units_per_hour: float, limit: float = UNIT_LIMIT
) -> float:
    """How long this session may still play, from the time limit and the limit of units. Counts what `record_hours` has kept."""
    if not 0 < units_per_hour <= limit:
        raise Refused("UNITS_PER_HOUR is what Runtime > View resources shows: a number above 0")
    by_units = (limit - results.units()) / units_per_hour * 60
    if by_units <= 0:
        raise Refused(
            f"the sessions so far count as {results.units():.0f} units, the limit of the experiment is {limit:.0f}. "
            "Nothing more is played; ask before going on"
        )
    return min(max_hours * 60, by_units)


# ---- playing ----


@dataclass(frozen=True)
class Stage:
    """What the driver is started with."""

    code: Path
    node_bin: Path
    design: Path
    run_dir: Path
    datasets: Path
    out: Path
    processes: int
    machine: str
    #: What the driver plays, and where the other pair of a match lies.
    kind: str = "practice"
    opponent_run_dir: Path | None = None
    #: Only the first so many units of the design.
    units: int | None = None


def command(stage: Stage, minutes: float) -> list[str]:
    options: dict[str, object] = {
        "kind": stage.kind,
        "design": stage.design,
        "run-dir": stage.run_dir,
        "datasets": stage.datasets,
        "python": worker_python(stage.code),
        "out": stage.out,
        "processes": stage.processes,
        "machine": stage.machine,
        "minutes": round(minutes, 2),
    }
    if stage.opponent_run_dir is not None:
        options["opponent-run-dir"] = stage.opponent_run_dir
    if stage.units is not None:
        options["units"] = stage.units
    argv = [str(stage.node_bin / "node"), str(stage.code / SCRIPT)]
    return argv + [text for name, value in options.items() for text in (f"--{name}", str(value))]


class Keeper:
    """Copies the lines and the session's hours to the results folder. The local file stays the truth: a copy that fails is said
    and tried again later."""

    def __init__(
        self, results: Results, local: Path, session: str, started: float, rate: float
    ) -> None:
        self.results, self.local, self.session = results, local, session
        self.started, self.rate = started, rate
        self.failed = 0
        #: Seconds between the attempts of the last copy.
        self.pause: float = 30

    def tick(self) -> None:
        try:
            self.results.keep(self.local)
            hours = (time.monotonic() - self.started) / 3600
            self.results.record_hours(self.session, hours, self.rate)
            self.failed = 0
        except OSError as exc:
            self.failed += 1
            print(
                f"A copy to the results folder failed ({exc.strerror or exc}), {self.failed} in a row. It is tried again."
            )

    def tick_while_playing(self) -> None:
        self.tick()
        if self.failed >= MOST_FAILED_COPIES:
            raise Refused(
                f"{self.failed} copies to the results folder failed in a row, so the games were stopped. Is Drive full or disconnected?"
            )

    def finish(self, pause: float = 30, attempts: int = 10) -> bool:
        """The last copy, tried for a few minutes. False when it never worked."""
        for attempt in range(attempts):
            if attempt:
                time.sleep(pause)
            self.failed = 0
            self.tick()
            if self.failed == 0:
                return True
        return False


def play(
    stage: Stage,
    minutes: float,
    tick: Callable[[], None],
    steps: Steps,
    every: float = SYNC_SECONDS,
) -> bool:
    """Runs the driver to its end; `tick` is called every so many seconds. True when every game is played."""
    # The policy workers below the driver keep Python's own buffering.
    env = {"PATH": f"{stage.node_bin}:{os.environ.get('PATH', '')}", "PYTHONUNBUFFERED": ""}
    due = time.monotonic() + every

    def now_and_then() -> None:
        nonlocal due
        if time.monotonic() >= due:
            tick()
            due = time.monotonic() + every

    step = base.Step(f"games: {stage.kind}", tuple(command(stage, minutes)), str(stage.code), env)
    try:
        steps.run(step, now_and_then)
    except st.CommandFailed as exc:
        if exc.status == EXIT_STOPPED:
            return False
        raise
    return True


def play_session(
    stage: Stage,
    minutes: float,
    keeper: Keeper,
    steps: Steps,
    every: float = SYNC_SECONDS,
) -> Exception | None:
    """Plays, then makes the last copy whatever happened. Returns what went wrong, or None: the notebook must always reach
    the cell that ends the runtime, so only an interrupted cell leaves this function as an error."""
    trouble: Exception | None = None
    try:
        play(stage, minutes, keeper.tick_while_playing, steps, every)
    except Exception as exc:  # said, not raised
        trouble = exc
    finally:
        copied = keeper.finish(keeper.pause)
    if not copied:
        lost = "the last games could not be copied to the results folder"
        print(lost)
        trouble = trouble or Refused(lost)
    return trouble


# ---- the smoke: a tiny random network and the committed fixture teams ----

SMOKE_DATASET = "fixtures-v1"
SMOKE_PROCESSES = 2


def sample_policy_id(preview: str, battle: str, feature_set_hash: str) -> str:
    body = {
        "battle": battle,
        "features": feature_set_hash,
        "mode": "sample",
        "precision": "float32",
        "preview": preview,
        "temperature": 1,
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return f"policy:{hashlib.sha256(text.encode()).hexdigest()}"


def smoke_design(
    design: Mapping[str, Any], teams: Sequence[str], found_hash: str, pair: Mapping[str, str]
) -> dict[str, Any]:
    """The design with one matchup of each half on the fixture teams, two rounds, and the tiny network."""
    halves = [
        {**h, "dataset_id": SMOKE_DATASET, "dataset_hash": found_hash} for h in design["halves"]
    ]
    matchups = [
        {"half": h["half"], "own": teams[2 * k], "foe": teams[2 * k + 1], "seat": f"p{k + 1}"}
        for k, h in enumerate(halves)
    ]
    games = {**design["games"], "rounds": 2, "scoring": 1, "network_scoring": 2}
    if "schedule" in games:
        games["schedule"] = [{"rounds": 1, "choices": 8}, {"rounds": 1, "choices": 4}]
    return {
        **design,
        "key": "preview-practice-smoke/1",
        "pair": dict(pair),
        "halves": halves,
        "games": games,
        "timed_decisions": 1,
        "fallback_limit": 2,
        "matchups": matchups,
    }


def tiny_pair(
    code: Path, folder: Path, design: Mapping[str, Any], run: base.Runner
) -> tuple[Path, dict[str, str]]:
    """A run directory with a tiny random pair and its run config, and the pair's ids."""
    config = read_json(code / "config/training/public-gpu16.json")
    pair_features = {"feature_set": FEATURE_SET, "feature_set_hash": design["feature_set_hash"]}
    config["model"].update({"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64})
    config["model"]["encoder"]["options"] = {"candidate_features": pair_features}
    config["generation"]["max_turns"] = 20
    run_dir = folder / "run"
    write_whole(run_dir / "run-config.json", json.dumps(config))
    write_whole(folder / "model.json", json.dumps(config["model"]))
    made = {}
    for seed, role in enumerate(("preview", "battle"), 1):
        argv = [str(code / ".venv/bin/python"), "-I", "-m", "areneon_ml.checkpoint", "init"]
        argv += [
            "--role",
            role,
            "--seed",
            str(seed),
            "--engine-data",
            str(engine_data(code, design)),
        ]
        argv += ["--model-config", str(folder / "model.json"), "--run-dir", str(run_dir)]
        made[role] = json.loads(run(argv))
    ids = {role: value["checkpoint_id"] for role, value in made.items()}
    policy = sample_policy_id(ids["preview"], ids["battle"], design["feature_set_hash"])
    encoder = made["preview"]["encoder_version"]
    return run_dir, {**ids, "sample_policy_id": policy, "encoder_version": encoder}


def engine_data(code: Path, design: Mapping[str, Any]) -> Path:
    """The table of the design's format, in the version the checkout's record gives the format.
    An older checkout has no such record: its tables are version 1."""
    fmt = str(design["format_id"])
    record = code / "config/regulation/engine-data.json"
    version = read_json(record)["versions"].get(fmt) if record.is_file() else 1
    if version not in base.ENGINE_DATA_FILES:
        raise base.Refused("the record names no engine-data version for the design's format")
    return code / "fixtures/showdown" / fmt / base.ENGINE_DATA_FILES[version]


def dataset_hash(code: Path, node_bin: Path, directory: Path, fmt: str, run: base.Runner) -> str:
    """The hash of a team dataset, computed by the project's own reader, which checks every team."""
    script = str(code / "packages/team-dataset/scripts/dataset-hash.ts")
    argv = [str(node_bin / "node"), script, "--dir", str(directory), "--format", fmt]
    return run(argv).strip()


def smoke_stage(root: Path, code: Path, node_bin: Path, folder: Path, run: base.Runner) -> Stage:
    """Makes the tiny pair, its run config and the smoke's design. Needs no file of the owner's."""
    design = read_json(root / DESIGN)
    fmt = design["format_id"]
    run_dir, pair = tiny_pair(code, folder, design, run)
    datasets = code / "fixtures/teams" / fmt / "datasets"
    found = dataset_hash(code, node_bin, datasets / SMOKE_DATASET, fmt, run)
    lines = (datasets / SMOKE_DATASET / "teams-validation.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    teams = [r["canonical_team_hash"] for r in records if "Ability: Illusion" not in r["paste"]]
    path = folder / "design.json"
    write_whole(path, json.dumps(smoke_design(design, teams, found, pair)))
    return Stage(
        code, node_bin, path, run_dir, datasets, folder / "lines.jsonl", SMOKE_PROCESSES, "smoke"
    )


def check_smoke(result: Mapping[str, Any]) -> None:
    """The smoke passed only if every game was played and nothing failed on the way."""
    wanted = {
        "games": 44 if "schedule" in result else 52,
        "fallbacks": 0,
        "forfeits": 0,
        "incidents": {},
        "hidden_set_check": {"same": 2},
    }
    found = {name: result[name] for name in wanted}
    if found != wanted:
        raise Refused(f"the smoke did not pass: {found} instead of {wanted}")
    print(
        f"The smoke passed: {wanted['games']} games, nothing failed. Its numbers say nothing about the question."
    )


# ---- the command on the owner's machine ----


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Pack the files the notebook needs into one zip file."
    )
    parser.add_argument("action", choices=["pack"])
    parser.add_argument(
        "--run-dir", type=Path, default=ROOT / RUN_DIR, help="the training run's directory"
    )
    parser.add_argument(
        "--datasets",
        type=Path,
        default=ROOT / DATASETS,
        help="the directory of the evaluation datasets",
    )
    parser.add_argument("--out", type=Path, default=ROOT / ".tmp" / PACK_NAME)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        files = pack(read_json(ROOT / DESIGN), args.run_dir, args.datasets, args.out)
    except (Refused, OSError) as exc:
        print(f"not packed: {exc}", file=sys.stderr)
        return 1
    size = args.out.stat().st_size / 1e6
    print(f"{len(files)} files, {size:.0f} MB, {time.monotonic() - started:.0f} s: {args.out}")
    print(f"SHA-256 {sha256_file(args.out)}")
    print(
        f"Upload it to the folder {DRIVE_FOLDER} of your own Google Drive. Keep it private; it holds trained weights."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
