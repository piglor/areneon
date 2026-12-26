"""Two play units on one GPU, and the part of play that does not shrink (standard library only).

`notebooks/two-units-one-gpu.ipynb` clones the repository at a pinned commit and imports this module before anything of the
project is installed. It uses `scripts/speed_test.py` for the pins, the install, the run config and the phase log, and adds:

* the steps of `config/experiments/two-units-one-gpu.json`: one unit with 768, 384 and 192 games, and two units of 384 games
  at the same time, each with half of the processors. A unit is one call of the generation launcher: a play process, its
  workers and an inference service. Only the second, warm generation is read;
* the reading, fixed in that file before any run: what the second unit gains, how many seconds do not shrink, and whether
  the games of a unit are the same beside another one.

The launcher plays only with networks that were made under the same run config. So one small run makes the networks, and each
size gets a copy of its two checkpoints whose records name that size's config. The original stays as it is. A copy holds a
marker file and neither a manifest nor a learner state: the training loop does not go on from it and the results archive does
not take it. Synthetic data only; the networks are deleted at the end.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts import native_profile as base
from scripts import speed_test as st

Refused = base.Refused

FORMAT = "two-units-result/1"
DECLARATION = "config/experiments/two-units-one-gpu.json"
BEGIN, END = "=== RESULT JSON BEGIN ===", "=== RESULT JSON END ==="
#: Every directory made here is named `.tmp/speed-test-<PREFIX>...` (the speed test's stages are used).
PREFIX = "two-units-"
#: The settings of a unit that names none. The series began with them: a new file would not compare with its figures.
PROFILE = "config/native-play/colab-l4-v3.json"
WEIGHTS = f"{PREFIX}weights"
#: In every copy of the networks: what it is for, and the run config its records name.
MARKER = "ONLY-FOR-THIS-MEASUREMENT.json"
PURPOSE = "two play units on one GPU: a copy of throwaway networks, for this measurement only"
#: The two generations whose networks the launcher alternates.
CHECKPOINTS = (1, 2)
ROLES = ("preview", "battle")
#: A smoke's units have this share of the games.
SMOKE_SHARE = 8
#: What the time limit reserves for making the networks before anything was timed here.
WEIGHTS_SECONDS = 10 * 60
RINV_CACHE_ENV = "ARENEON_RINV_CACHE"
#: The phases with a smallest size that belongs to a whole generation, and the service's full start check.
FLOORS = ("audit_floor", "rescore", "shadow")
#: `gate_cross` is not one of them: a long run makes that check for each new pair of checkpoints, so for each generation.
FULL_CHECK = ("gate_rinv_pool", "gate_rinv")
#: The smallest samples: a share in parts per thousand of the games or decisions, and a least number.
SHADOW_SHARE, RESCORE_SHARE = (50, 64), (10, 256)
#: Two-sided 95% of a normal distribution, and of chi-square with one degree of freedom.
Z95, CHI95 = 1.96, 3.84
POLL_SECONDS = 0.5
CUT = "cut off at the time limit"
#: The name under which the check of the service's memory is saved, and what makes the service use the smaller order.
SERVICE = "service-memory"
LARGEST_FIRST_ENV = "ARENEON_LARGEST_FIRST"


# ---- configs and plans ----


def declaration(root: Path) -> dict[str, Any]:
    return st.read_json(root / DECLARATION)


def smoke(declared: Mapping[str, Any]) -> dict[str, Any]:
    """The same steps with an eighth of the games, for a check of the whole notebook."""
    out: dict[str, Any] = json.loads(json.dumps(declared))
    for step in out["steps"].values():
        step["expected_minutes"] = 1
        for unit in step["units"]:
            unit["games"] //= SMOKE_SHARE
            unit["run_key"] += "-smoke"
    return out


def with_games(
    config: Mapping[str, Any], unit: Mapping[str, Any], *, cpu: bool = False
) -> dict[str, Any]:
    """The run config with a unit's number of games and run key, in the same mix of self-play and scripted players."""
    out: dict[str, Any] = (
        st.smoke_config(config, cpu=True) if cpu else json.loads(json.dumps(config))
    )
    whole = config["generation"]
    entries = [(whole, out["generation"])]
    entries += list(zip(whole["baseline_games"], out["generation"]["baseline_games"], strict=True))
    total = sum(entry["games"] for entry, _ in entries)
    for entry, changed in entries:
        games, rest = divmod(entry["games"] * unit["games"], total)
        if rest or not games:
            raise Refused(f"{unit['games']} games cannot be divided in the run config's mix")
        changed["games"] = games
    out["seeds"]["run_key"] = unit["run_key"]
    return out


def launcher_plan(
    plan: Mapping[str, Any], config: Mapping[str, Any], *, small: bool = False
) -> dict[str, Any]:
    """The launcher's plan for a unit: the speed test's settings, one cold and one warm generation, this size's floors."""
    generation = config["generation"]
    games = generation["games"] + sum(entry["games"] for entry in generation["baseline_games"])
    return {
        **(st.smoke_plan(plan) if small else plan),
        "generations": {"cold": 1, "warm": 1},
        "min_games": games,
        "min_decisions": 1,
        "min_native_games_per_generation": generation["games"],
    }


# ---- the networks ----


def config_hash(config: Mapping[str, Any]) -> str:
    """What a checkpoint's record calls its run config: the hash of the config's canonical JSON (it holds no fraction)."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _records(run_dir: Path, generation: int) -> Path:
    return run_dir / f"generations/g{generation:06d}/records"


def copy_weights(source: Path, target: Path, config: Mapping[str, Any]) -> None:
    """Copies both checkpoints of `source` for a unit that plays `config`. Only what the launcher reads is copied, and only
    the copy's records are changed."""
    if target.exists():
        if not (target / MARKER).is_file():
            raise Refused(f"{target.name} is not a copy made here, so it is not replaced")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    named = config_hash(config)
    (target / MARKER).write_text(json.dumps({"purpose": PURPOSE, "run_config_hash": named}))
    (target / "checkpoints").mkdir()
    for generation in CHECKPOINTS:
        _records(target, generation).mkdir(parents=True)
        for role in ROLES:
            record = st.read_json(_records(source, generation) / f"{role}.json")
            weights = f"checkpoints/{record['checkpoint_id']}.safetensors"
            shutil.copyfile(source / weights, target / weights)
            path = _records(target, generation) / f"{role}.json"
            path.write_text(json.dumps({**record, "run_config_hash": named}))


def require_copy(run_dir: Path, config: Mapping[str, Any]) -> None:
    """Refuses to play with anything but a copy that was made for this config."""
    try:
        marker = st.read_json(run_dir / MARKER)
    except (OSError, ValueError):
        marker = {}
    if marker != {"purpose": PURPOSE, "run_config_hash": config_hash(config)}:
        raise Refused(f"{run_dir.parent.name}: its networks are not the copy made for this size")


# ---- processors ----


def siblings(cpu: int, sysfs: Path = Path("/sys/devices/system/cpu")) -> tuple[int, ...]:
    """The processors that share a physical core with this one, itself included."""
    try:
        text = (sysfs / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        found: list[int] = []
        for part in text.split(","):
            first, _, last = part.partition("-")
            found += range(int(first), int(last or first) + 1)
    except (OSError, ValueError):
        return (cpu,)
    return tuple(found)


def split_cpus(
    allowed: Sequence[int],
    units: int,
    shared: Callable[[int], Sequence[int]] = siblings,
) -> list[tuple[int, ...]]:
    """As many processors for each unit, never two units on one physical core when the cores can be divided."""
    each = len(allowed) // units
    if not each:
        raise Refused(f"{len(allowed)} processors cannot be shared by {units} units")
    cores: dict[tuple[int, ...], list[int]] = {}
    for cpu in sorted(allowed):
        cores.setdefault(tuple(sorted(shared(cpu))), []).append(cpu)
    line = [cpu for core in cores.values() for cpu in core]
    return [tuple(sorted(line[n * each : (n + 1) * each])) for n in range(units)]


# ---- one unit and what is seen of it ----


@dataclass(frozen=True)
class Unit:
    name: str
    stage: st.Stage
    config: Mapping[str, Any]
    #: The processors it may use; None for all of them.
    cpus: tuple[int, ...] | None = None
    #: The settings file it plays with.
    profile: str = PROFILE

    @property
    def out(self) -> Path:
        return self.stage.ctx.out / self.name

    @property
    def work(self) -> Path:
        return self.stage.ctx.out / "work" / self.name


def unit_command(unit: Unit) -> list[str]:
    ctx = unit.stage.ctx
    profile = str(ctx.root / unit.profile)
    threads = st.read_json(Path(profile))["native_threads"]
    spec = base.RunSpec(unit.name, st.NATIVE, threads, "A", 1, False)
    pinned = ["taskset", "-c", ",".join(map(str, unit.cpus))] if unit.cpus else []
    held = ["--native-profile", profile] if unit.stage.held else []
    return [*pinned, *base.launcher_argv(ctx, spec), *held, "--skip-generations", "0"]


class PlayThread:
    """The processor time of a play process's main thread, read once a second while its unit runs."""

    def __init__(self, config: Path, proc: Path = Path("/proc"), seconds: float = 1.0) -> None:
        self._config, self._proc, self._seconds = str(config).encode(), proc, seconds
        self._pid: str | None = None
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self.seen: list[tuple[float, int]] = []

    def __enter__(self) -> PlayThread:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._ended.set()
        self._thread.join()

    def _poll(self) -> None:
        while not self._ended.wait(self._seconds):
            self.look()

    def look(self) -> None:
        try:
            self._pid = self._pid or self._find()
            if self._pid is not None:
                text = (self._proc / self._pid / "task" / self._pid / "stat").read_text()
                if (stat := base.parse_stat(text)) is not None:
                    self.seen.append((time.time(), stat[3]))
        except OSError:
            self._pid = None  # it ended

    def _find(self) -> str | None:
        for entry in self._proc.iterdir():
            if entry.name.isdigit():
                try:
                    words = (entry / "cmdline").read_bytes().split(b"\0")
                except OSError:
                    continue
                if b"--session" in words and self._config in words:
                    return entry.name
        return None

    def busy_percent(self, start: float, end: float) -> int | None:
        """How much of the time from `start` to `end` the thread was running."""
        inside = [(at, ticks) for at, ticks in self.seen if start <= at <= end]
        if len(inside) < 2:  # noqa: PLR2004
            return None
        (first, before), (last, after) = inside[0], inside[-1]
        return round(100 * (after - before) / os.sysconf("SC_CLK_TCK") / (last - first))


class GpuWatch:
    """The GPU's use and memory once a second while a step runs."""

    QUERY = ("nvidia-smi", "--query-gpu=utilization.gpu,memory.used")

    def __init__(self, path: Path, command: Sequence[str] = QUERY) -> None:
        self._path = path
        self._command = [*command, "--format=csv,noheader,nounits", "-l", "1"]
        self._process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> GpuWatch:
        if shutil.which(self._command[0]) is not None:
            with self._path.open("w") as handle:
                self._process = subprocess.Popen(self._command, stdout=handle)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.wait()

    def figures(self) -> dict[str, int]:
        rows = []
        for line in self._path.read_text().splitlines() if self._path.is_file() else []:
            use, _, memory = line.partition(",")
            if use.strip().isdigit() and memory.strip().isdigit():
                rows.append((int(use), int(memory)))
        if not rows:
            return {}
        uses, memories = zip(*rows, strict=True)
        return {
            "mean_percent": round(statistics.fmean(uses)),
            "max_percent": max(uses),
            "max_memory_mib": max(memories),
        }


def episode_hashes(generation: Path) -> dict[str, str]:
    """The SHA-256 of every record of a finished game (one for each seat that is kept), by its path in the generation."""
    return {
        str(path.relative_to(generation)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((generation / "episodes").rglob("*"))
        if path.is_file()
    }


def environment_facts(generation: Path) -> dict[str, Any]:
    """The inference service's own record: whether equal rows gave equal bits, and on what it ran."""
    found = st.read_json(generation / "inference-env.json")
    check = found.pop("r_inv")
    return {
        "passed": check["result"] == "passed",
        "queries": check["queries"],
        "batching": found.get("batching"),
        "environment": config_hash(found)[:16],
    }


def writing_after_the_games(spans: Sequence[st.Span]) -> list[float]:
    """For each generation, the seconds from the end of its last game until every finished game was written. Nothing when a
    line of the log was lost, because the ends could then belong to different generations."""
    ends = {
        phase: [s.end for s in spans if (s.process, s.phase) == ("play", phase)]
        for phase in ("wave", "writing")
    }
    if len(ends["wave"]) != len(ends["writing"]):
        return []
    pairs = zip(ends["wave"], ends["writing"], strict=True)
    return [round(max(0.0, written - played), 1) for played, written in pairs]


def seconds_by_phase(spans: Sequence[st.Span], after: float, until: float) -> dict[str, float]:
    """The seconds of every phase of every process that ended in this time. Phases may overlap, so they do not add up."""
    found: dict[str, float] = {}
    for span in spans:
        if after < span.end <= until:
            name = f"{span.process}/{span.phase}"
            found[name] = found.get(name, 0.0) + span.end - span.start
    return {name: round(seconds, 1) for name, seconds in sorted(found.items())}


def read_unit(
    unit: Unit, watch: st.PhaseWatch, thread: PlayThread, code: int | None
) -> dict[str, Any]:
    """What a unit's run left: its warm generation's figures, or `void` with the reason."""
    path, void = unit.out / "generation-run.json", unit.out / "generation-void.json"
    attempts = [st.attempts_seen(summary) for summary in st.native_summaries(unit.work)]
    if code != 0 or not path.is_file():
        reason = st.read_json(void)["reason"] if void.is_file() else "the launcher left no record"
        tail = (unit.out / "launcher.log").read_text(errors="replace")[-1500:]
        return {"name": unit.name, "void": str(reason)[:600], "attempts": attempts, "tail": tail}
    record = st.read_json(path)
    problems = st.run_problems(unit.stage.plan, record)
    if st.routed_share(record):
        problems.append("games were routed to Showdown")
    generations = sorted(unit.work.glob("play/g*/league-run.json"))
    phases = watch.generations(st.PLAY_PHASES)
    ends = [s.end for s in watch.spans if (s.process, s.phase) == st.PLAY_PHASES]
    if not len(generations) == len(phases) == len(record["generations"]):
        problems.append("the phase log or the games' files do not cover every generation")
    asked = st.read_json(unit.stage.ctx.root / unit.profile)["name"]
    used = unit.out / "native-profile.json"
    if unit.stage.held and (not used.is_file() or st.read_json(used)["name"] != asked):
        problems.append(f"it was not recorded that it played with the settings {asked}")
    if problems:
        return {"name": unit.name, "void": "; ".join(problems)[:600], "attempts": attempts}
    cold, warm = record["generations"]
    start, end = ends[0], ends[-1]
    checked = [s for s in watch.spans if s.process == "service" and s.phase in FULL_CHECK]
    in_warm = sum(s.end - s.start for s in checked if start < s.end <= end)
    roles = record.get("startup", {}).get("roles", [])
    return {
        "name": unit.name,
        "settings": asked,
        "cpus": len(unit.cpus) if unit.cpus else None,
        "cold_wall_ms": cold["wall_ms"],
        **{key: warm[key] for key in ("games", "decisions", "wall_ms", "cpu_ms")},
        **{key: warm[key] for key in ("shadow_games", "audit_checked", "audit_eligible")},
        "window": [round(start, 1), round(end, 1)],
        "phases": phases[-1],
        "all_phases": {
            "cold": seconds_by_phase(watch.spans, -math.inf, start),
            "warm": seconds_by_phase(watch.spans, start, end),
        },
        "writing_after_the_games": writing_after_the_games(watch.spans),
        "full_check_seconds": round(in_warm, 1),
        "full_check_of_the_run_seconds": round(sum(s.end - s.start for s in checked), 1),
        "play_thread_busy_percent": thread.busy_percent(start, end),
        "role_cpu_ms": {row["role"]: row["warm_cpu_ms"] for row in roles},
        "check": environment_facts(generations[-1].parent),
        "rescore": [st.rescore_figures(path) for path in st.native_summaries(unit.work)],
        "episodes": {p.parent.name: episode_hashes(p.parent) for p in generations},
    }


def read_or_void(
    unit: Unit, watch: st.PhaseWatch, thread: PlayThread, code: int | None
) -> dict[str, Any]:
    """`read_unit`, but a file that is not as expected costs this unit and not the session's result."""
    try:
        return read_unit(unit, watch, thread, code)
    except (OSError, LookupError, TypeError, ValueError) as error:
        why = f"what it left could not be read: {type(error).__name__}: {error}"
        return {"name": unit.name, "void": why[:600]}


def keep_records(unit: Unit) -> None:
    """Keeps the small files a unit was read from beside its log, and deletes its games."""
    with suppress(OSError):
        shutil.copyfile(unit.work / "phases.jsonl", unit.out / "phases.jsonl")
        for path in unit.work.glob("play/g*/inference-env.json"):
            shutil.copyfile(path, unit.out / f"{path.parent.name}-inference-env.json")
    shutil.rmtree(unit.work, ignore_errors=True)


def start(unit: Unit) -> subprocess.Popen[bytes]:
    """Starts a unit's launcher, with a cache of start checks of its own."""
    own = {RINV_CACHE_ENV: str(unit.stage.ctx.out.parent / "rinv-cache")}
    with (unit.out / "launcher.log").open("w") as log:
        process = subprocess.Popen(
            unit_command(unit),
            cwd=unit.stage.ctx.root,
            env={**os.environ, **unit.stage.ctx.env, **own},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"{unit.name}: started as process {process.pid}", flush=True)
    return process


def play_units(
    units: Sequence[Unit],
    deadline: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Plays the units at the same time. When one fails the others are stopped, and all of them at the deadline."""
    root = units[0].stage.ctx.root
    for unit in units:
        require_copy(unit.stage.ctx.run_dir, unit.config)
    st.stop_leftovers(root)
    stolen0, total0 = st.cpu_ticks(Path("/proc/stat").read_text())
    processes = list[subprocess.Popen[bytes]]()
    watches = [st.PhaseWatch(u.work / "phases.jsonl", u.out / "gpu.csv") for u in units]
    threads = [PlayThread(u.stage.ctx.config) for u in units]
    stopped, cut = set[str](), False
    with GpuWatch(units[0].stage.ctx.out.parent / "gpu-memory.csv") as gpu:
        try:
            for unit, watch, thread in zip(units, watches, threads, strict=True):
                unit.out.mkdir(parents=True, exist_ok=True)
                for old in ("generation-run.json", "generation-void.json"):
                    (unit.out / old).unlink(missing_ok=True)
                watch.__enter__()
                thread.__enter__()
                processes.append(start(unit))
            while any(process.poll() is None for process in processes):
                cut = clock() > deadline
                if cut or any(process.poll() for process in processes):
                    break
                time.sleep(POLL_SECONDS)
        finally:
            # after a stop, or an interrupted cell: nothing of this checkout may stay on the GPU
            running = zip(units, processes, strict=False)
            stopped = {unit.name for unit, process in running if process.poll() is None}
            st.stop_leftovers(root)
            for process in processes:
                process.wait()
            for watch, thread, _ in zip(watches, threads, processes, strict=False):
                watch.__exit__(None, None, None)
                thread.__exit__(None, None, None)
    stolen1, total1 = st.cpu_ticks(Path("/proc/stat").read_text())
    read = [
        {"name": unit.name, "void": CUT if cut else "stopped, because the other unit failed"}
        if unit.name in stopped
        else read_or_void(unit, watch, thread, process.returncode)
        for unit, watch, thread, process in zip(units, watches, threads, processes, strict=True)
    ]
    for unit in units:
        keep_records(unit)
    result: dict[str, Any] = {
        "units": read,
        "gpu": gpu.figures(),
        "workers_peak_mib": max((w.workers_peak_mib or 0 for w in watches), default=0) or None,
        "bad_phase_lines": sum(watch.bad_lines for watch in watches),
        "steal_permille": round((stolen1 - stolen0) * 1000 / max(1, total1 - total0)),
    }
    voids = [f"{found['name']}: {found['void']}" for found in read if "void" in found]
    if cut or voids:
        result["void"] = CUT if cut else "; ".join(voids)
    return result


# ---- the memory of the inference service ----


def measure_service(root: Path, config: Path, out: Path, *, largest_first: bool, cpu: bool) -> Any:
    """What the service's batches need on this GPU when they are set up in one of the two orders."""
    argv = [str(root / ".tmp/gpu-venv/bin/python"), "-m", "scripts.service_memory", str(out)]
    argv += ["--config", str(config), "--engine-data", str(base.engine_data(root))]
    argv += ["--largest-first"] if largest_first else []
    argv += ["--device", "cpu", "--rows", "1"] if cpu else []
    paths = (root, root / "ml", root / "packages/schema/python", root / ".tmp/loop-py/python")
    env = {"PYTHONPATH": ":".join(map(str, paths))}
    step = base.Step(f"the service's memory: {out.stem} order", tuple(argv), str(root), env)
    st.logged(out.with_name(st.SERVICE_LOG))(step)
    return st.read_json(out)


def service_reading(usual: Mapping[str, Any], largest: Mapping[str, Any]) -> dict[str, Any]:
    """Whether the largest batches go first here, and whether two services fit on the card even when both start at once."""
    same = usual["answers"] == largest["answers"] and usual["repeats"] and largest["repeats"]
    measured = "peak_mib" in usual and "peak_mib" in largest
    taken = same and (not measured or largest["peak_mib"] < usual["peak_mib"])
    out: dict[str, Any] = {"same_answers": same, "largest_first": taken, "two_fit": None}
    if measured:
        peak, total = (largest if taken else usual)["peak_mib"], usual["total_mib"]
        out |= {"peak_mib": peak, "total_mib": total, "two_fit": 2 * peak <= total}
    return out


# ---- the steps of a session ----


@dataclass
class Session:
    root: Path
    declared: Mapping[str, Any]
    store: st.Store
    installed: st.Installed | None = None
    config: Mapping[str, Any] | None = None
    regimes: str = "apart"
    deadline: float = math.inf
    cpu: bool = False
    small: bool = False
    clock: Callable[[], float] = time.monotonic
    play: Callable[..., dict[str, Any]] = play_units
    measure: Callable[..., Any] = measure_service

    def _stage(self, name: str, config: Mapping[str, Any]) -> st.Stage:
        if self.installed is None:
            raise Refused("nothing is installed yet")
        plan = launcher_plan(st.read_json(self.root / st.PLAN), config, small=self.small)
        stage = st.make_stage(self.root, name, config, plan, self.installed, cpu=self.cpu)
        stage.ctx.env = {**stage.ctx.env, st.REGIMES_ENV: self.regimes}
        if self.service().get("largest_first"):
            stage.ctx.env[LARGEST_FIRST_ENV] = "1"
        return stage

    def service(self) -> dict[str, Any]:
        """What the check of the service's memory found; empty when there is none."""
        found: dict[str, Any] = (self.store.load(SERVICE) or {}).get("reading", {})
        return found

    def check_service(self) -> None:
        """Measures the service in both orders, before the first step: all steps then play in the same one. Without an
        answer they play in the usual order."""
        if self.installed is None or self.store.load(SERVICE) is not None:
            return
        directory = self.root / f".tmp/speed-test-{PREFIX}{SERVICE}"
        directory.mkdir(parents=True, exist_ok=True)
        config = directory / "config.json"
        config.write_text(json.dumps(self._config()))
        done: dict[str, Any]
        try:
            usual, largest = (
                self.measure(
                    self.root, config, directory / f"{name}.json", largest_first=first, cpu=self.cpu
                )
                for name, first in (("usual", False), ("largest", True))
            )
            done = {"usual": usual, "largest": largest, "reading": service_reading(usual, largest)}
        except (OSError, LookupError, TypeError, ValueError, RuntimeError) as error:
            done = {"void": f"{type(error).__name__}: {st.shortened(str(error))}", "reading": {}}
        self.store.save(SERVICE, done)
        print("the service's memory:", done.get("void") or json.dumps(done["reading"]), flush=True)

    def _config(self) -> Mapping[str, Any]:
        if self.config is None:
            raise Refused("nothing is installed yet")
        return self.config

    def make_weights(self) -> None:
        """Two small generations of the training loop make the networks (kept while the runtime lasts)."""
        config = st.smoke_config(self._config(), cpu=self.cpu)
        config["seeds"]["run_key"] = f"{PREFIX}networks"
        stage = self._stage(WEIGHTS, config)
        if not (_records(stage.ctx.run_dir, CHECKPOINTS[-1]) / "battle.json").is_file():
            st.require_time(self.deadline, WEIGHTS_SECONDS, "making the networks", self.clock)
            st.train(stage)

    def units(self, step: str) -> list[Unit]:
        """The units of a step, each with its own directory, configuration, caches and copy of the networks."""
        source = self.root / f".tmp/speed-test-{WEIGHTS}/run"
        asked = self.declared["steps"][step]["units"]
        shares: list[tuple[int, ...] | None] = [None]
        if len(asked) > 1:
            shares = list(split_cpus(sorted(os.sched_getaffinity(0)), len(asked)))
        out = []
        for number, (unit, cpus) in enumerate(zip(asked, shares, strict=True), 1):
            name = step if len(asked) == 1 else f"{step}-{number}"
            config = with_games(self._config(), unit, cpu=self.cpu)
            stage = self._stage(f"{PREFIX}{name}", config)
            copy_weights(source, stage.ctx.run_dir, config)
            profile = unit.get("profile", PROFILE)
            out.append(Unit(name, stage, config, cpus, profile))
        return out

    def expected_seconds(self, step: str) -> float:
        """The declared time of a step, stretched by how much longer than declared the steps before it took here."""
        ratios = [
            done["seconds"] / (60 * self.declared["steps"][name]["expected_minutes"])
            for name in self.declared["order"]
            if (done := self.store.load(name)) is not None
        ]
        return float(60 * self.declared["steps"][step]["expected_minutes"] * max([1.0, *ratios]))

    def run(self, step: str, saved_as: str | None = None) -> None:
        name = saved_as or step
        if self.store.load(name) is not None:
            print(f"{name}: already finished")
            return
        needed = self.expected_seconds(step)
        if self.clock() + needed > self.deadline:
            if self.store.load(f"void-{name}") is None:  # else it says what went wrong before
                self.store.save(f"void-{name}", {"void": "left out: it would pass the time limit"})
            print(f"{name}: left out, it would pass the time limit")
            return
        found = self.service()
        if len(self.declared["steps"][step]["units"]) > 1 and found.get("two_fit") is False:
            why = f"left out: two services may need 2 x {found['peak_mib']} MiB, and the card has {found['total_mib']}"
            self.store.save(f"void-{name}", {"void": why})
            print(f"{name}: {why}", flush=True)
            return
        print(f"{name}: about {math.ceil(needed / 60)} minutes", flush=True)
        started = self.clock()
        done = self.play(self.units(step), self.deadline, self.clock)
        done["seconds"] = round(self.clock() - started, 1)
        if "void" in done:
            self.store.save(f"void-{name}", done)
            print(f"{name}: NO RESULT, {done['void']}", flush=True)
            with suppress(OSError):  # the logs come back with the results
                st.keep_evidence(self.root, self.store.directory / f"void-{name}-logs")
            return
        (self.store.directory / f"void-{name}.json").unlink(missing_ok=True)
        self.store.save(name, done)
        print(f"{name}: finished after {done['seconds'] / 60:.0f} minutes", flush=True)

    def run_all(self) -> None:
        """Every step in its order; one without a result does not stop the others. The pair is played once more when its
        gain lies too close to a limit to be read and there is time."""
        self.check_service()
        for step in self.declared["order"]:
            self.run(step)
        found = gain(self)
        if found is not None and found["reading"] is None:
            self.run("pair", "pair-again")

    @property
    def finished(self) -> bool:
        return all(self.store.load(step) is not None for step in self.declared["order"])


# ---- the reading ----


def left_over_seconds(unit: Mapping[str, Any]) -> float:
    """The warm generation's time without the checks that have a smallest size and without the full start check."""
    floors = sum(unit["phases"].get(name, {}).get("seconds", 0) for name in FLOORS)
    return float(unit["wall_ms"] / 1000 - floors - unit["full_check_seconds"])


Point = tuple[float, float, float]  # decisions, seconds, standard deviation of the seconds


def line(points: Sequence[Point]) -> tuple[float, float, float]:
    """The weighted least-squares line: the seconds at zero decisions, the seconds for each, and the standard deviation of
    the first."""
    weights = [1 / sd**2 for _, _, sd in points]
    s, sx, sy, sxx, sxy = (
        sum(w * value(x, y) for w, (x, y, _) in zip(weights, points, strict=True))
        for value in (
            lambda _x, _y: 1.0,
            lambda x, _y: x,
            lambda _x, y: y,
            lambda x, _y: x * x,
            lambda x, y: x * y,
        )
    )
    spread = s * sxx - sx * sx
    return (
        (sxx * sy - sx * sxy) / spread,
        (s * sxy - sx * sy) / spread,
        math.sqrt(sxx / spread),
    )


def fixed_range(points: Sequence[Point]) -> dict[str, Any]:
    """The seconds at zero decisions with their 95% range. When three times do not lie on one line, the range also covers
    those of each two neighbours."""
    points = sorted(points)
    at_zero, each, sd = line(points)
    low, high = at_zero - Z95 * sd, at_zero + Z95 * sd
    misfit = sum(((y - at_zero - each * x) / own) ** 2 for x, y, own in points)
    straight = misfit <= CHI95 * max(1, len(points) - 2)
    if not straight:
        for two in itertools.pairwise(points):
            value, _, own = line(two)
            low, high = min(low, value - Z95 * own), max(high, value + Z95 * own)
    return {"seconds": at_zero, "low": low, "high": high, "on_one_line": straight}


def slope_at(points: Sequence[Point], fixed: float) -> float:
    """The seconds for each decision of the best line through a given fixed part."""
    over = sum(x * (y - fixed) / sd**2 for x, y, sd in points)
    return over / sum(x * x / sd**2 for x, _, sd in points)


def machines(fixed: float, shared: float, other: float, more: float, most: int) -> int:
    """How many machines the rule allows: one is added while 1% more money buys at least 1% less time."""

    def seconds(n: int) -> float:
        return other + (more if n > 1 else 0) + fixed + shared / n

    n = 1
    # money grows with n times the time, so the time must fall by at least the square root of (n + 1) / n
    while n < most and seconds(n) / seconds(n + 1) >= math.sqrt((n + 1) / n):
        n += 1
    return n


def _smallest(share: tuple[int, int], of: float) -> float:
    return max(share[0] * of / 1000, share[1])


def shared_checks(unit: Mapping[str, Any], games: int, decisions: float) -> float:
    """The seconds the shadow check and the re-score take for a whole training generation, from this unit's time for each
    game and decision they checked. The audit floor adds nothing at that size: the audit's own sample is larger."""
    phases = unit["phases"]
    shadow = phases.get("shadow", {}).get("seconds", 0) / max(1, unit["shadow_games"])
    rescored = _smallest(RESCORE_SHARE, unit["decisions"])
    rescore = phases.get("rescore", {}).get("seconds", 0) / rescored
    return float(
        shadow * _smallest(SHADOW_SHARE, games) + rescore * _smallest(RESCORE_SHARE, decisions)
    )


def fixed_part(session: Session) -> dict[str, Any] | None:
    """The seconds that do not shrink, their range, and what follows for four machines; None below two sizes."""
    rule, noise = session.declared["fixed_part"], session.declared["noise"]["permille"] / 1000
    found = {name: session.store.load(name) for name in ("single", "half", "quarter")}
    units = [done["units"][0] for done in found.values() if done is not None]
    # the time of a check whose line was lost would count as time that does not shrink
    lost = sum(done.get("bad_phase_lines", 0) for done in found.values() if done is not None)
    if len(units) < 2:  # noqa: PLR2004
        return None
    points = [
        (float(u["decisions"]), left_over_seconds(u), noise * u["wall_ms"] / 1000) for u in units
    ]
    seen = fixed_range(points)
    check = statistics.fmean(u["full_check_of_the_run_seconds"] for u in units)
    check /= rule["full_check_every"]
    games = rule["training_games"]
    decisions = games * sum(u["decisions"] for u in units) / sum(u["games"] for u in units)
    checks = shared_checks(units[0], games, decisions)
    allowed = []
    ends = [max(0.0, seen[end]) for end in ("low", "high")]
    for fixed in ends:
        shared = slope_at(points, fixed) * decisions + checks
        for other in rule["other_seconds"]:
            more, most = rule["more_than_one_unit_seconds"], rule["most_units"]
            allowed.append(machines(fixed + check, shared, other, more, most))
    width, four = seen["high"] - seen["low"], rule["units"]
    if lost or width > rule["widest_range_seconds"]:
        decision = "not decided"
    elif min(allowed) >= four:
        decision = f"{four} machines pay"
    elif max(allowed) < four:
        decision = f"{four} machines do not pay"
    else:
        decision = "not decided"
    return {
        "seconds": round(seen["seconds"] + check, 1),
        "low": round(seen["low"] + check, 1),
        "high": round(seen["high"] + check, 1),
        "width": round(width, 1),
        "widest_for_a_decision": rule["widest_range_seconds"],
        "on_one_line": seen["on_one_line"],
        "lost_phase_lines": lost,
        "sizes": sorted(u["games"] for u in units),
        "seconds_per_size": {
            str(u["games"]): round(left_over_seconds(u), 1)
            for u in sorted(units, key=lambda u: u["games"])
        },
        "checks_with_a_smallest_size": {
            str(u["games"]): {name: u["phases"].get(name, {}).get("seconds", 0) for name in FLOORS}
            for u in units
        },
        "full_start_check": {str(u["games"]): u["full_check_of_the_run_seconds"] for u in units},
        "machines_by_the_rule": [min(allowed), max(allowed)],
        "decision": decision,
    }


def _rate(unit: Mapping[str, Any], *, checks: bool = True) -> float:
    """Decisions per second of a warm generation, with or without the checks that have a smallest size."""
    return float(
        unit["decisions"] / (unit["wall_ms"] / 1000 if checks else left_over_seconds(unit))
    )


def gain(session: Session) -> dict[str, Any] | None:
    """What a second unit gains, from low to high, and the reading; None without the pair and the single unit.

    The two units do not start their warm generations at the same moment. The low figure counts all their decisions over
    the time from the first start to the last end; the high one adds their own rates. Both are widened by the noise.
    """
    single = session.store.load("single")
    pairs = [p for name in ("pair", "pair-again") if (p := session.store.load(name)) is not None]
    if single is None or not pairs:
        return None
    alone = single["units"][0]
    noise = session.declared["noise"]["permille"] / 1000
    lows, highs, bare = [], [], []
    for pair in pairs:
        starts, ends = zip(*(unit["window"] for unit in pair["units"]), strict=True)
        decisions = sum(unit["decisions"] for unit in pair["units"])
        highs.append(sum(map(_rate, pair["units"])) / _rate(alone))
        lows.append(min(highs[-1], decisions / (max(ends) - min(starts)) / _rate(alone)))
        bare.append(
            sum(_rate(unit, checks=False) for unit in pair["units"]) / _rate(alone, checks=False)
        )
    half = Z95 * noise * math.sqrt(1 + 1 / len(pairs))
    low, high = statistics.fmean(lows) * (1 - half), statistics.fmean(highs) * (1 + half)
    rule = session.declared["gain"]
    places = {
        sum(value * 1000 >= limit for limit in rule["limits_permille"]) for value in (low, high)
    }
    return {
        "low": round(low, 2),
        "high": round(high, 2),
        "pairs": len(pairs),
        "without_the_checks": round(statistics.fmean(bare), 2),
        "reading": rule["readings"][places.pop()] if len(places) == 1 else None,
    }


def same_games(session: Session) -> dict[str, Any] | None:
    """Whether the pair's first unit played the same games, byte for byte, as the same unit alone, and whether every
    service's own check passed; None without both runs. The pair's second unit is never played alone, so its games are
    compared with nothing: the first one stands for both."""
    half = session.store.load("half")
    pairs = [p for name in ("pair", "pair-again") if (p := session.store.load(name)) is not None]
    if half is None or not pairs:
        return None
    alone = half["units"][0]
    records = different = 0
    for pair in pairs:
        for generation, expected in alone["episodes"].items():
            beside = pair["units"][0]["episodes"].get(generation, {})
            names = expected.keys() | beside.keys()
            records += len(names)
            different += sum(expected.get(name) != beside.get(name) for name in names)
    # every game leaves at least one record, so fewer of them would be a comparison with a gap
    whole = all(len(found) >= alone["games"] for found in alone["episodes"].values())
    units = [alone, *(unit for pair in pairs for unit in pair["units"])]
    passed = all(unit["check"]["passed"] is True for unit in units)
    one = len({unit["check"]["environment"] for unit in units}) == 1
    return {
        "records_compared": records,
        "different": different,
        "every_game_has_a_record": whole,
        "checks_passed": passed,
        "one_environment": one,
        "units_may_share_a_gpu": bool(records) and not different and whole and passed and one,
    }


def _compact(step: Mapping[str, Any]) -> dict[str, Any]:
    """A step for the block: a hash of the games' hashes in place of each of them."""
    units = [
        {
            **unit,
            **(
                {
                    "episodes": {
                        generation: [len(found), config_hash(found)[:16]]
                        for generation, found in unit["episodes"].items()
                    }
                }
                if "episodes" in unit
                else {}
            ),
        }
        for unit in step.get("units", [])
    ]
    return {**step, "units": units} if units else dict(step)


def kept_steps(session: Session) -> dict[str, Any]:
    """The part of the block that is the same for every declared question: the steps, and those without a result."""
    names = [*session.declared["order"], "pair-again"]
    steps = {name: done for name in names if (done := session.store.load(name)) is not None}
    without = {
        name: _compact(done)
        for name in names
        if name not in steps and (done := session.store.load(f"void-{name}")) is not None
    }
    return {
        "smoke": session.small,
        "finished": session.finished,
        "regimes": session.regimes,
        "steps": {name: _compact(done) for name, done in steps.items()},
        "without_result": without,
        "networks": "Made in two small generations of this session. Each size plays with a copy whose records were changed "
        "to name that size's config; the copies serve this measurement only and are deleted with it.",
    }


def block(session: Session) -> dict[str, Any]:
    """Everything the notebook prints, from what the results directory holds."""
    return kept_steps(session) | {
        "format": FORMAT,
        "service_memory": session.store.load(SERVICE),
        "second_unit": gain(session),
        "fixed_part": fixed_part(session),
        "same_games": same_games(session),
    }


def headline(result: Mapping[str, Any]) -> str:
    """The three answers in plain lines."""
    second, fixed, same = (result[key] for key in ("second_unit", "fixed_part", "same_games"))
    lines = ["1. A SECOND UNIT ON THE SAME GPU:"]
    if second is None:
        lines.append("   not measured.")
    else:
        lines.append(
            f"   {second['low']} to {second['high']} times the decisions per second of one unit ({second['pairs']} pair(s))."
        )
        lines.append(f"   {second['reading'] or 'Not decided: the range crosses a limit.'}")
    lines.append("2. SECONDS THAT DO NOT SHRINK WITH FEWER GAMES:")
    if fixed is None:
        lines.append("   not measured: at least two sizes are needed.")
    else:
        lines.append(
            f"   {fixed['seconds']:.0f} (95% range {fixed['low']:.0f} to {fixed['high']:.0f}), from generations of "
            f"{', '.join(map(str, fixed['sizes']))} games. Result: {fixed['decision']}."
        )
        if not fixed["on_one_line"]:
            lines.append("   The times do not lie on one line, so the range was made wider.")
        if fixed["lost_phase_lines"]:
            lines.append(
                "   Lines of the phase log were lost, so nothing is decided from these times."
            )
    lines.append("3. THE SAME GAMES BESIDE ANOTHER UNIT:")
    if same is None:
        lines.append("   not measured.")
    else:
        lines.append(
            f"   {same['different']} of {same['records_compared']} game records differ; the services' own checks "
            f"{'passed' if same['checks_passed'] else 'DID NOT PASS'}. Units "
            f"{'may' if same['units_may_share_a_gpu'] else 'MAY NOT'} share a GPU."
        )
        lines.append(
            "   Compared: the pair's first unit with the same unit alone. The second one is not played alone."
        )
    if result["smoke"]:
        lines.append("THIS WAS A SMOKE: its few games say nothing about any of the three.")
    return "\n".join(lines)


def clean(root: Path) -> list[str]:
    """Deletes the networks and everything else the steps made."""
    return base.delete_weights(sorted((root / ".tmp").glob(f"speed-test-{PREFIX}*")))
