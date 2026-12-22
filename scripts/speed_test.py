"""The speed test of the native arm against the Showdown arm on a rented machine (standard library only).

`notebooks/speed-test.ipynb` clones the repository at a pinned commit and imports this module before anything of the
project is installed. It builds on `scripts/native_profile.py` (installing a runtime, the launcher call) and adds:

* the pins: the native module's public Release, the damage-aware seat's admission record, the run config and the plan;
* early refusals: too few vCPUs, too little memory or disk, a wrong pin, games routed to Showdown;
* the runs as pairs (one native, one Showdown run of the same games beside each other in time on one machine, the order
  alternating, every pair on games of its own), each finished run written at once to a results directory, so a later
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
import shutil
import signal
import statistics
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts import native_profile as base

Refused = base.Refused

FORMAT = "speed-test/1"
LABEL = "a measurement on this rented machine, not a window verdict, and not comparable with any other machine"
CONFIG = "config/training/colab-speed-test.json"
PLAN = "config/throughput/colab-speed-test.json"

#: The commit whose native module Release is installed. The module is built from `crates/` and the vendored engine, so a
#: checkout may use it exactly when it has that commit's `crates/` tree (`check_pins`).
MODULE_COMMIT = "f847bba2c032473ff1a99b0f17ccce07c9fac15c"
MODULE_CRATES_TREE = "2e77be3b8ac3ffe278c60238d98391dba1b0f8d0"
#: The damage-aware seat's admission record: a public Release asset held to its SHA-256.
SEAT_TAG = "native-seat-admission-f125d1307fba"
SEAT_SHA256 = "a5c211570a35f64481c6f829ae55e20244b214483752fb3a73c47af010bc1674"

#: The one setting of each arm: the stronger Showdown setting (4 game processes) and 2 native threads.
NATIVE, SHOWDOWN = "native-wave", "showdown"
SETTINGS = {NATIVE: 2, SHOWDOWN: 4}
#: From this many vCPUs on, the Showdown arm's busy processes each have a physical core of their own.
COMFORTABLE_VCPUS = 12
#: More games routed to Showdown than this stops the test: the native arm would not be what is measured.
MAX_ROUTED_SHARE = Fraction(1, 100)
MAX_POLICY_WORKERS = 6
ATTEMPTS = 2
MS_PER_HOUR = 3_600_000
#: Two-sided 95% points of Student's t by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
#: Rows, checks and views of the inference service's start-up gate on a machine with no GPU.
CPU_SERVICE = ("--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4")


# ---- the machine ----


@dataclass(frozen=True)
class Limits:
    vcpus: int
    ram_gib: float
    disk_gib: float


#: What the whole test needs, and what the smoke alone needs.
FULL_LIMITS = Limits(vcpus=8, ram_gib=24, disk_gib=40)
SMOKE_LIMITS = Limits(vcpus=4, ram_gib=12, disk_gib=10)


def read_machine(where: Path) -> dict[str, Any]:
    """The cores, processor, memory and free disk of this machine (before anything is installed)."""
    return {
        "vcpus": base.vcpu_count(),
        "cpu": base.cpu_model(Path("/proc/cpuinfo").read_text()),
        "ram_gib": base.meminfo_gib(Path("/proc/meminfo").read_text()),
        "disk_free_gib": round(shutil.disk_usage(where).free / (1 << 30), 1),
    }


def check_machine(machine: Mapping[str, Any], limits: Limits) -> list[str]:
    """Refuses a machine under the limits, naming every one it misses; returns warnings that do not stop the test."""
    missing = [
        f"{what}: this runtime has {machine[key]}, the test needs at least {need}"
        for what, key, need in (
            ("vCPUs", "vcpus", limits.vcpus),
            ("memory (GiB)", "ram_gib", limits.ram_gib),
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


def machine_name(path: Path) -> str:
    """A name for this machine, made once and kept on its own disk: two runs are a pair only under the same one."""
    if not path.is_file():
        path.write_text(uuid.uuid4().hex[:12])
    return path.read_text().strip()


def cpu_ticks(stat: str) -> tuple[int, int]:
    """(stolen, total) ticks of the machine from the first line of /proc/stat."""
    values = [int(v) for v in stat.splitlines()[0].split()[1:9]]
    return values[7], sum(values)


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


# ---- the pins and the installation ----


def read_json(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


def git_id(root: Path, spec: str) -> str:
    return base.shell(["git", "rev-parse", spec], cwd=root).strip()


def check_pins(root: Path, commit: str, ids: Callable[[Path, str], str] = git_id) -> dict[str, str]:
    """Holds the checkout to the pins the config, the module and the ledger were made for; returns them."""
    config = read_json(root / CONFIG)
    backend = config["generation"]["backends"][0]
    form = base.ledger_form(root, backend["admission_hash"][:12])
    header = json.loads(form.read_text().splitlines()[0])["header"]
    engine = read_json(base.engine_data(root))
    showdown = ids(root, "HEAD:vendor/pokemon-showdown")
    ninjask = ids(root, "HEAD:vendor/ninjask")
    rules = (
        (ids(root, "HEAD") == commit, "the checkout is not the pinned commit"),
        (
            ids(root, "HEAD:crates") == MODULE_CRATES_TREE,
            "the native module was built from other crates than this commit's",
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
    return {"showdown": showdown, "ninjask": ninjask, "ledger": backend["admission_hash"]}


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
    run_step: Callable[[base.Step], str] = base.run_step,
) -> Installed:
    """Everything the arms need, in order; a second call on the same runtime reuses what the first one finished."""
    marker = root / ".tmp/speed-test-installed.json"
    if marker.is_file():
        print("already installed on this runtime")
        return Installed(**{key: Path(value) for key, value in read_json(marker).items()})
    node_bin = base.install_node(root, root / ".tmp/node", base.shell)
    steps = base.setup_steps(
        root,
        repo=repo,
        commit=MODULE_COMMIT,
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


# ---- a stage: one config and plan, its checkpoints and its runs ----


@dataclass(frozen=True)
class Stage:
    ctx: base.Context
    plan: Mapping[str, Any]


def make_stage(
    root: Path,
    name: str,
    config: Mapping[str, Any],
    plan: Mapping[str, Any],
    installed: Installed,
    *,
    cpu: bool = False,
) -> Stage:
    """Writes the stage's config and plan and makes the context its launcher calls run in."""
    directory = root / ".tmp" / f"speed-test-{name}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=1))
    (directory / "plan.json").write_text(json.dumps(plan, indent=1))
    service = base.service_command(root, plan, installed.seat)
    service[service.index("--run-dir") + 1] = str(directory / "run")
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
    return Stage(ctx, plan)


def checkpoint_step(stage: Stage, vcpus: int, *, cpu: bool = False) -> base.Step:
    """Two generations of the stage's config (a rerun goes on after the last finished one)."""
    ctx = stage.ctx
    step = base.lineage_step(ctx.root, ctx.config, ctx.run_dir, ctx.ledger, ctx.node_bin, 2)
    workers = max(1, min(MAX_POLICY_WORKERS, vcpus - 2))
    extra = ["--policy-workers", str(workers), "--load-processes", str(max(1, min(4, vcpus // 2)))]
    if not cpu:
        extra += ["--learner-resident-mb", "4096"]
    env = {**step.env, "ARENEON_NATIVE_AUDIT": stage.plan["audit_mode"]}
    return replace(step, argv=(*step.argv, *extra), env=env)


def learner_facts(run_dir: Path) -> dict[str, Any]:
    """The seconds of each phase (play, load, train) of the checkpoint generations, from the loop's own metrics."""
    out = []
    for path in sorted((run_dir / "metrics").glob("g*.json")):
        metrics = read_json(path)
        phases, counts = metrics["phase_ms"], metrics["counts"]
        if not counts.get("games"):
            continue  # generation 0 is the untrained pair
        out.append(
            {
                "generation": metrics["generation"],
                "device": metrics["device"],
                "decisions": counts["decisions"],
                "optimiser_steps": counts["optimiser_steps"],
                "seconds": {key: round(ms / 1000, 1) for key, ms in sorted(phases.items())},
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


def run_arm(stage: Stage, pair: int, arm: str) -> dict[str, Any]:
    """One launcher call: its record and the machine's stolen time, or why it is void."""
    ctx, run_id = stage.ctx, run_name(pair, arm)
    spec = base.RunSpec(run_id, arm, SETTINGS[arm], "A", 1, False)
    stop_leftovers(ctx.root)
    out = ctx.out / run_id
    out.mkdir(parents=True, exist_ok=True)
    stolen0, total0 = cpu_ticks(Path("/proc/stat").read_text())
    log = out / "launcher.log"
    with log.open("w") as handle:
        done = subprocess.run(
            [
                *base.launcher_argv(ctx, spec),
                "--skip-generations",
                str(skipped_generations(stage.plan, pair)),
            ],
            cwd=ctx.root,
            env={**os.environ, **ctx.env},
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    stolen1, total1 = cpu_ticks(Path("/proc/stat").read_text())
    shutil.rmtree(ctx.out / "work" / run_id, ignore_errors=True)
    result: dict[str, Any] = {
        "arm": arm,
        "steal_permille": round((stolen1 - stolen0) * 1000 / max(1, total1 - total0)),
    }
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
    return result


# ---- the pairs ----


def pair_order(pair: int) -> tuple[str, str]:
    """Odd pairs play the native arm first (the cheap one, so a wrong setup shows early), even pairs the Showdown arm."""
    return (NATIVE, SHOWDOWN) if pair % 2 == 1 else (SHOWDOWN, NATIVE)


def run_name(pair: int, arm: str) -> str:
    return f"pair{pair}-{'native' if arm == NATIVE else 'showdown'}"


def skipped_generations(plan: Mapping[str, Any], pair: int) -> int:
    """How far a pair's generations start past the checkpoints': a generation's games are drawn from its number, so both
    runs of a pair play the same games and every pair plays others."""
    return pair * int(plan["generations"]["cold"] + plan["generations"]["warm"])


def finished_pair(store: Store, pair: int) -> dict[str, dict[str, Any]] | None:
    """Both runs of a pair when both are finished and of one machine, else None."""
    runs = {arm: store.load(run_name(pair, arm)) for arm in SETTINGS}
    found = {arm: run for arm, run in runs.items() if run is not None}
    if len(found) < len(SETTINGS) or len({run["host"] for run in found.values()}) > 1:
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


def play_run(stage: Stage, store: Store, pair: int, arm: str, host: str, run: Run) -> None:
    """Plays one run and saves it; a void run is played once more, then stops the test."""
    name = run_name(pair, arm)
    for attempt in range(1, ATTEMPTS + 1):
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


def play_pairs(
    stage: Stage,
    store: Store,
    host: str,
    *,
    deadline: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
    run: Run = run_arm,
) -> None:
    """Plays the plan's pairs until they are done or the next one would not finish by the deadline.

    The first pair played here always starts; the longest pair so far is the estimate for the ones after it.
    """
    longest = 0.0
    for pair in range(1, stage.plan["repeats"] + 1):
        arms = arms_to_run(store, pair, host)
        if not arms:
            print(f"pair {pair}: already finished")
            continue
        started = clock()
        if longest and started + longest > deadline:
            print(f"pair {pair} is left out: it would pass the time limit. Run all again to add it")
            return
        for arm in arms:
            play_run(stage, store, pair, arm, host, run)
        longest = max(longest, clock() - started)
        ratio = next(p["warm"] for p in pairs_of(store, stage.plan) if p["pair"] == pair)
        print(f"pair {pair}: warm ratio {ratio:.2f}, {longest / 60:.0f} minutes", flush=True)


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
        "setting": SETTINGS[runs[0]["arm"]],
        "decisions_per_core_hour": round(decisions * MS_PER_HOUR / cpu),
        "cold_decisions_per_core_hour": round(cold_rate * MS_PER_HOUR),
        "cpu_ms_per_decision": round(cpu / decisions, 3),
        "cpu_ms_per_game": round(cpu / games, 1),
        "games_per_hour": round(games * MS_PER_HOUR / wall),
        "mean_busy_cores": round(cpu / wall, 2),
        "warm_role_cpu_ms": {k: round(statistics.fmean(v)) for k, v in sorted(roles.items())},
    }


GENERATION_FIELDS = ("games", "native_games", "decisions", "cpu_ms", "wall_ms")


def summarise(store: Store, plan: Mapping[str, Any], commit: str) -> dict[str, Any]:
    """The one JSON the notebook prints, from what the results directory holds."""
    pairs = pairs_of(store, plan)
    finished = [finished_pair(store, p["pair"]) or {} for p in pairs]
    by_arm = {arm: [pair[arm] for pair in finished] for arm in SETTINGS}
    routed = [round(routed_share(run["record"]) * 1_000_000) for run in by_arm[NATIVE]]
    saved = {kind: store.names(f"{kind}-") for kind in ("machine", "learner", "void")}
    return {
        "format": FORMAT,
        "label": LABEL,
        "commit": commit,
        "module_commit": MODULE_COMMIT,
        "plan": {"pairs": plan["repeats"], **plan["generations"]},
        "ratio": {key: interval([p[key] for p in pairs]) for key in ("warm", "amortised", "cold")},
        "amortised_generations": plan["planned_run_generations"],
        "routed_share_ppm": max(routed, default=None),
        "pairs": pairs,
        "arms": {arm: arm_figures(runs) for arm, runs in by_arm.items() if runs},
        "generation_fields": list(GENERATION_FIELDS),
        "runs": [
            {
                "pair": run["pair"],
                "arm": arm,
                "steal_permille": run["steal_permille"],
                "generations": [
                    [g[field] for field in GENERATION_FIELDS] for g in run["record"]["generations"]
                ],
            }
            for arm, runs in by_arm.items()
            for run in runs
        ],
        "machines": {n.removeprefix("machine-"): store.load(n) for n in saved["machine"]},
        "learner": {n.removeprefix("learner-"): store.load(n) for n in saved["learner"]},
        "void": {n: (store.load(n) or {}).get("void") for n in saved["void"]},
    }


def headline(result: Mapping[str, Any]) -> str:
    """The result in plain lines: the warm ratio first, as the main number, then the cold and the amortised one."""
    warm, cold, amortised = (result["ratio"][key] for key in ("warm", "cold", "amortised"))
    if not warm["pairs"]:
        return "No pair finished, so there is no ratio yet."
    span = f", 95% interval {warm['low']} to {warm['high']}" if "low" in warm else ", no interval"
    return (
        f"The native arm makes {warm['ratio']} times the decisions per core-hour of the Showdown arm "
        f"in warm generations ({warm['pairs']} of {result['plan']['pairs']} pairs{span}).\n"
        f"Apart from that: {cold['ratio']} times in the cold first generation, {amortised['ratio']} times over a run of "
        f"{result['amortised_generations']} generations.\nThis is {LABEL}."
    )


def is_complete(store: Store, plan: Mapping[str, Any]) -> bool:
    return all(finished_pair(store, pair) for pair in range(1, plan["repeats"] + 1))
