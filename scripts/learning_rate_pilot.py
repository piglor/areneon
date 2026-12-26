"""The learning-rate pilot on a rented Colab machine: which of two rates can the sheet experiment use (standard library only)?

`notebooks/learning-rate-pilot.ipynb` clones the repository at a pinned commit and imports this module before anything of
the project is installed. It builds on `scripts/speed_test.py` (the machine, the pins, the installation, the results
directory). What is played and how it is judged stands in `config/experiments/learning-rate-pilot.json`, before the start:

* two variants of the experiment's control arm, which differ only in the learning rate and the epochs;
* after every generation the check for a collapsed network, and the experiment's limits for the clip fraction and the KL;
* matches against a scripted player at two generations, on the same teams and seats for every run, beside the training;
* one session plays one run and gives one block; `compare` takes the blocks and applies the rule;
* if the owner switches it on, after every generation a packed copy of what the run needs to go on in another session.

Synthetic data only.

    python3 -m scripts.learning_rate_pilot compare STEADY.json RISING.json
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from scripts import native_profile as base
from scripts import speed_test as st
from scripts import start_run

Refused = base.Refused


def _load_collapse_rule() -> ModuleType:
    """`collapse_rule.py` of the training loop, by its path: its package is not installed yet when this is imported."""
    path = Path(__file__).resolve().parents[1] / "ml/areneon_ml/loop/collapse_rule.py"
    spec = importlib.util.spec_from_file_location("areneon_collapse_rule", path)
    if spec is None or spec.loader is None:
        raise Refused("the collapse rule cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COLLAPSE_RULE = _load_collapse_rule()

FORMAT = "learning-rate-pilot/3"
DECLARATION = "config/experiments/learning-rate-pilot.json"
#: The GPUs the pilot may be told to run on, each with the settings of its native play. Runs that are compared need the same,
#: so the L4 keeps the file the pilot was played with, whatever a new run takes.
PROFILES = {
    "L4": "config/native-play/colab-l4-v3.json",
    "A100": "config/native-play/colab-a100-v1.json",
}
FILES = ".tmp/learning-rate-pilot"
RUN_KEY = "rate-pilot"
SEEDED = ("init_preview", "init_battle", "learner")
#: Starts in a row without a new generation before the pilot gives up.
STARTS = 3
#: The health check's exit codes that come with a report: no alarm, or an alarm.
CHECKED = (0, 1)
#: Games of one pair of teams, one from each seat; a pair's score is 0 to 4 half-games.
SEATS, HALVES = 2, 4
#: How a game can end for the network that is evaluated. A forfeit is in no other number.
ENDS = ("wins", "losses", "ties", "forfeits", "forfeits_of_opponent")
POLL_SECONDS = 15.0
#: One evaluation game, as measured on a desktop PC; nobody has measured it on the rented machine.
MATCH_SECONDS = 1.1
#: On top of an expected time: another start, and the matches that take cores from the training.
SPARE = 1.25
#: What a generation holds that only the newest one, or one still to be evaluated, needs to go on.
BULKY = re.compile(r"stream\.jsonl|learner-[0-9]+\.safetensors|episodes/.*")
GENERATION = re.compile(r"g([0-9]{6})")
#: The GPU's use in percent and its memory in use (MiB), every few seconds while the loop runs.
GPU_SAMPLER = (
    *("nvidia-smi", "--query-gpu=utilization.gpu,memory.used"),
    *("--format=csv,noheader,nounits", "-l", "5"),
)
#: What is kept of a run beside its records, to find out why something failed: no network and no game.
TEAMS_LOG, LOOP_LOG, PHASES, GPU = "teams.log", "loop.log", "phases.jsonl", "gpu.csv"
#: What the smoke's check of the learner's memory writes.
MEMORY = "memory.json"


# ---- what is played ----


def rate(root: Path, name: str) -> dict[str, Any]:
    """The learner's settings of one variant, for the pilot and for whatever takes over its result."""
    variants: dict[str, dict[str, Any]] = st.read_json(root / DECLARATION)["variants"]
    if name not in variants:
        raise Refused(f"the learning rate is one of {', '.join(sorted(variants))}")
    return variants[name]


def smoke(declaration: Mapping[str, Any]) -> dict[str, Any]:
    """The same path with one seed, two generations and a handful of evaluation games."""
    evaluation = {**declaration["evaluation"], "games": {"1": 4, "2": 8}}
    seeds = declaration["seeds"][:1]
    return {**declaration, "generations": 2, "seeds": seeds, "evaluation": evaluation}


@dataclass(frozen=True)
class Run:
    variant: str
    seed: int

    @property
    def key(self) -> str:
        return f"{RUN_KEY}-{self.variant}-{self.seed}"


def run_config(root: Path, declaration: Mapping[str, Any], run: Run) -> dict[str, Any]:
    """The sheet experiment's control arm at the pilot's size: no sheet is read and every game is closed."""
    config: dict[str, Any] = st.read_json(root / declaration["template"])
    generation = config["generation"]
    if declaration["games"] != sum(
        part["games"] for part in (generation, *generation["baseline_games"])
    ):
        raise Refused("the declared games of a generation are not the template's")
    config["seeds"] = {"run_key": run.key} | {name: run.seed + i for i, name in enumerate(SEEDED)}
    config["model"]["encoder"]["max_moves"] = declaration["max_moves"]
    del config["model"]["encoder"]["options"]["opponent_sheet"], config["sheet_regimes"]
    config["ppo"] |= declaration["variants"][run.variant]
    return config


# ---- the machine's part: command lines ----


@dataclass(frozen=True)
class Stage:
    """One checkout with everything installed, and what is played on it."""

    root: Path
    declaration: Mapping[str, Any]
    installed: st.Installed
    vcpus: int
    cpu: bool = False
    #: A handful of games with a network that has learned nothing: no check of it means anything.
    smoke: bool = False
    #: The learner takes a minibatch in parts of so many decisions. It changes the rounding of the weights, so runs that
    #: are compared need the same number.
    micro_batch: int = st.LEARNER_MICRO_BATCH
    #: The settings of the native play, made for this machine's GPU.
    profile: str = PROFILES["L4"]

    def folder(self, run: Run) -> Path:
        """Where a run plays. Its name depends on everything that changes the networks, so that networks made with other
        settings are never gone on with. The code is another matter: another commit begins with an empty checkout."""
        made_with = [loop_config(self, run), self.declaration, self.micro_batch, self.cpu]
        made_with.append(self.profile)
        name = hashlib.sha256(json.dumps(made_with, sort_keys=True).encode()).hexdigest()[:8]
        return self.root / FILES / ("smoke" if self.smoke else "pilot") / f"{run.key}-{name}"

    @property
    def teams(self) -> Path:
        name = self.team_file["sets"][0]["dataset_id"]
        return self.root / FILES / "teams" / str(name)

    @property
    def team_file(self) -> dict[str, Any]:
        return st.read_json(self.root / self.declaration["evaluation"]["teams"])


def loop_config(stage: Stage, run: Run) -> dict[str, Any]:
    """The run's config on this machine: a smoke plays a small network and a few games."""
    config = run_config(stage.root, stage.declaration, run)
    if stage.smoke:
        config = st.smoke_config(config, cpu=stage.cpu)
        config["seeds"]["run_key"] = run.key
    return config


def make_teams(stage: Stage, run_step: Callable[[base.Step], str] | None = None) -> None:
    """The evaluation teams, made here from their reviewed file; the command refuses a set with another hash."""
    if stage.teams.parent.with_suffix(".made").is_file():
        return
    shutil.rmtree(stage.teams.parent, ignore_errors=True)
    script = "packages/team-dataset/scripts/evaluation-teams.ts"
    argv = ["node", script, "--training", ".tmp/datasets/train-md-v1"]
    argv += ["--out", str(stage.teams.parent), "--config", stage.declaration["evaluation"]["teams"]]
    env = st.node_path(stage.installed.node_bin)
    run_step = run_step or st.logged(stage.root / FILES / TEAMS_LOG)
    run_step(base.Step("the evaluation teams", tuple(argv), str(stage.root), env))
    stage.teams.parent.with_suffix(".made").touch()


def loop_step(stage: Stage, run: Run) -> base.Step:
    """The training loop's command, as the experiment's runs have it: one inference service, the measured settings."""
    root, folder = stage.root, stage.folder(run)
    generations = stage.declaration["generations"]
    ledger, node = stage.installed.ledger, stage.installed.node_bin
    step = base.lineage_step(
        root, folder / "config.json", folder / "run", ledger, node, generations
    )
    argv = [word for word in step.argv if word != "--unaudited-experiment"]
    argv += ["--native-wave", "--load-processes", str(max(1, min(4, stage.vcpus // 2)))]
    python = root / ".tmp/gpu-venv/bin/python"
    service = start_run.service_command(root, python, base.format_id(root), base.engine_data(root))
    if stage.cpu:
        profile = st.read_json(root / stage.profile)
        argv += ["--native-workers", str(profile["native_workers"])]
        argv += ["--native-threads", str(profile["native_threads"])]
        service += st.CPU_SERVICE
    else:
        argv += ["--native-profile", str(root / stage.profile)]
        argv += ["--learner-micro-batch", str(stage.micro_batch)]
    env = base.session_env(root, node, service, {})
    step = base.Step(run.key, tuple(argv), str(root), env)
    # the networks of a smoke are thrown away, so it can also measure what the learner needs on this GPU
    return st.checked_step(step, folder / MEMORY) if stage.smoke else step


def python_env(root: Path, node_bin: Path) -> dict[str, str]:
    paths = f"{root}/ml:{root}/packages/schema/python"
    return {**os.environ, **st.node_path(node_bin), "PYTHONPATH": paths}


def called(
    stage: Stage, argv: Sequence[str], what: str, log: Path, fine: Sequence[int] = (0,)
) -> str:
    """What a command of the CPU interpreter prints. A failure is said with the last it wrote; all of it goes to `log`."""
    env = python_env(stage.root, stage.installed.node_bin)
    done = subprocess.run(
        list(argv), cwd=stage.root, env=env, capture_output=True, text=True, check=False
    )
    if done.returncode not in fine:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{done.stdout}\n{done.stderr}")
        said = without_root(stage.root, done.stderr[-400:].strip()) or "it wrote no reason"
        raise Refused(f"{what}: {said} (exit status {done.returncode})")
    return done.stdout


def without_root(root: Path, text: str) -> str:
    return text.replace(str(root), ".")


def health(stage: Stage, run_dir: Path, generation: int) -> dict[str, Any]:
    """The check for a collapsed network of one committed generation, on the CPU."""
    argv = [str(stage.root / ".venv/bin/python"), "-m", "areneon_ml.inspector.checkpoint_health"]
    argv += ["--run-dir", str(run_dir), "--generation", str(generation), "--json"]
    argv += ["--engine-data", str(base.engine_data(stage.root))]
    log = run_dir.with_name(f"check-g{generation}.log")
    out = called(stage, argv, f"generation {generation} could not be checked", log, CHECKED)
    report: dict[str, Any] = json.loads(out)
    return report


def evaluate(stage: Stage, run_dir: Path, generation: int, games: int) -> dict[str, Any]:
    """The declared match of one generation: the score of each pair of teams, and how its games ended."""
    declared = stage.declaration["evaluation"]
    out = run_dir.with_name(f"progress-g{generation}")
    shutil.rmtree(out, ignore_errors=True)
    options = {
        "--run-dir": str(run_dir),
        "--generation": str(generation),
        "--games": str(games),
        "--record-games": "2",
        "--progress-dir": str(out),
        "--only-match": declared["match"],
        "--evaluation-key": declared["key"],
        "--eval-dataset-dir": str(stage.teams),
        "--eval-dataset-hash": stage.team_file["sets"][0]["dataset_hash"],
        "--engine-data": str(base.engine_data(stage.root)),
        "--worker-python": str(stage.root / ".venv/bin/python"),
    }
    argv = ["nice", "-n", "19", str(stage.root / ".venv/bin/python"), "-m", "areneon_ml.loop"]
    argv += ["progress", "--allow-pruned", *(word for pair in options.items() for word in pair)]
    log = run_dir.with_name(f"match-g{generation}.log")
    called(stage, argv, f"the match of generation {generation} failed", log)
    record = st.read_json(out / f"g{generation:06d}" / "progress.json")
    return played_match(record, declared["match"], games)


def played_match(record: Mapping[str, Any], match: str, games: int) -> dict[str, Any]:
    """The pairs' scores in half-games, and the games' ends.

    Games 2k and 2k + 1 are pair k, once from each seat. A forfeit is a loss, a tie counts half.
    """
    half = {"candidate": 2, "tie": 1, "opponent": 0}
    rows = [row for row in record["games"] if row["match_id"] == match]
    if [row["game"] for row in rows] != list(range(games)):
        raise Refused(f"the match {match} does not have the {games} games asked for")
    names = {"candidate": "wins", "tie": "ties", "opponent": "losses"}
    points = []
    ends = dict.fromkeys(ENDS, 0)
    for row in rows:
        outcome = row["outcome"]
        if outcome["kind"] == "forfeit":
            own = outcome["loser"] == "candidate"
            points.append(0 if own else 2)
            ends["forfeits" if own else "forfeits_of_opponent"] += 1
        else:
            points.append(half[outcome["winner"]])
            ends[names[outcome["winner"]]] += 1
    turns = next(m["turns_total"] for m in record["matches"] if m["match_id"] == match)
    return {
        "pairs": [points[i] + points[i + 1] for i in range(0, games, SEATS)],
        "ends": ends,
        "mean_turns": round(turns / games, 1),
    }


# ---- a run on this machine's disk ----


def committed(run_dir: Path) -> list[int]:
    found = (GENERATION.fullmatch(path.name) for path in (run_dir / "generations").glob("g*"))
    return sorted(int(match[1]) for match in found if match)


def manifest(run_dir: Path, generation: int) -> dict[str, Any]:
    return st.read_json(run_dir / "generations" / f"g{generation:06d}" / "manifest.json")


def metrics_file(run_dir: Path, generation: int) -> Path:
    return run_dir / "metrics" / f"g{generation:06d}.json"


def ended(run_dir: Path, generation: int) -> float:
    """When the generation was finished: the time of its last file."""
    return (run_dir / "generations" / f"g{generation:06d}" / "manifest.json").stat().st_mtime


def facts_of(run_dir: Path, generation: int, report: Mapping[str, Any]) -> dict[str, Any]:
    """What the result says of one generation, from its own records and the health check's report."""
    where = run_dir / "generations" / f"g{generation:06d}"
    trained = st.read_json(where / "train-report.json")
    timed = metrics_file(run_dir, generation)
    # The loop writes it after the generation: a start that was ended between the two leaves none.
    phases = st.read_json(timed)["phase_ms"].values() if timed.is_file() else None
    roles = report["roles"]
    return {
        "generation": generation,
        "checkpoints": manifest(run_dir, generation)["checkpoints"],
        "seconds": None if phases is None else sum(phases) // 1000,
        "alarms": [
            f"{role}: {a['check']}" for role in sorted(roles) for a in roles[role]["alarms"]
        ],
        "rescore": st.rescore_figures(run_dir / "native" / f"g{generation:06d}.json"),
    } | {
        f"{role}_{name}": value
        for role in ("preview", "battle")
        for name, value in (
            ("spread", roles[role]["state_spread"]),
            ("start_spread", roles[role]["start_spread"]),
            ("value_sd", roles[role]["value_sd"]),
            ("kl", trained[role]["approx_kl"]),
            ("clip", trained[role]["clip_fraction"]),
        )
    }


def collapsed(declaration: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Why a run is out for its networks: the rule is the watchdog's own, with the declared numbers."""
    found: str | None = COLLAPSE_RULE.collapsed(
        rows, declaration["stops"]["alarms_in_a_row"], declaration["generations"]
    )
    return found


def ruled_out(declaration: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Why a run is out: a collapsed network, or the experiment's limits for the clip fraction and the KL, three generations in a row.

    Stricter than the experiment in one point: a number that is not finite counts as above the limit.
    """
    if (why := collapsed(declaration, rows)) is not None:
        return why
    stops = declaration["stops"]
    last = rows[-stops["generations_in_a_row"] :]
    if len(last) < stops["generations_in_a_row"]:
        return None
    for name, limit in (("clip", stops["clip_ppm"]), ("kl", stops["kl_ppm"])):
        # A number that is not finite is stored as null.
        if all(
            row[f"battle_{name}"] is None or row[f"battle_{name}"] * 1_000_000 > limit
            for row in last
        ):
            return f"battle {name} above its limit at generations {last[0]['generation']} to {last[-1]['generation']}"
    return None


# ---- why something failed ----


def failed_start(root: Path, folder: Path, error: st.CommandFailed) -> dict[str, Any]:
    """What a reader needs to find out why a start of the training loop failed."""
    facts: dict[str, Any] = {
        "reason": str(error),
        "exit_status": error.status,
        "minutes": round(error.seconds / 60, 1),
        "last_output": error.last,
        "training_loop": st.loop_reached(folder / PHASES),
        "gpu_memory": st.gpu_memory(folder / GPU),
    }
    # Counted from this start; the generations of the whole run are the committed ones.
    facts["training_loop"]["committed"] = committed(folder / "run")
    timed = sorted((folder / "run/metrics").glob("g*.json"))
    newest = st.read_json(timed[-1]) if timed else {}
    facts["last_whole_generation"] = {
        key: newest[key] for key in ("generation", *st.MEMORY_METRICS) if key in newest
    }
    now = st.read_machine(root)
    facts |= {key: now[key] for key in ("disk_free_gib", "ram_available_gib")}
    told: dict[str, Any] = json.loads(without_root(root, json.dumps(facts)))
    return told


def keep_evidence(root: Path, to: Path) -> list[str]:
    """Copies the logs, times and counts of this checkout's runs to `to`; gives the names copied. No network, no game."""
    names = st.keep_evidence(root, to, [root / FILES / TEAMS_LOG])
    for folder in sorted((root / FILES).glob(f"*/{RUN_KEY}-*")):
        files = [folder / PHASES, folder / GPU, *folder.glob("*.log")]
        files += (folder / "run/metrics").glob("g*.json")
        name = folder.relative_to(root / FILES)
        names += [f"{name}/{kept}" for kept in st.keep_evidence(folder, to / name, files)]
    return names


# ---- the packed copy of a run ----


def wanted(run_dir: Path, whole: Iterable[int]) -> list[Path]:
    """The files a run needs to go on: everything but the bulky files of generations that nothing reads again."""
    keep = set(whole)
    pairs = {0, *keep} & set(committed(run_dir))
    stored = {name for g in pairs for name in manifest(run_dir, g)["checkpoints"].values()}
    out = []
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        parts = path.relative_to(run_dir).parts
        if parts[0] == "generations":
            found = GENERATION.fullmatch(parts[1])
            if found is None:
                continue  # a generation that is not finished
            if int(found[1]) not in keep and BULKY.fullmatch("/".join(parts[2:])):
                continue
        elif (parts[0] == "checkpoints" and not any(name in path.name for name in stored)) or parts[
            0
        ] == ".lock":
            continue
        out.append(path)
    return out


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Keeper:
    """Two packed copies of each run, written in turn over the same two files: one is always whole. Drive may keep
    earlier versions and deleted files for a while; only the owner can empty its bin."""

    def __init__(self, store: st.Store) -> None:
        self.store = store

    def _notes(self, run: Run) -> list[dict[str, Any]]:
        found = [self.store.load(f"copy-{run.key}-{slot}") for slot in (0, 1)]
        return sorted((note for note in found if note), key=lambda note: -note["generation"])

    def _packed(self, run: Run, slot: int) -> Path:
        return self.store.directory / f"copy-{run.key}-{slot}.tar.gz"

    def save(self, run: Run, run_dir: Path, whole: Iterable[int]) -> int:
        """Packs the run as it is, and again if a generation was finished meanwhile; the generation it holds."""
        packed = run_dir.with_name("copy.tar.gz")
        while True:
            newest = committed(run_dir)[-1]
            with tarfile.open(packed, "w:gz", compresslevel=1) as tar:
                for path in wanted(run_dir, {newest, *whole}):
                    tar.add(path, str(path.relative_to(run_dir)), recursive=False)
            if committed(run_dir)[-1] == newest:
                break
        notes = self._notes(run)
        slot = 1 - notes[0]["slot"] if notes else 0
        shutil.copyfile(packed, self._packed(run, slot))
        note = {"slot": slot, "generation": newest, "sha256": digest(packed)}
        self.store.save(f"copy-{run.key}-{slot}", note)
        size = packed.stat().st_size / 1e6
        print(f"{run.key}: stored generation {newest}, {size:.0f} MB", flush=True)
        packed.unlink()
        return newest

    def restore(self, run: Run, run_dir: Path) -> int | None:
        """The newest whole copy, unpacked; its generation, or None when there is none."""
        for note in self._notes(run):
            packed = self._packed(run, note["slot"])
            if not packed.is_file() or digest(packed) != note["sha256"]:
                print(f"{run.key}: the copy of generation {note['generation']} is not whole")
                continue
            partial = run_dir.with_name("restoring")
            shutil.rmtree(partial, ignore_errors=True)
            with tarfile.open(packed) as tar:
                tar.extractall(partial, filter="data")
            partial.replace(run_dir)
            return int(note["generation"])
        return None

    def forget(self, run: Run) -> None:
        for slot in (0, 1):
            packed = self._packed(run, slot)
            if packed.is_file():
                packed.unlink()
            (self.store.directory / f"copy-{run.key}-{slot}.json").unlink(missing_ok=True)


# ---- playing ----


Match = Callable[[Stage, Path, int, int], dict[str, Any]]


@dataclass
class Session:
    """What one Run all does: it plays one run, and goes on where the files it finds say an earlier one stopped."""

    stage: Stage
    store: st.Store
    deadline: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    popen: Callable[..., Any] = subprocess.Popen
    check: Callable[[Stage, Path, int], dict[str, Any]] = health
    match: Match = evaluate
    #: Whether packed copies of the networks go to the store, so that a session on another machine can go on.
    copies: bool = False
    #: Whether this session has said when the run will end.
    told: bool = False
    pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(2))
    asked: dict[tuple[str, int], Future[None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.keeper = Keeper(self.store)
        self.games = {int(g): n for g, n in self.stage.declaration["evaluation"]["games"].items()}

    # -- what is stored --

    def rows(self, run: Run) -> list[dict[str, Any]]:
        return list((self.store.load(run.key) or {}).get("generations", []))

    def matches(self, run: Run) -> dict[int, dict[str, Any]]:
        """The matches of the weights this run has now: a generation that was played again is another one."""
        made = {row["generation"]: row["checkpoints"] for row in self.rows(run)}
        found = {g: self.store.load(f"match-{run.key}-g{g}") for g in self.games}
        return {
            g: value
            for g, value in found.items()
            if value is not None and value["checkpoints"] == made.get(g)
        }

    def out(self, run: Run) -> str | None:
        if self.stage.smoke:
            return None
        return ruled_out(self.stage.declaration, self.rows(run))

    def trained(self, run: Run) -> bool:
        return len(self.rows(run)) >= int(self.stage.declaration["generations"])

    def finished(self, run: Run) -> bool:
        return self.out(run) is not None or (
            self.trained(run) and self.matches(run).keys() == self.games.keys()
        )

    # -- one run --

    def play(self, run: Run) -> None:
        """Trains one run to its last generation, or until it is out. Its matches are played beside it."""
        if self.finished(run):
            print(f"{run.key}: already finished", flush=True)
            return
        folder = self.stage.folder(run)
        folder.mkdir(parents=True, exist_ok=True)
        config = json.dumps(loop_config(self.stage, run), indent=1)
        (folder / "config.json").write_text(config)
        run_dir = folder / "run"
        if not committed(run_dir):
            shutil.rmtree(run_dir, ignore_errors=True)
            if (generation := self.keeper.restore(run, run_dir)) is not None:
                print(f"{run.key}: goes on after generation {generation}", flush=True)
        self._drop_unknown(run, run_dir)
        tries, before, why = 0, -1, ""
        while not self._look(run, run_dir):
            newest = len(committed(run_dir))
            tries = 1 if newest > before else tries + 1
            if tries > STARTS:
                raise Refused(
                    f"{run.key}: {STARTS} starts brought no generation. The last one: {why}"
                )
            before = newest
            if self.stage.cpu:
                # A machine without a GPU has little memory. The matches an earlier session left would begin together with
                # the loop, whose memory guard then refuses to start.
                self.wait()
            why = self._train(run, run_dir)
            self._keep_memory(run, run_dir.with_name(MEMORY))

    def _keep_memory(self, run: Run, measured: Path) -> None:
        """Stores what a smoke's learner needed for each size of its parts."""
        if measured.is_file():
            found = [st.memory_verdict(facts) for facts in json.loads(measured.read_text())]
            self.store.save(f"memory-{run.key}", {"sizes": found})

    def memory(self, variant: str) -> list[dict[str, Any]]:
        """What the smoke of a variant found, if it has measured the learner's memory."""
        stored = [self.store.load(f"memory-{r.key}") for r in self.runs() if r.variant == variant]
        return [found for one in stored if one is not None for found in one["sizes"]]

    def _drop_unknown(self, run: Run, run_dir: Path) -> None:
        """Forgets what is stored of generations this copy of the run does not have."""
        here = committed(run_dir)
        rows = [
            row
            for row in self.rows(run)
            if row["generation"] in here
            and manifest(run_dir, row["generation"])["checkpoints"] == row["checkpoints"]
        ]
        if rows != self.rows(run):
            self.store.save(run.key, {"generations": rows})

    def failed(self, run: Run) -> list[dict[str, Any]]:
        """Every start of the run's loop that failed, also those a later start made good."""
        return list((self.store.load(f"failed-{run.key}") or {}).get("starts", []))

    def _train(self, run: Run, run_dir: Path) -> str:
        """One start of the loop, watched: until it ends by itself, the run is out or the time is up. Says how it ended."""
        step = loop_step(self.stage, run)
        before = len(self.rows(run))
        folder, started = run_dir.parent, time.monotonic()
        # Unbuffered: otherwise the loop's own output can come after the reason it failed for.
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **step.env}
        env[st.PHASE_LOG_ENV] = str(folder / PHASES)
        with (
            (folder / LOOP_LOG).open("ab") as log,
            st.PhaseWatch(folder / PHASES, folder / GPU, GPU_SAMPLER),
        ):
            begin = log.seek(0, os.SEEK_END)
            child = self.popen(
                list(step.argv),
                cwd=step.cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while child.poll() is None:
                    if self._look(run, run_dir, alive=True) and self.out(run) is not None:
                        return "the run is out"
                    self._expect(run, run_dir, before)
                    if self.clock() > self.deadline:
                        raise Refused(
                            f"the time limit was reached in {run.key}. Run all again goes on from here"
                        )
                    self.sleep(POLL_SECONDS)
            finally:
                end(child)
        with (folder / LOOP_LOG).open("rb") as log:
            log.seek(max(begin, log.seek(0, os.SEEK_END) - st.REASON_CHARS))
            last = log.read().decode(errors="replace").strip()
        error = st.CommandFailed(
            "the training loop", child.returncode, time.monotonic() - started, last
        )
        why = without_root(self.stage.root, str(error))
        if child.returncode != 0:
            print(f"{run.key}: the training loop failed: {why}", flush=True)
            starts = [*self.failed(run), failed_start(self.stage.root, folder, error)]
            self.store.save(f"failed-{run.key}", {"starts": starts})
        return why

    def _expect(self, run: Run, run_dir: Path, before: int) -> None:
        """Says once a session when the run will end, and stops it when that is past the time limit.

        Known as soon as this start has brought two generations: the first one holds the start itself. With copies a later
        session can go on, so then it is only said.
        """
        made = len(self.rows(run))
        if self.told or self.stage.smoke or made < before + 2:
            return
        self.told = True
        pace = (ended(run_dir, made) - ended(run_dir, before + 1)) / (made - before - 1)
        left = int(self.stage.declaration["generations"]) - made
        # The other matches are played beside the training; the last one comes after it.
        needs = SPARE * (left * pace + max(self.games.values()) * MATCH_SECONDS) / 3600
        limit = (self.deadline - self.clock()) / 3600
        said = (
            f"{pace:.0f} s a generation and {left} generations left: {run.key} needs about {needs:.1f} more hours, and the "
            f"time limit is in {limit:.1f} hours (the first five generations are slower than later ones, so the need can "
            "be less)"
        )
        print(said, flush=True)
        if needs > limit and not self.copies:
            raise Refused(
                f"stopped, because the run does not fit into this session. {said}. Raise the time limit if the "
                "machine may run that long; on this machine Run all then goes on from here"
            )

    def _look(self, run: Run, run_dir: Path, *, alive: bool = False) -> bool:
        """Takes in every new generation: its check, its copy, its match. True when nothing is left to train."""
        rows = self.rows(run)
        here = committed(run_dir)
        new = [g for g in here if g > len(rows)]
        if alive and new and not metrics_file(run_dir, here[-1]).is_file():
            new.pop()  # the loop is about to write it
        for generation in new:
            rows.append(facts_of(run_dir, generation, self.check(self.stage, run_dir, generation)))
            self.store.save(run.key, {"generations": rows})
            row = rows[-1]
            print(
                f"{run.key} generation {generation}: {row['seconds'] or '?'} s, preview spread {row['preview_spread']}, "
                f"value_sd {row['preview_value_sd']}, battle spread {row['battle_spread']}, "
                f"value_sd {row['battle_value_sd']}, alarms: {', '.join(row['alarms']) or 'none'}",
                flush=True,
            )
            if (why := self.out(run)) is not None:
                print(f"{run.key}: OUT, {why}", flush=True)
                return True
        due = [g for g in self.games if g <= len(rows) and g not in self.matches(run)]
        if new and self.copies:
            self.keeper.save(run, run_dir, due)
        for generation in due:
            if (run.key, generation) not in self.asked:
                task = self.pool.submit(self._match, run, run_dir, generation)
                self.asked[run.key, generation] = task
        return self.trained(run) or self.out(run) is not None

    def _match(self, run: Run, run_dir: Path, generation: int) -> None:
        weights = manifest(run_dir, generation)["checkpoints"]
        found = self.match(self.stage, run_dir, generation, self.games[generation])
        self.store.save(f"match-{run.key}-g{generation}", {"checkpoints": weights} | found)
        share = 100 * statistics.fmean(found["pairs"]) / HALVES
        print(
            f"{run.key} generation {generation}: {share:.1f}% of the points, {found['ends']}",
            flush=True,
        )

    def wait(self) -> None:
        """Until every match that was begun is stored, or the time is up. A match that failed is an error here."""
        for task in self.asked.values():
            while not task.done():
                if self.clock() > self.deadline:
                    raise Refused(
                        "the time limit was reached during a match. Run all again plays it"
                    )
                self.sleep(POLL_SECONDS)
            task.result()

    def clear(self) -> None:
        """Deletes the packed copies and the files of the finished runs."""
        for run in self.runs():
            if self.finished(run):
                self.keeper.forget(run)
                shutil.rmtree(self.stage.folder(run), ignore_errors=True)

    def runs(self) -> list[Run]:
        declared = self.stage.declaration
        return [Run(name, seed) for seed in declared["seeds"] for name in declared["variants"]]


def end(child: Any, kill: Callable[[int, int], None] = os.killpg, patience: float = 60) -> None:
    """Ends a start of the loop with everything it started: asked first, then killed."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            kill(child.pid, sent)
        except ProcessLookupError:
            break
        try:
            child.wait(timeout=patience)
        except subprocess.TimeoutExpired:
            continue
    child.wait()


# ---- the verdict ----


def mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """The mean of the pairs' scores as a share of the points, and its standard error over the pairs."""
    return (
        statistics.fmean(values) / HALVES,
        statistics.stdev(values) / math.sqrt(len(values)) / HALVES,
    )


def pooled(runs: Sequence[Mapping[int, Sequence[int]]], generation: int, pairs: int) -> list[float]:
    """Each pair's score at a generation, the mean over the runs (their seeds): every run played the same pairs."""
    return [statistics.fmean(run[generation][k] for run in runs) for k in range(pairs)]


def lead_at(
    names: Sequence[str],
    seeds: Sequence[Mapping[str, Mapping[int, Sequence[int]]]],
    generation: int,
    times: float,
) -> dict[str, Any]:
    """Which of two variants is ahead at a generation, by how much, and whether that is beyond the noise in every seed."""
    count = len(seeds[0][names[0]][generation])
    one, two = (pooled([seed[name] for seed in seeds], generation, count) for name in names)
    lead, error = mean_and_error([a - b for a, b in zip(one, two, strict=True)])
    sign = 1 if lead > 0 else -1
    # With two seeds the leader has to lead in both.
    every = all(
        sign * (sum(seed[names[0]][generation]) - sum(seed[names[1]][generation])) > 0
        for seed in seeds
    )
    return {
        "judged_at": generation,
        "lead": abs(lead),
        "lead_error": error,
        "ahead": names[0] if lead > 0 else names[1],
        "clear": bool(abs(lead) >= times * error and every),
    }


def verdict(
    declaration: Mapping[str, Any],
    out: Mapping[str, str | None],
    seeds: Sequence[Mapping[str, Mapping[int, Sequence[int]]]],
) -> dict[str, Any]:
    """Which variant the experiment takes, by the rule that was fixed before the start.

    `out` names every variant with why it is out (in any of its runs), or None. `seeds` holds, for each seed that every
    variant still in has finished, each variant's pair scores by generation.
    """
    left = [name for name in declaration["variants"] if out[name] is None]
    if not left:
        return {
            "winner": None,
            "start": False,
            "why": "both variants are out: the Preview network needs a rate of its own",
        }
    early, late = sorted(int(g) for g in declaration["evaluation"]["games"])
    times = declaration["standard_errors"]

    def near_top(name: str, generation: int) -> bool:
        share = statistics.fmean(statistics.fmean(s[name][generation]) for s in seeds) / HALVES
        return bool(share * 1_000_000 > declaration["near_top_ppm"])

    found: dict[str, Any] = {"seeds": len(seeds)}
    if len(left) == 1:
        winner, why = left[0], "the other variant is out"
    else:
        judged: dict[str, Any] | None = lead_at(left, seeds, late, times)
        said = ""
        if judged and not judged["clear"] and any(near_top(name, late) for name in left):
            said = (
                f"no clear lead at generation {late}, which is too close to the top to separate; "
            )
            near = any(near_top(name, early) for name in left)
            judged = None if near else lead_at(left, seeds, early, times)
        if judged is None:
            winner = declaration["fallback"]
            why = f"{said}so is generation {early}: the declared fallback, which is not out"
        else:
            found |= {name: judged[name] for name in ("judged_at", "lead", "lead_error", "ahead")}
            at = judged["judged_at"]
            if judged["clear"]:
                winner = judged["ahead"]
                why = f"{said}it leads at generation {at} by at least {times} standard errors"
            else:
                winner = declaration["fallback"]
                why = f"{said}no difference beyond the noise at generation {at}: the declared fallback"
    own = [seed[winner] for seed in seeds]
    common = len(own[0][early])  # the early match plays the first pairs of the late one
    before, after = pooled(own, early, common), pooled(own, late, common)
    gain, error = mean_and_error([b - a for a, b in zip(before, after, strict=True)])
    # Near the top there is little room for a gain, and a network that began with nothing got there by learning.
    learns = bool(gain > 0 and gain >= times * error) or near_top(winner, late)
    if not learns:
        why += "; learns too slowly or has stopped; do not start E1 on this"
    return found | {
        "winner": winner,
        "start": learns,
        "why": why,
        "gain": gain,
        "gain_error": error,
    }


def fault(limits: Mapping[str, int], matches: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Why the matches of a run cannot be used: too many of their games ended in a forfeit or a tie."""
    for generation, match in sorted(matches.items(), key=lambda item: int(item[0])):
        ends, games = match["ends"], SEATS * len(match["pairs"])
        for name, number in (
            ("forfeits", ends["forfeits"] + ends["forfeits_of_opponent"]),
            ("ties", ends["ties"]),
        ):
            if number * 1_000_000 > limits[f"{name}_ppm"] * games:
                return f"{number} {name} in {games} games at generation {generation}"
    return None


#: What stands beside every verdict.
LIMITS = (
    "The question is which of the two rates the sheet experiment can use, not how strong its policy will be.",
    "The experiment's runs may have more games in a generation: then more optimiser steps, and a higher KL and clip fraction, than here.",
    "The errors cover the choice of games and not the luck of a run: two runs with the same settings can differ by some points.",
    "The two settings trained on different games, drawn in the same way. Only the evaluation played the same teams, seats and seeds for both.",
    "Only the control arm was played. The experiment also has the sheet arm, with the opponent's sheet as an input and open games.",
    "No damage rows were read here. The experiment's runs read them.",
)
#: Of every generation: `start_spread` is generation 0's network on the same decisions, which the check compares with.
COLUMNS = (
    *("generation", "seconds"),
    *("preview_spread", "preview_start_spread", "preview_value_sd", "preview_kl", "preview_clip"),
    *("battle_spread", "battle_start_spread", "battle_value_sd", "battle_kl", "battle_clip"),
)


def failed_smoke_starts(smoke: Session, variant: str) -> list[dict[str, Any]]:
    """The failed starts of a smoke's runs of one variant."""
    return [facts for run in smoke.runs() if run.variant == variant for facts in smoke.failed(run)]


def require_clean(smoke: Session, variant: str) -> None:
    """Refuses to go on after a smoke with a failed start, also when a later start made it good: the hours after it are paid
    for, and the long run would meet the same. It is also refused when the learner's largest minibatch, in the parts it is
    taken in, would leave too little of the GPU's memory."""
    if failed := failed_smoke_starts(smoke, variant):
        raise Refused(
            f"{len(failed)} of the smoke's starts failed, so the training does not begin. The last one: "
            f"{failed[-1]['reason']}"
        )
    if not (measured := smoke.memory(variant)):
        raise Refused(
            "the smoke did not measure the learner's memory, so the training does not begin"
        )
    st.require_memory(measured, smoke.stage.micro_batch)


def block(
    session: Session, run: Run, pins: Mapping[str, str], smoke: Session | None = None
) -> dict[str, Any]:
    """The block of one run, to send back: what `compare` needs, and what happened. One run alone decides nothing.

    `smoke` is the session of the smoke before it, whose failed starts are named too."""
    stage, rows = session.stage, session.rows(run)
    shown = {
        str(g): dict(zip(("score", "error"), mean_and_error(match["pairs"]), strict=True))
        | {"games": SEATS * len(match["pairs"])}
        | {name: match[name] for name in ("ends", "mean_turns", "pairs")}
        for g, match in sorted(session.matches(run).items())
    }
    return {
        "format": FORMAT,
        "pins": dict(pins),
        "declaration": digest(stage.root / DECLARATION),
        "teams": stage.team_file["sets"][0]["dataset_hash"],
        "smoke": stage.smoke,
        "variant": run.variant,
        "seed": run.seed,
        "out": session.out(run),
        "finished": session.finished(run),
        "hours": sum(row["seconds"] or 0 for row in rows) / 3600,
        "scores": shown,
        "columns": COLUMNS,
        "generations": [[row[name] for name in COLUMNS] for row in rows],
        # Those that did not end the run too: the experiment's own rule is set from these numbers.
        "alarms": {str(row["generation"]): row["alarms"] for row in rows if row["alarms"]},
        # Nothing for a row that an earlier commit stored.
        "rescore": {str(row["generation"]): row.get("rescore") for row in rows},
        "micro_batch": None if stage.cpu else stage.micro_batch,
        "native_profile": Path(stage.profile).stem,
        "memory_check": [] if smoke is None else smoke.memory(run.variant),
        "failed_starts": session.failed(run),
        "failed_smoke_starts": [] if smoke is None else failed_smoke_starts(smoke, run.variant),
        "notes": list(LIMITS),
    }


#: What has to be the same in all blocks: otherwise they are not one experiment.
SAME = ("pins", "declaration", "teams", "micro_batch", "native_profile")


def compare(root: Path, blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The verdict over the blocks of one seed, or of both: every variant once for each seed."""
    declared = st.read_json(root / DECLARATION)
    for one in blocks:
        name = f"{one.get('variant')} {one.get('seed')}"
        if one.get("format") != FORMAT:
            raise Refused(f"{name}: this is no block of the pilot")
        if one["smoke"]:
            raise Refused(f"{name}: this is a smoke, which says nothing about the settings")
        if not one["finished"]:
            raise Refused(f"{name}: this run is not finished")
        if missing := {"commit", "module", "ledger"} - one["pins"].keys():
            raise Refused(f"{name}: the block does not name its {', '.join(sorted(missing))}")
    for field_name in SAME:
        if any(one[field_name] != blocks[0][field_name] for one in blocks):
            raise Refused(f"the blocks were not made with the same {field_name}")
    given = sorted((one["seed"], one["variant"]) for one in blocks)
    seeds = declared["seeds"]
    if given not in [
        sorted((seed, name) for seed in seeds[:count] for name in declared["variants"])
        for count in range(1, len(seeds) + 1)
    ]:
        raise Refused(
            "every variant is needed exactly once for the first seed, or once for each seed"
        )
    if blocks[0]["declaration"] != digest(root / DECLARATION):
        raise Refused("the blocks were made with another declaration than this checkout's")
    out = {
        name: next((one["out"] for one in blocks if one["variant"] == name and one["out"]), None)
        for name in declared["variants"]
    }
    left = [name for name in declared["variants"] if out[name] is None]
    wanted_pairs = {g: n // SEATS for g, n in declared["evaluation"]["games"].items()}
    played: list[dict[str, dict[int, list[int]]]] = []
    for seed in sorted({one["seed"] for one in blocks}):
        own = {one["variant"]: one["scores"] for one in blocks if one["seed"] == seed}
        for name in left:
            if {g: len(match["pairs"]) for g, match in own[name].items()} != wanted_pairs:
                raise Refused(f"{name} {seed}: its matches are not the declared ones")
        played.append({name: {int(g): m["pairs"] for g, m in own[name].items()} for name in left})
    faults = [
        f"{one['variant']} {one['seed']}: {why}"
        for one in blocks
        if one["variant"] in left and (why := fault(declared["invalid_above"], one["scores"]))
    ]
    invalid = {"winner": None, "start": False, "why": "invalid: " + "; ".join(faults)}
    return {
        "format": FORMAT,
        **{name: blocks[0][name] for name in SAME},
        "out": out,
        "matches": {
            f"{one['variant']} {one['seed']}": {
                g: {k: v for k, v in match.items() if k != "pairs"}
                for g, match in one["scores"].items()
            }
            for one in blocks
        },
        "verdict": invalid if faults else verdict(declared, out, played),
        "notes": list(LIMITS),
    }


def complete(session: Session, run: Run) -> bool:
    """Whether the run is trained and has both matches, or is out."""
    return session.finished(run)


BEGIN, END = "=== RESULT JSON BEGIN ===", "=== RESULT JSON END ==="


def read_block(path: Path) -> dict[str, Any]:
    """A block as the notebook saves it, or as it was copied with its marker lines."""
    text = path.read_text()
    if BEGIN in text:
        text = text.split(BEGIN, 1)[1].split(END, 1)[0]
    found: dict[str, Any] = json.loads(text)
    return found


def main(argv: Sequence[str]) -> int:
    if argv[:1] != ["compare"] or not argv[1:]:
        print(
            "usage: python3 -m scripts.learning_rate_pilot compare BLOCK.json ...", file=sys.stderr
        )
        return 2
    try:
        found = compare(
            Path(__file__).resolve().parents[1], [read_block(Path(a)) for a in argv[1:]]
        )
    except (Refused, OSError, json.JSONDecodeError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
