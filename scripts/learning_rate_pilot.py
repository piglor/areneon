"""The learning-rate pilot on a rented Colab machine: which of two rates can the sheet experiment use (standard library only)?

`notebooks/learning-rate-pilot.ipynb` clones the repository at a pinned commit and imports this module before anything of
the project is installed. It builds on `scripts/speed_test.py` (the machine, the pins, the installation, the results
directory). What is played and how it is judged stands in `config/experiments/learning-rate-pilot.json`, before the start:

* two variants of the experiment's control arm, which differ only in the learning rate and the epochs;
* after every generation the check for a collapsed network, and what the experiment's own limits would stop a run for;
* matches against a scripted player at two generations, on the same teams and seats for every run, beside the training;
* after every generation one packed copy of what the run needs to go on, so a lost session costs one generation.

Synthetic data only. The packed copies are deleted when a run is finished.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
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
import tarfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts import native_profile as base
from scripts import speed_test as st
from scripts import start_run

Refused = base.Refused

FORMAT = "learning-rate-pilot/1"
DECLARATION = "config/experiments/learning-rate-pilot.json"
FILES = ".tmp/learning-rate-pilot"
RUN_KEY = "rate-pilot"
SEEDED = ("init_preview", "init_battle", "learner")
#: The learner's micro-batch on a card with 24 GB, as in the experiment's runs.
MICRO_BATCH = 256
#: Starts in a row without a new generation before the pilot gives up.
STARTS = 3
#: The loop refused its own config: another start would say the same.
CONFIG_REFUSED = 3
#: The health check's exit codes that come with a report: no alarm, or an alarm.
CHECKED = (0, 1)
#: Games of one pair of teams, one from each seat; a pair's score is 0 to 4 half-games.
SEATS, HALVES = 2, 4
POLL_SECONDS = 15.0
#: What a generation holds that only the newest one, or one still to be evaluated, needs to go on.
BULKY = re.compile(r"stream\.jsonl|learner-[0-9]+\.safetensors|episodes/.*")
GENERATION = re.compile(r"g([0-9]{6})")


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

    def folder(self, run: Run) -> Path:
        return self.root / FILES / run.key

    @property
    def teams(self) -> Path:
        name = self.team_file["sets"][0]["dataset_id"]
        return self.root / FILES / "teams" / str(name)

    @property
    def team_file(self) -> dict[str, Any]:
        return st.read_json(self.root / self.declaration["evaluation"]["teams"])


def make_teams(stage: Stage, run_step: Callable[[base.Step], str] = base.run_step) -> None:
    """The evaluation teams, made here from their reviewed file; the command refuses a set with another hash."""
    if stage.teams.parent.with_suffix(".made").is_file():
        return
    shutil.rmtree(stage.teams.parent, ignore_errors=True)
    script = "packages/team-dataset/scripts/evaluation-teams.ts"
    argv = ["node", script, "--training", ".tmp/datasets/train-md-v1"]
    argv += ["--out", str(stage.teams.parent), "--config", stage.declaration["evaluation"]["teams"]]
    env = st.node_path(stage.installed.node_bin)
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
        profile = st.read_json(root / st.NATIVE_PROFILE)
        argv += ["--native-workers", str(profile["native_workers"])]
        argv += ["--native-threads", str(profile["native_threads"])]
        service += st.CPU_SERVICE
    else:
        argv += ["--native-profile", str(root / st.NATIVE_PROFILE)]
        argv += ["--learner-micro-batch", str(MICRO_BATCH)]
    env = base.session_env(root, node, service, {})
    return base.Step(run.key, tuple(argv), str(root), env)


def python_env(root: Path, node_bin: Path) -> dict[str, str]:
    paths = f"{root}/ml:{root}/packages/schema/python"
    return {**os.environ, **st.node_path(node_bin), "PYTHONPATH": paths}


def health(stage: Stage, run_dir: Path, generation: int) -> dict[str, Any]:
    """The check for a collapsed network of one committed generation, on the CPU."""
    argv = [str(stage.root / ".venv/bin/python"), "-m", "areneon_ml.inspector.checkpoint_health"]
    argv += ["--run-dir", str(run_dir), "--generation", str(generation), "--json"]
    argv += ["--engine-data", str(base.engine_data(stage.root))]
    env = python_env(stage.root, stage.installed.node_bin)
    done = subprocess.run(
        argv, cwd=stage.root, env=env, capture_output=True, text=True, check=False
    )
    if done.returncode not in CHECKED:
        raise Refused(f"generation {generation} could not be checked: {done.stderr[-400:]}")
    report: dict[str, Any] = json.loads(done.stdout)
    return report


def evaluate(stage: Stage, run_dir: Path, generation: int, games: int) -> list[int]:
    """The score of each pair of teams, in half-games, of one generation against the declared player.

    The command plays its other matches too. They are not read.
    """
    declared = stage.declaration["evaluation"]
    out = run_dir.with_name(f"progress-g{generation}")
    shutil.rmtree(out, ignore_errors=True)
    options = {
        "--run-dir": str(run_dir),
        "--generation": str(generation),
        "--games": str(games),
        "--record-games": "2",
        "--progress-dir": str(out),
        "--evaluation-key": declared["key"],
        "--eval-dataset-dir": str(stage.teams),
        "--eval-dataset-hash": stage.team_file["sets"][0]["dataset_hash"],
        "--engine-data": str(base.engine_data(stage.root)),
        "--worker-python": str(stage.root / ".venv/bin/python"),
    }
    argv = ["nice", "-n", "19", str(stage.root / ".venv/bin/python"), "-m", "areneon_ml.loop"]
    argv += ["progress", "--allow-pruned", *(word for pair in options.items() for word in pair)]
    env = python_env(stage.root, stage.installed.node_bin)
    done = subprocess.run(
        argv, cwd=stage.root, env=env, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise Refused(f"the match of generation {generation} failed: {done.stderr[-400:]}")
    record = st.read_json(out / f"g{generation:06d}" / "progress.json")
    return pair_scores(record, declared["match"], games)


def pair_scores(record: Mapping[str, Any], match: str, games: int) -> list[int]:
    """Games 2k and 2k + 1 are pair k, once from each seat. A forfeit is a loss, a tie counts half."""
    half = {"candidate": 2, "tie": 1, "opponent": 0}
    rows = [row for row in record["games"] if row["match_id"] == match]
    if [row["game"] for row in rows] != list(range(games)):
        raise Refused(f"the match {match} does not have the {games} games asked for")
    points = []
    for row in rows:
        outcome = row["outcome"]
        if outcome["kind"] == "forfeit":
            points.append(0 if outcome["loser"] == "candidate" else 2)
        else:
            points.append(half[outcome["winner"]])
    return [points[i] + points[i + 1] for i in range(0, games, SEATS)]


# ---- a run on this machine's disk ----


def committed(run_dir: Path) -> list[int]:
    found = (GENERATION.fullmatch(path.name) for path in (run_dir / "generations").glob("g*"))
    return sorted(int(match[1]) for match in found if match)


def manifest(run_dir: Path, generation: int) -> dict[str, Any]:
    return st.read_json(run_dir / "generations" / f"g{generation:06d}" / "manifest.json")


def facts_of(run_dir: Path, generation: int, report: Mapping[str, Any]) -> dict[str, Any]:
    """What the result says of one generation, from its own records and the health check's report."""
    where = run_dir / "generations" / f"g{generation:06d}"
    trained = st.read_json(where / "train-report.json")
    metrics = st.read_json(run_dir / "metrics" / f"g{generation:06d}.json")
    roles = report["roles"]
    return {
        "generation": generation,
        "checkpoints": manifest(run_dir, generation)["checkpoints"],
        "seconds": sum(metrics["phase_ms"].values()) // 1000,
        "alarms": [
            f"{role}: {a['check']}" for role in sorted(roles) for a in roles[role]["alarms"]
        ],
    } | {
        f"{role}_{name}": value
        for role in ("preview", "battle")
        for name, value in (
            ("spread", roles[role]["state_spread"]),
            ("value_sd", roles[role]["value_sd"]),
            ("kl", trained[role]["approx_kl"]),
            ("clip", trained[role]["clip_fraction"]),
        )
    }


def ruled_out(stops: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Why a run is out: a collapsed network, or what the experiment's own limits would stop it for."""
    for row in rows:
        if row["alarms"]:
            return f"collapse at generation {row['generation']} ({', '.join(row['alarms'])})"
    last = rows[-stops["generations_in_a_row"] :]
    if len(last) < stops["generations_in_a_row"]:
        return None
    for name, limit in (("clip", stops["clip_ppm"]), ("kl", stops["kl_ppm"])):
        # A number that is not finite is stored as null: above every limit.
        if all(
            row[f"battle_{name}"] is None or row[f"battle_{name}"] * 1_000_000 > limit
            for row in last
        ):
            return f"battle {name} above its limit at generations {last[0]['generation']} to {last[-1]['generation']}"
    return None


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
    """Two packed copies of each run, written in turn over the same two files: one is always whole, and a file that is
    written over does not fill Drive's bin as a deleted one does."""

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
                packed.write_bytes(b"")  # so that the bin gets an empty file
                packed.unlink()
            (self.store.directory / f"copy-{run.key}-{slot}.json").unlink(missing_ok=True)


# ---- playing ----


Match = Callable[[Stage, Path, int, int], list[int]]


@dataclass
class Session:
    """What one Run all does: it goes on where the results directory says an earlier one stopped."""

    stage: Stage
    store: st.Store
    deadline: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    popen: Callable[..., Any] = subprocess.Popen
    check: Callable[[Stage, Path, int], dict[str, Any]] = health
    match: Match = evaluate
    pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(2))
    asked: dict[tuple[str, int], Future[None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.keeper = Keeper(self.store)
        self.games = {int(g): n for g, n in self.stage.declaration["evaluation"]["games"].items()}

    # -- what is stored --

    def rows(self, run: Run) -> list[dict[str, Any]]:
        return list((self.store.load(run.key) or {}).get("generations", []))

    def scores(self, run: Run) -> dict[int, list[int]]:
        """The matches of the weights this run has now: a generation that was played again is another one."""
        made = {row["generation"]: row["checkpoints"] for row in self.rows(run)}
        found = {g: self.store.load(f"match-{run.key}-g{g}") for g in self.games}
        return {
            g: value["pairs"]
            for g, value in found.items()
            if value is not None and value["checkpoints"] == made.get(g)
        }

    def out(self, run: Run) -> str | None:
        if self.stage.smoke:
            return None
        return ruled_out(self.stage.declaration["stops"], self.rows(run))

    def trained(self, run: Run) -> bool:
        return len(self.rows(run)) >= int(self.stage.declaration["generations"])

    def finished(self, run: Run) -> bool:
        return self.out(run) is not None or (
            self.trained(run) and self.scores(run).keys() == self.games.keys()
        )

    # -- one run --

    def play(self, run: Run) -> None:
        """Trains one run to its last generation, or until it is out. Its matches are played beside it."""
        if self.finished(run):
            print(f"{run.key}: already finished", flush=True)
            return
        folder = self.stage.folder(run)
        folder.mkdir(parents=True, exist_ok=True)
        config = json.dumps(self._config(run), indent=1)
        (folder / "config.json").write_text(config)
        run_dir = folder / "run"
        if not committed(run_dir):
            shutil.rmtree(run_dir, ignore_errors=True)
            if (generation := self.keeper.restore(run, run_dir)) is not None:
                print(f"{run.key}: goes on after generation {generation}", flush=True)
        self._drop_unknown(run, run_dir)
        tries, before = 0, -1
        while not self._look(run, run_dir):
            newest = len(committed(run_dir))
            tries = 1 if newest > before else tries + 1
            if tries > STARTS:
                raise Refused(
                    f"{run.key}: {STARTS} starts brought no generation. {self._tail(folder)}"
                )
            before = newest
            if self._train(run, run_dir) == CONFIG_REFUSED:
                raise Refused(f"{run.key}: the loop refused its config. {self._tail(folder)}")

    def _config(self, run: Run) -> dict[str, Any]:
        config = run_config(self.stage.root, self.stage.declaration, run)
        if self.stage.smoke:
            config = st.smoke_config(config, cpu=self.stage.cpu)
            config["seeds"]["run_key"] = run.key
        return config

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

    def _tail(self, folder: Path) -> str:
        return (folder / "loop.log").read_text(errors="replace")[-1200:]

    def _train(self, run: Run, run_dir: Path) -> int:
        """One start of the loop, watched; its exit code, or 0 when it was ended because the run is out."""
        step = loop_step(self.stage, run)
        with run_dir.with_name("loop.log").open("a") as log:
            child = self.popen(
                list(step.argv),
                cwd=step.cwd,
                env={**os.environ, **step.env},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while child.poll() is None:
                    if self._look(run, run_dir) and self.out(run) is not None:
                        return 0
                    if self.clock() > self.deadline:
                        raise Refused(
                            f"the time limit was reached in {run.key}. Run all again goes on from here"
                        )
                    self.sleep(POLL_SECONDS)
                return int(child.returncode)
            finally:
                end(child)

    def _look(self, run: Run, run_dir: Path) -> bool:
        """Takes in every new generation: its check, its copy, its match. True when nothing is left to train."""
        rows = self.rows(run)
        new = [g for g in committed(run_dir) if g > len(rows)]
        for generation in new:
            rows.append(facts_of(run_dir, generation, self.check(self.stage, run_dir, generation)))
            self.store.save(run.key, {"generations": rows})
            row = rows[-1]
            print(
                f"{run.key} generation {generation}: {row['seconds']} s, preview spread {row['preview_spread']}, "
                f"value_sd {row['preview_value_sd']}",
                flush=True,
            )
            if (why := self.out(run)) is not None:
                print(f"{run.key}: OUT, {why}", flush=True)
                return True
        due = [g for g in self.games if g <= len(rows) and g not in self.scores(run)]
        if new:
            self.keeper.save(run, run_dir, due)
        for generation in due:
            if (run.key, generation) not in self.asked:
                task = self.pool.submit(self._match, run, run_dir, generation)
                self.asked[run.key, generation] = task
        return self.trained(run) or self.out(run) is not None

    def _match(self, run: Run, run_dir: Path, generation: int) -> None:
        weights = manifest(run_dir, generation)["checkpoints"]
        pairs = self.match(self.stage, run_dir, generation, self.games[generation])
        self.store.save(f"match-{run.key}-g{generation}", {"checkpoints": weights, "pairs": pairs})
        share = 100 * statistics.fmean(pairs) / HALVES
        print(f"{run.key} generation {generation}: {share:.1f}% of the points", flush=True)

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

    # -- all of them --

    def runs(self) -> list[Run]:
        declared = self.stage.declaration
        return [Run(name, seed) for seed in declared["seeds"] for name in declared["variants"]]

    def play_all(self, *, second_seed: bool) -> None:
        """The first seed of every variant, then the second seed if it is wanted, still tells something and fits."""
        first = self.stage.declaration["seeds"][0]
        for run in self.runs():
            if run.seed == first:
                self.play(run)
        self.wait()
        self.clear()
        later = [run for run in self.runs() if run.seed != first]
        if not second_seed or not later:
            return
        if any(self.out(run) is not None for run in self.runs()):
            print("The second seed is left out: a variant is out already.")
            return
        if not any(self.rows(run) for run in later) and not self._fits(len(later)):
            print("The second seed is left out: it would pass the time limit.")
            return
        for run in later:
            self.play(run)
        self.wait()
        self.clear()

    def _fits(self, runs: int) -> bool:
        """Whether that many runs would finish by the time limit, at the speed of those before them."""
        took = [
            sum(row["seconds"] for row in self.rows(run)) for run in self.runs() if self.rows(run)
        ]
        # A quarter more: the time between the generations and the last matches are not in it.
        return bool(self.clock() + 1.25 * runs * max(took) <= self.deadline)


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
    if not seeds:
        return {"winner": None, "start": False, "why": "not finished: Run all again goes on"}
    early, late = sorted(int(g) for g in declaration["evaluation"]["games"])
    count = len(seeds[0][left[0]][late])
    times = declaration["standard_errors"]
    found: dict[str, Any] = {"seeds": len(seeds)}
    if len(left) == 1:
        winner, why = left[0], "the other variant is out"
    else:
        one, two = (pooled([seed[name] for seed in seeds], late, count) for name in left)
        lead, error = mean_and_error([a - b for a, b in zip(one, two, strict=True)])
        ahead = left[0] if lead > 0 else left[1]
        sign = 1 if lead > 0 else -1
        # With two seeds the leader has to lead in both.
        every = all(
            sign * (sum(seed[left[0]][late]) - sum(seed[left[1]][late])) > 0 for seed in seeds
        )
        found |= {"lead": abs(lead), "lead_error": error, "ahead": ahead}
        if lead != 0 and abs(lead) >= times * error and every:
            winner, why = ahead, f"it leads by at least {times} standard errors"
        else:
            winner = declaration["fallback"]
            why = "no difference beyond the noise, so the declared fallback"
    own = [seed[winner] for seed in seeds]
    common = len(own[0][early])  # the early match plays the first pairs of the late one
    before, after = pooled(own, early, common), pooled(own, late, common)
    gain, error = mean_and_error([b - a for a, b in zip(before, after, strict=True)])
    better = bool(gain > 0 and gain >= times * error)
    if not better:
        why += "; learns too slowly or has stopped; do not start E1 on this"
    return found | {
        "winner": winner,
        "start": better,
        "why": why,
        "gain": gain,
        "gain_error": error,
    }


#: What stands beside every verdict.
LIMITS = (
    "The question is which of the two rates the sheet experiment can use, not how strong its policy will be.",
    "The experiment's runs may have more games in a generation: then more optimiser steps, and a higher KL and clip fraction, than here.",
    "The errors cover the choice of games and not the luck of a run: two runs with the same settings can differ by some points.",
    "Only the control arm was played. The experiment also has the sheet arm, with the opponent's sheet as an input and open games.",
    "No damage rows were read here. The experiment's runs read them.",
)
COLUMNS = (
    *("generation", "seconds", "preview_spread", "preview_value_sd", "preview_kl", "preview_clip"),
    *("battle_spread", "battle_value_sd", "battle_kl", "battle_clip"),
)


def summarise(session: Session, commit: str) -> dict[str, Any]:
    """The block to send back. A run that is not finished is in it, and decides nothing."""
    declared = session.stage.declaration
    runs: list[dict[str, Any]] = []
    for run in session.runs():
        rows = session.rows(run)
        if not rows:
            continue
        shown = {
            str(g): dict(zip(("score", "error"), mean_and_error(pairs), strict=True))
            | {"games": SEATS * len(pairs)}
            for g, pairs in sorted(session.scores(run).items())
        }
        runs.append(
            {
                "variant": run.variant,
                "seed": run.seed,
                "out": session.out(run),
                "finished": session.finished(run),
                "hours": sum(row["seconds"] for row in rows) / 3600,
                "scores": shown,
                "generations": [[row[name] for name in COLUMNS] for row in rows],
            }
        )
    out = {
        name: next(
            (why for r in session.runs() if r.variant == name and (why := session.out(r))), None
        )
        for name in declared["variants"]
    }
    left = [name for name in declared["variants"] if out[name] is None]
    seeds = [
        {name: session.scores(Run(name, seed)) for name in left}
        for seed in declared["seeds"]
        if left and all(session.finished(Run(name, seed)) for name in left)
    ]
    return {
        "format": FORMAT,
        "commit": commit,
        "variants": declared["variants"],
        "columns": COLUMNS,
        "runs": runs,
        "verdict": verdict(declared, out, seeds),
        "notes": list(LIMITS),
    }


def complete(session: Session) -> bool:
    """Whether the first seed of every variant is finished: then there is a verdict."""
    first = session.stage.declaration["seeds"][0]
    return all(session.finished(run) for run in session.runs() if run.seed == first)
