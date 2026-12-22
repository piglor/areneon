"""The Team Preview label experiment on a rented Colab machine (docs/preview-labels-plan.md; standard library only).

`notebooks/preview-labels.ipynb` drives it. It builds on `scripts/preview_practice.py` (the owner's file, the older checkout, the driver,
the copies to Drive, the unit count) and adds the experiment's steps, each kept in the results folder when it is finished:

    teams -> label games -> queries -> training -> G1 -> G2 -> G3 -> Full against Blind

A later session reads finished steps back and goes on with the next. The gates run in that order and the first failure ends the run.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

from scripts import native_profile as base
from scripts import preview_labels_gates as gates
from scripts import preview_practice as pp
from scripts.preview_practice_analysis import whole_lines

Refused = base.Refused

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "config/experiments/preview-labels.json"
TRAINER = "scripts/preview_labels_train.py"
SOURCES = ("packages/team-dataset/src/preview-practice", "packages/team-dataset/src/preview-labels")
DRIVE_FOLDER = "areneon-preview-labels"
INPUTS_NAME = "preview-labels-inputs.zip"
PACK_COMMAND = "uv run --no-sync python scripts/preview_labels.py pack"
FINISHED_TEST = ".tmp/preview-opponent-test"
UNIT_LIMIT = 80.0
FULL_LIMITS = pp.Limits(vcpus=8, ram_gib=20, disk_gib=25)
SMOKE_LIMITS = pp.Limits(vcpus=2, ram_gib=6, disk_gib=12)
G2_QUERIES = 256
Json = dict[str, Any]


class NotFinished(Exception):
    """The time of this session is up: the finished part is kept and the next session goes on."""


# ---- the small file the owner uploads beside the network's ----


def earlier_teams(datasets: Path, names: Sequence[str]) -> list[str]:
    """The hash of every team of the named datasets: all training teams and all earlier evaluation teams."""
    found: set[str] = set()
    for path in (
        path for name in names for path in sorted((datasets / name).glob("records.*.jsonl"))
    ):
        with path.open(encoding="utf-8") as stream:
            found.update(json.loads(line)["canonical_team_hash"] for line in stream)
    return sorted(found)


def pack(test: Path, datasets: Path, names: Sequence[str], out: Path) -> dict[str, str]:
    """The finished test's plan and games, and the hashes of all earlier teams, in one file. Returns the SHA-256 of each part."""
    if "private-data" in {part for p in (test, datasets, out) for part in p.resolve().parts}:
        raise Refused("nothing under the private folder is ever packed")
    units = [
        line for path in sorted((test / "full").glob("units.*.jsonl")) for line in whole_lines(path)
    ]
    parts = {
        "finished-plan.json": (test / "plan.json").read_text(encoding="utf-8"),
        "finished-games.jsonl": "\n".join(sorted(units)) + "\n",
        "earlier-teams.txt": "\n".join(earlier_teams(datasets, names)) + "\n",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in parts.items()}


def find_network(folder: Path) -> Path:
    """The network's file: in this experiment's folder, or where the practice experiment left it."""
    beside = folder.parent / pp.DRIVE_FOLDER / pp.PACK_NAME
    return (
        beside
        if beside.is_file() and not (folder / pp.PACK_NAME).is_file()
        else folder / pp.PACK_NAME
    )


def unpack(design: Mapping[str, Any], archive: Path, to: Path) -> Path:
    """Unpacks the small file; every part must have the hash the design names."""
    if not archive.is_file():
        raise Refused(
            f"{archive.name} is not in the folder {DRIVE_FOLDER}. Make it on your own machine, in your clone of the repository, "
            f"with `{PACK_COMMAND}`, upload it there, then choose Run all again"
        )
    to.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as opened:
            parts = {name: opened.read(name) for name in design["inputs"]}
    except (zipfile.BadZipFile, KeyError) as exc:
        raise Refused(f"{archive.name} cannot be read or is not complete: upload it again") from exc
    for name, data in parts.items():
        if hashlib.sha256(data).hexdigest() != design["inputs"][name]:
            raise Refused(f"{name} in {archive.name} is not the file the plan names")
        (to / name).write_bytes(data)
    return to


# ---- the parts of the run ----


@dataclass(frozen=True)
class Task:
    """One call of the driver. The lines of a task that is not kept are made again on a new runtime."""

    kind: str
    name: str
    design: Json
    run_dir: Path
    opponent_run_dir: Path | None = None
    keep: bool = True
    #: Only the first so many matchups; None for all.
    units: int | None = None


def _nothing() -> None:
    pass


def timed_step(step: base.Step, minutes: float) -> str:
    """Runs one command with its output shown, for no longer than `minutes`."""
    print(f"== {step.name}", flush=True)
    try:
        subprocess.run(
            list(step.argv),
            cwd=step.cwd,
            env={**os.environ, **step.env},
            check=True,
            timeout=minutes * 60,
        )
    except subprocess.TimeoutExpired:
        raise NotFinished(f"the time of this session is up during: {step.name}") from None
    return ""


def retried(action: Callable[[], object], what: str, attempts: int = 10, pause: float = 30) -> None:
    """Writes to the results folder, tried again for a few minutes when Drive refuses."""
    for attempt in range(1, attempts + 1):
        try:
            action()
            return
        except OSError as exc:
            print(f"{what} could not be saved ({exc}), attempt {attempt} of {attempts}")
            if attempt < attempts:
                time.sleep(pause)
    raise Refused(f"{what} could not be saved in the results folder")


# ---- memory ----

#: Memory of a game process with one policy worker and with two (a match has two pairs), and what is left for the system and Drive.
#: Measured by the smoke with a tiny network, with room for the real one.
GIB_PER_PROCESS = {1: 1.6, 2: 2.4}
GIB_LEFT = 4.0


def available_gib(meminfo: str) -> float:
    found = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.MULTILINE)
    return 0.0 if found is None else int(found[1]) / (1 << 20)


def tree_gib(root: int, proc: Path = Path("/proc")) -> float:
    """The memory of every process below `root`; memory that processes share is counted once."""
    parents: dict[int, int] = {}
    for stat in proc.glob("[0-9]*/stat"):
        try:
            parents[int(stat.parent.name)] = int(stat.read_text().rpartition(")")[2].split()[1])
        except (OSError, IndexError):
            continue  # it ended meanwhile
    total, waiting = 0, [root]
    while waiting:
        parent = waiting.pop()
        for pid in [p for p, above in parents.items() if above == parent]:
            waiting.append(pid)
            try:
                rollup = (proc / str(pid) / "smaps_rollup").read_text()
            except OSError:
                continue
            total += sum(int(kb) for kb in re.findall(r"^Pss:\s+(\d+) kB", rollup, re.MULTILINE))
    return total / (1 << 20)


class MemoryWatch:
    """The largest memory of this process's children while it is open, looked at every few seconds."""

    def __init__(self, every: float = 3) -> None:
        self.most = 0.0
        self._every, self._over = every, threading.Event()
        self._thread = threading.Thread(target=self._look, daemon=True)

    def _look(self) -> None:
        while True:
            self.most = max(self.most, tree_gib(os.getpid()))
            if self._over.wait(self._every):
                return

    def __enter__(self) -> MemoryWatch:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._over.set()
        self._thread.join()


@dataclass
class Run:
    """One session's view of the experiment."""

    root: Path
    code: Path
    node_bin: Path
    design: Json
    work: Path
    results: pp.Results
    #: Holds the frozen pair and `run-config.json`.
    run_dir: Path
    #: Holds the finished test's datasets.
    test_datasets: Path
    inputs: Path
    trainer_python: Path
    device: str
    #: One per processor at most; fewer when the memory is short.
    most_processes: int
    session: str
    started: float
    units_per_hour: float
    max_hours: float
    #: The smoke's tiny network may be trained on a CPU; the real one is not.
    train_on_cpu: bool = False
    call: Callable[[base.Step, float], str] = timed_step
    shell: base.Runner = base.shell
    #: Between two attempts to write to the results folder.
    pause: float = 30
    #: Datasets made on this runtime: id to hash.
    datasets: dict[str, str] = field(default_factory=dict)
    #: What each part of this session needed.
    memory: dict[str, Json] = field(default_factory=dict)
    #: The file with games that may not be in the results folder.
    unsaved: Path | None = None

    def path(self, name: str) -> Path:
        return self.work / name

    # -- finished steps --

    def kept(self, name: str, make: Callable[[], Json]) -> Json:
        """The step's result from the results folder, or a new one, kept there."""
        file = self.results.folder / f"{name}.json"
        if file.is_file():
            return pp.read_json(file)
        value = make()
        local = self.path(f"steps/{name}.json")
        pp.write_whole(local, json.dumps(value))
        self.unsaved = local
        self.save(lambda: pp.write_whole(file, json.dumps(value)), f"the step {name}")
        self.unsaved = None
        hours = (time.monotonic() - self.started) / 3600
        self.save(
            lambda: self.results.record_hours(self.session, hours, self.units_per_hour), "the hours"
        )
        return value

    def save(self, action: Callable[[], object], what: str) -> None:
        retried(action, what, pause=self.pause)

    def time_for(self, what: str) -> float:
        """The minutes that are left; asked before every step that costs time."""
        if (minutes := self.minutes()) <= 0:
            raise NotFinished(f"no time is left for: {what}")
        return minutes

    def step(self, step: base.Step) -> None:
        """One command that costs time, within what is left of the session."""
        self.call(step, self.time_for(step.name))

    def process_count(self, workers: int) -> int:
        """As many game processes as the processors and the free memory allow."""
        free = available_gib(Path("/proc/meminfo").read_text())
        return max(1, min(self.most_processes, int((free - GIB_LEFT) / GIB_PER_PROCESS[workers])))

    def minutes(self) -> float:
        """What is left of this session, by its own limit and by the units of all sessions."""
        elapsed = (time.monotonic() - self.started) / 60
        units = self.results.units() + elapsed / 60 * self.units_per_hour
        for s in self.results.sessions():
            if s["session"] == self.session:
                units -= s["hours"] * s["units_per_hour"]
        by_units = (UNIT_LIMIT - units) / self.units_per_hour * 60
        return min(self.max_hours * 60 - elapsed, by_units)

    # -- the driver --

    def drive(self, task: Task) -> list[Json]:
        """Plays or asks what the design lists and returns the finished lines. Goes on from the lines already there."""
        name = task.name
        file, out = self.path(f"{name}.design.json"), self.path(f"{name}.jsonl")
        pp.write_whole(file, json.dumps(task.design))
        if task.keep:
            self.results.restore(out)
        wanted = len(task.design.get("queries") or task.design["matchups"])
        wanted = min(wanted, task.units or wanted)
        if len(found := self.lines(out)) < wanted:
            minutes = self.time_for(name)
            workers = 2 if "opponent_pair" in task.design else 1
            processes = self.process_count(workers)
            stage = pp.Stage(
                code=self.code,
                node_bin=self.node_bin,
                design=file,
                run_dir=task.run_dir,
                datasets=self.path("datasets"),
                out=out,
                processes=processes,
                machine=self.session,
                kind=task.kind,
                opponent_run_dir=task.opponent_run_dir,
                units=task.units,
            )
            print(f"== {name}: {processes} game processes", flush=True)
            keeper = pp.Keeper(self.results, out, self.session, self.started, self.units_per_hour)
            trouble = None
            try:
                with MemoryWatch() as memory:
                    done = pp.play(
                        stage, minutes, keeper.tick_while_playing if task.keep else _nothing
                    )
            finally:
                if task.keep and not keeper.finish(pause=self.pause):
                    self.unsaved = out
                    trouble = f"the last lines of {name} could not be copied to the results folder"
            each = round(memory.most / processes, 2)
            print(
                f"{name}: at most {memory.most:.1f} GiB, {each} GiB for each game process with {workers} policy worker(s)"
            )
            self.memory[name] = {
                "policy_workers": workers,
                "processes": processes,
                "gib_per_process": each,
            }
            if trouble:
                raise Refused(trouble)
            if not done:
                raise NotFinished(f"the time of this session is up during: {name}")
            found = self.lines(out)
        return found

    @staticmethod
    def lines(path: Path) -> list[Json]:
        rows = [json.loads(line) for line in whole_lines(path)]
        return [row for row in rows if row["id"] != "design"]

    def torch(self, command: str, name: str, job: Json) -> Json:
        """One call of the trainer, in the interpreter of the older checkout."""
        out = self.path(f"{name}.out.json")
        job = {
            **job,
            "engine_data": str(pp.engine_data(self.code, self.design)),
            "device": self.device,
            "out": str(out),
        }
        file = self.path(f"{name}.job.json")
        pp.write_whole(file, json.dumps(job))
        argv = (str(self.trainer_python), str(self.root / TRAINER), command, "--job", str(file))
        self.step(base.Step(f"{command}: {name}", argv, str(self.code)))
        return pp.read_json(out)


# ---- teams and matchups ----


def generate_step(
    run: Run, name: str, spec: Mapping[str, Any], references: Sequence[Path], out: Path
) -> base.Step:
    teams = f"config/teams/{run.design['format_id']}"
    argv = [str(run.node_bin / "node"), "packages/team-dataset/scripts/generate.ts", "generate"]
    options = {
        "config": f"{teams}/{spec['config']}",
        "labels": f"{teams}/labels.json",
        "format": run.design["format_id"],
        "out": str(out),
        "dataset-id": name,
        "generation-key": hashlib.sha256(
            f"{run.design['key']}|{name}|generation".encode()
        ).hexdigest(),
        "assignment-key": hashlib.sha256(
            f"{run.design['key']}|{name}|assignment".encode()
        ).hexdigest(),
        "validation": str(spec["teams"]),
        # Only the validation teams are played. The project's reader takes a dataset only with all three splits, so the others are small.
        "dev": "1",
        "training": "1",
        "generator-commit": run.design["code_commit"],
        "progress-every": "100000",
    }
    argv += [text for key, value in options.items() for text in (f"--{key}", value)]
    argv += [text for path in references for text in ("--reference", str(path))]
    return base.Step(f"teams: {name}", tuple(argv), str(run.code))


def make_teams(run: Run) -> None:
    """Makes the experiment's datasets from public keys. Each refuses the teams of the ones before it, and has a pinned hash."""
    made: list[Path] = []
    wrong = {}
    for name, spec in run.design["datasets"].items():
        out = run.path("datasets") / name
        records = out / "records.validation.jsonl"
        if not (out / "manifest.json").is_file():
            shutil.rmtree(out, ignore_errors=True)
            run.step(generate_step(run, name, spec, made, out))
        run.time_for(f"checking the teams of {name}")
        found = pp.dataset_hash(run.code, run.node_bin, out, run.design["format_id"], run.shell)
        if found != spec["dataset_hash"]:
            wrong[name] = found
        run.datasets[name] = found
        made.append(records)
    if wrong:
        raise Refused(f"the teams made here are not the planned ones: {json.dumps(wrong)}")


@dataclass(frozen=True)
class Pick:
    """Which teams of the datasets named `<part>-<half>` meet: so many matchups of each half, in the order of a hash with `salt`."""

    part: str
    salt: str
    per_half: int
    skip: frozenset[str]


def matchups(run: Run, pick: Pick) -> list[Json]:
    """The matchups, the halves in turn. Each team is used once; no team with Illusion and none of `skip`."""
    columns = []
    for half in run.design["halves"]:
        name = f"{pick.part}-{half}"
        file = run.path("datasets") / name / "records.validation.jsonl"
        records = [json.loads(line) for line in whole_lines(file)]
        free = {r["canonical_team_hash"] for r in records if "Ability: Illusion" not in r["paste"]}
        ranked = sorted(
            free - pick.skip,
            key=lambda t: hashlib.sha256(
                f"{run.design['key']}|{pick.salt}|{t}".encode()
            ).hexdigest(),
        )
        if len(ranked) < 2 * pick.per_half:
            raise Refused(
                f"{name} holds {len(ranked)} usable teams, {2 * pick.per_half} are needed"
            )
        columns.append(
            [
                {
                    "half": half,
                    "own": ranked[2 * k],
                    "foe": ranked[2 * k + 1],
                    "seat": f"p{k % 2 + 1}",
                }
                for k in range(pick.per_half)
            ]
        )
    return [matchup for together in zip(*columns, strict=True) for matchup in together]


def base_design(run: Run, key: str, part: str, found: list[Json], earlier: Sequence[str]) -> Json:
    halves = [
        {
            "half": half,
            "dataset_id": f"{part}-{half}",
            "dataset_hash": run.datasets[f"{part}-{half}"],
            "prior": prior,
        }
        for half, prior in run.design["halves"].items()
    ]
    shared = {name: run.design[name] for name in ("format_id", "showdown_commit", "pair")}
    return {
        "schema_version": 1,
        "key": f"{run.design['key']}/{key}",
        **shared,
        "halves": halves,
        "earlier_teams": list(earlier),
        "matchups": found,
    }


def owners_earlier_teams(run: Run) -> frozenset[str]:
    return frozenset((run.inputs / "earlier-teams.txt").read_text().split())


def label_design(run: Run) -> Json:
    """The label games. Their teams are in no training set and no earlier evaluation, by the owner's list of all earlier teams."""
    labels = run.design["labels"]
    pick = Pick("label", "label", labels["matchups_per_half"], owners_earlier_teams(run))
    extra = {name: labels[name] for name in ("choices", "kept_back_every")}
    return base_design(run, "labels", "label", matchups(run, pick), []) | extra


def match_design(run: Run, name: str, taken: Sequence[Json]) -> Json:
    """The matchups of one match: none of the earlier teams, of the label teams, or of a match before it."""
    used = {team for design in taken for m in design["matchups"] for team in (m["own"], m["foe"])}
    each = run.design["matches"][name] // len(run.design["halves"])
    pick = Pick("match", name, each, owners_earlier_teams(run) | used)
    return base_design(run, name, "match", matchups(run, pick), sorted(used))


# ---- queries ----


def foe_six(view: Mapping[str, Any]) -> list[str]:
    """The opponent's six as our player is shown them."""
    prefix = f"|poke|{'p2' if view['seat'] == 'p1' else 'p1'}|"
    return [line.removeprefix(prefix) for line in view["channel"] if line.startswith(prefix)]


def label_number(row: Mapping[str, Any]) -> int:
    return int(row["id"].removeprefix("label-"))


def label_queries(labels: Sequence[Json]) -> list[Json]:
    """Per matchup what the network is asked: with the real six, with another matchup's, and with the fixed six.

    The other matchup is the next one of the same half on the same side of the kept-back split. The fixed six are those the first label
    matchup shows, for every matchup.
    """
    rows = sorted(labels, key=label_number)
    fixed = foe_six(rows[0]["view"])
    groups: dict[tuple[str, bool], list[Json]] = {}
    for row in rows:
        groups.setdefault((row["half"], row["kept_back"]), []).append(row)
    out = []
    for group in groups.values():
        for k, row in enumerate(group):
            m = label_number(row)
            other = foe_six(group[(k + 1) % len(group)]["view"])
            out += [
                {"id": f"full-{m}", "matchup": m},
                {"id": f"shuffled-{m}", "matchup": m, "six": other},
                {"id": f"blind-{m}", "matchup": m, "six": fixed},
            ]
    return out


def finished_queries(run: Run, plan: Mapping[str, Any]) -> tuple[Json, dict[str, list[str]]]:
    """The finished test's 160 matchups from both seats, and for each the test's eight choices in both lead orders."""
    halves = [
        {
            "half": d["half"],
            "dataset_id": Path(d["path"]).name,
            "dataset_hash": d["hash"],
            "prior": run.design["halves"][d["half"]],
        }
        for d in plan["datasets"]
    ]
    found: list[Json] = []
    queries: list[Json] = []
    wanted: dict[str, list[str]] = {}
    for own in plan["owns"]:
        orders = []
        for choice in own["choices"]:
            (a, b), back = choice["leads"], "".join(map(str, choice["back"]))
            orders += [f"{a}{b}{back}", f"{b}{a}{back}"]
        for o, opponent in enumerate(own["opponents"]):
            for seat in ("p1", "p2"):
                name = f"g1-{own['i']}-{o}-{seat}"
                queries.append({"id": name, "matchup": len(found)})
                found.append(
                    {"half": own["half"], "own": own["team"], "foe": opponent, "seat": seat}
                )
                wanted[name] = orders
    shared = {name: run.design[name] for name in ("format_id", "showdown_commit", "pair")}
    key = f"{run.design['key']}/g1"
    return {
        "schema_version": 1,
        "key": key,
        **shared,
        "halves": halves,
        "earlier_teams": [],
        "matchups": found,
        "queries": queries,
    }, wanted


# ---- the steps of the judgement ----


class Experiment:
    """The steps, made when they are first needed. Weights of the trained pairs go to the results folder until the end."""

    def __init__(self, run: Run) -> None:
        self.run = run
        self.trained = run.path("trained")
        self.stored = run.results.folder / "trained"

    # -- data --

    def labels(self, matchups: int | None = None) -> tuple[Json, list[Json]]:
        """The label games of the first so many matchups, or of all, in the matchups' order."""
        design = label_design(self.run)
        task = Task("labels", "labels", design, self.run.run_dir, units=matchups)
        rows = sorted(self.run.drive(task), key=label_number)
        return design, rows if matchups is None else [r for r in rows if label_number(r) < matchups]

    def label_games(self) -> Json:
        """Plays the label games and counts the failed ones after a quarter, a half and all of them. Too many stop it there."""
        for matchups in (*self.run.design["labels"]["failures_counted_after"], None):
            failed = [f for row in self.labels(matchups)[1] for f in row["failed"]]
            found = {"label_games": len(failed), "failed_share": sum(failed) / len(failed)}
            if found["failed_share"] > gates.MOST_FAILED:
                break
        return found

    def queries(self) -> Path:
        """Everything the networks are asked. Made again on a new runtime: it takes minutes and is always the same."""
        design, rows = self.labels()
        asked = {**design, "queries": label_queries(rows)}
        self.run.drive(Task("queries", "queries", asked, self.run.run_dir, keep=False))
        return self.run.path("queries.jsonl")

    def finished(self) -> tuple[Path, dict[str, list[str]], Json]:
        plan = pp.read_json(self.run.inputs / "finished-plan.json")
        design, wanted = finished_queries(self.run, plan)
        for half in design["halves"]:  # the finished test's teams lie with the owner's network file
            target = self.run.path("datasets") / half["dataset_id"]
            if not target.exists():
                target.symlink_to((self.run.test_datasets / half["dataset_id"]).resolve())
        self.run.drive(Task("queries", "g1-queries", design, self.run.run_dir, keep=False))
        return self.run.path("g1-queries.jsonl"), wanted, plan

    # -- training --

    def train(self, name: str) -> Json:
        def make() -> Json:
            self.labels()
            if self.run.device == "cpu" and not self.run.train_on_cpu:
                raise Refused(
                    "the label games are played, but this machine has no GPU to train on: go on in Colab with the same results folder"
                )
            queries = self.queries()
            spec = self.run.design["training"]
            job = {
                "run_dir": str(self.run.run_dir),
                "pair": self.run.design["pair"],
                "labels": str(self.run.path("labels.jsonl")),
            }
            job |= {
                "queries": str(queries),
                "export_dir": str(self.trained),
                "variant": spec["networks"][name]["variant"],
            }
            job |= {"settings": spec["settings"] | {"seed": spec["networks"][name]["seed"]}}
            if "matchups" in spec["networks"][name]:
                job["matchups"] = spec["networks"][name]["matchups"]
            report = self.run.torch("train", f"train-{name}", job)
            copy = partial(shutil.copytree, self.trained, self.stored, dirs_exist_ok=True)
            self.run.save(copy, f"the trained network {name}")
            return report

        return self.run.kept(f"train-{name}", make)

    def pair(self, name: str) -> Json:
        ids = self.train(name)["pair"]
        policy = pp.sample_policy_id(
            ids["preview"], ids["battle"], self.run.design["feature_set_hash"]
        )
        return {
            **ids,
            "sample_policy_id": policy,
            "encoder_version": self.run.design["pair"]["encoder_version"],
        }

    def training(self) -> Json:
        """Every network; then the judged one's report, with a short one of each."""
        reports = {name: self.train(name) for name in self.run.design["training"]["networks"]}
        curve = {
            str(r["matchups"]): r["kept_back_loss"]
            for name, r in reports.items()
            if name.startswith("full") and name != "full-2"
        }
        others = {
            name: {k: r[k] for k in ("kept_back_loss", "training_loss", "best_pass", "passes")}
            for name, r in reports.items()
        }
        return reports["full"] | {
            "networks": others,
            "kept_back_loss_by_matchups": curve,
        }

    # -- gates --

    def score(
        self,
        name: str,
        network: tuple[Path, Mapping[str, str]],
        queries: Path,
        wanted: Mapping[str, list[str]],
    ) -> Json:
        run_dir, pair = network
        job = {"run_dir": str(run_dir), "pair": pair, "queries": str(queries), "wanted": wanted}
        return self.run.torch("score", f"score-{name}", job)

    def g1(self) -> Json:
        def make() -> Json:
            queries, wanted, plan = self.finished()
            games = whole_lines(self.run.inputs / "finished-games.jsonl")
            repetitions = 1 + max(int(json.loads(line)["id"].split("-")[0]) for line in games)
            results, values, halves = gates.finished_test(plan, games, repetitions)
            out = {"turn_1_value": gates.opponent_correlation(values, results, halves)}
            for name in ("full", "full-2", "shuffled"):
                found = self.score(f"g1-{name}", (self.trained, self.pair(name)), queries, wanted)
                wins = {key: value["win"] for key, value in found.items()}
                guess = gates.predictions(wins, len(plan["owns"]), repetitions)
                out[name] = gates.opponent_correlation(guess, results, halves)
            return out

        return self.run.kept("g1", make)

    def g2(self) -> Json:
        def make() -> Json:
            queries, (_, rows) = self.queries(), self.labels()
            kept = [row["id"].removeprefix("label-") for row in rows if row["kept_back"]][
                :G2_QUERIES
            ]
            wanted: dict[str, list[str]] = {
                f"{v}-{m}": [] for v in ("full", "shuffled") for m in kept
            }

            def change(name: str, network: tuple[Path, Mapping[str, str]]) -> float:
                found = self.score(f"g2-{name}", network, queries, wanted)
                before, after = (
                    [found[f"{v}-{m}"]["play"] for m in kept] for v in ("full", "shuffled")
                )
                return round(gates.moved_probability(before, after), 4)

            original = change("original", (self.run.run_dir, self.run.design["pair"]))
            full = change("full", (self.trained, self.pair("full")))
            return {"moved": full, "original_moved": original, "decisions": len(kept)}

        return self.run.kept("g2", make)

    def match(self, name: str, opponent: Json, opponent_dir: Path) -> Json:
        def make() -> Json:
            taken = [label_design(self.run)]
            if name != "g3":
                taken.append(match_design(self.run, "g3", taken))
            design = match_design(self.run, name, taken)
            design |= {"pair": self.pair("full"), "opponent_pair": opponent}
            return gates.match_score(
                self.run.drive(Task("matches", name, design, self.trained, opponent_dir))
            )

        return self.run.kept(f"match-{name}", make)

    def g3(self) -> Json:
        return self.match("g3", self.run.design["pair"], self.run.run_dir)

    def blind(self) -> Json:
        fixed = foe_six(self.labels()[1][0]["view"])
        return self.match("blind", self.pair("blind") | {"blind_to": fixed}, self.trained)

    def steps(self) -> dict[str, gates.Step]:
        return {
            "labels": self.label_games,
            "training": self.training,
            "g1": self.g1,
            "g2": self.g2,
            "g3": self.g3,
            "blind": self.blind,
        }

    def judge(self) -> Json:
        make_teams(self.run)
        if self.stored.is_dir():  # trained in an earlier session
            shutil.copytree(self.stored, self.trained, dirs_exist_ok=True)
        result = gates.judge(self.steps())
        return self.run.kept("result", lambda: result)

    def forget(self) -> None:
        """Deletes the networks this experiment trained."""
        for folder in (self.trained, self.stored):
            pp.forget(folder)


# ---- the older checkout ----


def identity(root: Path) -> str:
    """Names the results folder: another plan, driver, trainer or gate never goes on from older steps."""
    files = [
        root / DESIGN,
        root / TRAINER,
        root / "scripts/preview_labels_gates.py",
        root / "scripts/preview_labels.py",
    ]
    files += sorted(path for folder in SOURCES for path in (root / folder).glob("*.ts"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return f"run-{digest.hexdigest()[:12]}"


def place_driver(root: Path, code: Path) -> None:
    """Puts this commit's driver into the older checkout. Nothing else of that checkout changes."""
    for folder in SOURCES:
        shutil.rmtree(code / folder, ignore_errors=True)
        shutil.copytree(root / folder, code / folder)
    shutil.copyfile(root / pp.SCRIPT, code / pp.SCRIPT)


def install_trainer(
    code: Path, call: Callable[[base.Step], str] = base.run_step, shell: base.Runner = base.shell
) -> tuple[Path, str]:
    """The interpreter that trains, and its device: a second environment with this driver's CUDA, or the policy worker's on a CPU."""
    try:
        index = base.cuda_index(shell(["nvidia-smi"]))
    except (Refused, OSError):
        return code / ".venv/bin/python", "cpu"
    python = code / ".tmp/gpu-venv/bin/python"
    marker = code / ".tmp/preview-labels-trainer"
    if not marker.is_file():
        uv = (sys.executable, "-m", "uv")
        pip = (*uv, "pip", "install", "--python", str(python))
        torch = ("--index-url", f"https://download.pytorch.org/whl/{index}")
        own = (
            "--no-deps",
            "--no-sources",
            "-e",
            str(code / "ml"),
            "-e",
            str(code / "packages/schema/python"),
        )
        for name, argv in (
            (
                "the trainer's interpreter",
                (*uv, "venv", "--python", "3.12", str(code / ".tmp/gpu-venv")),
            ),
            (f"torch for the GPU ({index})", (*pip, base.torch_requirement(code), *torch)),
            ("the trainer's requirements", (*pip, *base.runtime_requirements(code))),
            ("the project's own packages", (*pip, *own)),
        ):
            call(base.Step(name, argv, str(code)))
        marker.touch()
    return python, "cuda"


# ---- the smoke: a tiny random pair, real teams, a few games, every step ----


def smoke_inputs(run: Run) -> None:
    """A made-up finished test on teams of the match datasets: 4 own teams, 4 opponents each, 8 choices, 4 repetitions."""
    rng = random.Random(0)
    owns, games = [], []
    orders = ("1234", "1356", "1425", "1536", "1624", "2345", "2413", "2516")
    run.inputs.mkdir(parents=True, exist_ok=True)
    (run.inputs / "earlier-teams.txt").write_text("0" * 64 + "\n")
    rows = matchups(run, Pick("match", "smoke", 10, frozenset()))
    for i in range(4):
        half = list(run.design["halves"])[i % 2]
        teams = [t for m in rows if m["half"] == half for t in (m["own"], m["foe"])][
            5 * (i // 2) :
        ][:5]
        choices = [
            {"leads": [int(order[0]), int(order[1])], "back": [int(order[2]), int(order[3])]}
            for order in orders
        ]
        owns.append(
            {"i": i, "half": half, "team": teams[0], "opponents": teams[1:], "choices": choices}
        )
        for o in range(4):
            for r in range(4):
                played = [
                    {"score2": rng.choice([0, 2]), "v1_ppm": rng.randrange(1_000_000)}
                    for _ in choices
                ]
                games.append(json.dumps({"id": f"{r}-{i}-{o}", "games": played}))
    datasets = [
        {"half": h, "path": f"match-{h}", "hash": run.datasets[f"match-{h}"]}
        for h in run.design["halves"]
    ]
    pp.write_whole(
        run.inputs / "finished-plan.json", json.dumps({"datasets": datasets, "owns": owns})
    )
    pp.write_whole(run.inputs / "finished-games.jsonl", "\n".join(games) + "\n")


def smoke_design(design: Mapping[str, Any], pair: Mapping[str, str]) -> Json:
    """The plan with the same teams, a tiny pair, 2 x 10 label matchups of two choices, short training and matches of four pairs."""
    networks = {
        name: {**n, **({"matchups": 10} if "matchups" in n else {})}
        for name, n in design["training"]["networks"].items()
    }
    settings = {
        **design["training"]["settings"],
        "matchups_per_step": 4,
        "least_passes": 1,
        "most_passes": 2,
    }
    return {
        **design,
        "pair": dict(pair),
        "labels": {
            "matchups_per_half": 10,
            "kept_back_every": 5,
            "choices": {"network": 1, "random": 1},
            "failures_counted_after": [5, 10],
        },
        "training": {"settings": settings, "networks": networks},
        "matches": {"g3": 4, "blind": 4},
    }


def smoke(run: Run) -> Json:
    """Every step once, whatever the gates say; then the judgement, which stops at the first gate a random network fails."""
    make_teams(run)
    if not (run.inputs / "finished-plan.json").is_file():
        smoke_inputs(run)
    experiment = Experiment(run)
    played = {name: step() for name, step in experiment.steps().items()}
    memory = run.kept("memory", lambda: run.memory)
    result = experiment.judge()
    if result["verdict"].startswith("pass"):
        raise Refused(
            f"the smoke did not pass: a random network cannot reach the verdict {result['verdict']!r}"
        )
    print(
        f"The smoke passed: every step ran, and the judgement was {result['verdict']!r}, as a random network should give."
    )
    return {
        "smoke_only": True,
        "steps": sorted(played),
        "verdict": result["verdict"],
        "teams": run.datasets,
        "memory": memory,
    }


def sentences(result: Mapping[str, Any]) -> str:
    """The result in plain words."""
    lines = [f"{result['verdict'].upper()}: {result['meaning']}"]
    for name, value in result.get("g1", {}).items():
        lines.append(
            f"G1 {name}: correlation {value['correlation']:.2f}, lower bound {value['lower_bound']:.2f} (needs more than {gates.G1_FLOOR})"
        )
    if (swap := result.get("g2")) is not None:
        lines.append(
            f"G2: the swap moves {swap['moved']:.3f} (needs {gates.G2_FLOOR}); the original network {swap['original_moved']:.3f}"
        )
    for name, title in (("g3", "G3, against the original"), ("blind", "Full against Blind")):
        if (found := result.get(name)) is not None:
            lines.append(
                f"{title}: {found['score']:.1f}%, lower bound {found['lower_bound']:.1f}% over {found['pairs']} pairs (needs more than 50)"
            )
    return "\n".join(lines)


# ---- the command on the owner's machine ----


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Pack the small file the label notebook needs.")
    parser.add_argument("action", choices=["pack"])
    parser.add_argument("--finished-test", type=Path, default=ROOT / FINISHED_TEST)
    parser.add_argument("--datasets", type=Path, default=ROOT / pp.DATASETS)
    parser.add_argument("--out", type=Path, default=ROOT / ".tmp" / INPUTS_NAME)
    args = parser.parse_args(argv)
    design = pp.read_json(ROOT / DESIGN)
    planned = design["inputs"]
    try:
        found = pack(args.finished_test, args.datasets, design["earlier_datasets"], args.out)
    except (Refused, OSError, KeyError, ValueError) as exc:
        print(f"not packed: {exc}", file=sys.stderr)
        return 1
    if wrong := sorted(name for name in found if found[name] != planned.get(name)):
        print(f"not the planned files: {', '.join(wrong)} ({json.dumps(found)})", file=sys.stderr)
        return 1
    print(f"{args.out.stat().st_size / 1e6:.1f} MB: {args.out}")
    print(
        f"Upload it to the folder {DRIVE_FOLDER} of your own Google Drive, beside {pp.PACK_NAME}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
