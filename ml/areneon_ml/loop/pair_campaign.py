"""``python -m areneon_ml.loop.pair_campaign``: a learned pair's part of the native campaign.

One command for the machine that has the pair's checkpoints (``docs/native-pair-campaign.md``):

1. a small sample of battles, from which the hours of everything below are estimated. Without
   ``--max-hours`` it asks before it goes on;
2. the pair's own tests T1 to T3 (:mod:`areneon_ml.loop.pair_tests`), in that order. It stops at
   the first one that is not passed;
3. the pair's battles of the campaign: every fourth of the first ``min_battles`` battles of the
   rule. The scripted three quarters are played elsewhere, under the same identity and results;
4. ``files.json``: every file the ledger step needs, with its size and SHA-256.

A battle on which the two engines differ, or that the referee could not play, stops it: the
campaign does not pass then, and every further hour is wasted.

It can be stopped at any time and started again with the same command: whole battles are kept, the
rest of a shard is played on. The hours of all its starts count towards ``--max-hours``.

The run directory is only read. Everything is written to ``<run-dir>.campaign/``, which is locked
while the command runs. No credential may be in its environment, since every process it starts
would inherit it.

Exit status: 0 done, 1 the pair did not pass or the engines differ, 2 the request is wrong, 3 not
finished (a limit, a signal, or no yes to the estimate): the same command goes on.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import getpass
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.loop import layout, pair_tests, tether
from areneon_ml.loop.native_check_rule import NativeCheckRuleError, load_native_check_rule
from areneon_ml.loop.pair_identity import PairIdentityError, pair_identity
from areneon_ml.loop.run_limits import is_secret

FORMAT = "pair-campaign/1"
STATE, FILES, LOCK, LOGS = "campaign.json", "files.json", ".lock", "logs"
IDENTITY, RESULTS, HEALTH = "pair-identity.json", "pair-tests.json", "pair-tests.health.json"
#: The mixes a battle's index takes in turn; the pair plays the last.
MIXES = 4
#: More than the steps asked for, so that battles shorter than the sample's need no second round.
STEPS_MARGIN = 1.1
#: The estimate leaves out the start of every process and the few larger battles of a small sample.
HOURS_MARGIN = 1.25
#: Battles per process of the sample: the pair's, and those of each scripted player.
SAMPLE_PAIR, SAMPLE_SCRIPTED = 6, 2
POLL_SECONDS = 5.0
DONE, FAILED, WRONG, UNFINISHED = 0, 1, 2, 3


class CampaignError(Exception):
    """Ends the command; the message states the rule, never a path or a value of a battle."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def wrong(message: str) -> CampaignError:
    return CampaignError(WRONG, message)


# ---- what is played ----


@dataclasses.dataclass(frozen=True)
class Host:
    """The programs and files of the machine (``scripts/setup-run-host.sh`` installs them)."""

    node: str
    python: Path
    native: Path
    engine_data: Path
    dataset: Path


@dataclasses.dataclass(frozen=True)
class Pair:
    run_dir: Path
    generation: int
    member: str | None
    identity: Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class Job:
    """One process: its command, and the shard it adds battles to (None: another command)."""

    name: str
    command: tuple[str, ...]
    shard: Path | None = None


def fork_commit(root: Path = REPO) -> str:
    """The native engine's commit this checkout pins."""
    done = subprocess.run(
        ["git", "ls-tree", "HEAD", "vendor/ninjask"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    words = done.stdout.split()
    if done.returncode != 0 or len(words) < 3:  # noqa: PLR2004
        raise wrong("the checkout does not name the native engine's commit")
    return words[2]


@dataclasses.dataclass(frozen=True)
class Commands:
    pair: Pair
    host: Host
    fork: str
    out: Path
    shards: int

    def battles(self, folder: str, shard: int, first: int, end: int, *more: str) -> Job:
        """Battles ``first`` to ``end - 1`` of one shard; those already in its file are kept."""
        path = self.out / folder / f"shard-{shard:03d}.jsonl"
        member = () if self.pair.member is None else ("--pair-member", self.pair.member)
        command = (
            self.host.node, str(REPO / "packages/team-dataset/scripts/native-campaign.ts"),
            "shard", "--fork-commit", self.fork, "--shard", f"{shard}/{self.shards}",
            "--from", str(first), "--battles", str(end), "--pool", f"dataset:{self.host.dataset}",
            "--pair-run-dir", str(self.pair.run_dir),
            "--pair-generation", str(self.pair.generation), *member,
            "--pair-python", str(self.host.python),
            "--pair-engine-data", str(self.host.engine_data),
            "--native-python", str(self.host.python),
            "--native-data", str(self.host.native / "data"),
            "--native-module", str(self.host.native / "python"),
            "--native-threads", "1", "--out", str(path), *more,
        )  # fmt: skip
        return Job(f"{folder}-{shard:03d}", command, path)

    @property
    def record(self) -> Path:
        """Where the evaluation's record is kept; its other files stay in the logs."""
        return self.out / "progress" / f"g{self.pair.generation:06d}" / "progress.json"

    @property
    def evaluation(self) -> Path:
        return self.out / LOGS / "progress"

    def strength(self, games: int) -> Job:
        """T2's evaluation: the pair against its own generation 0, and as little else as the
        command allows."""
        member = () if self.pair.member is None else ("--member", self.pair.member)
        command = (
            str(self.host.python), "-I", "-m", "areneon_ml.loop", "progress",
            "--run-dir", str(self.pair.run_dir), "--generation", str(self.pair.generation),
            *member, "--engine-data", str(self.host.engine_data), "--games", "2",
            "--record-games", "2", "--anchors", "0", "--anchor-games", str(games),
            "--progress-dir", str(self.evaluation), "--node", self.host.node,
            "--worker-python", str(self.host.python),
        )  # fmt: skip
        return Job("strength", command)


# ---- playing it ----


class Shards:
    """What the shard files hold, read as they grow. A line half written is left for later."""

    def __init__(self) -> None:
        self.read: dict[Path, int] = {}
        self.lines: dict[Path, dict[int, dict[str, Any]]] = {}

    def look(self, path: Path) -> None:
        """Take in the new whole lines; a battle that ends the campaign raises."""
        if not path.exists():
            return
        known = self.lines.setdefault(path, {})
        with path.open("rb") as handle:
            handle.seek(self.read.get(path, 0))
            for line in handle:
                if not line.endswith(b"\n"):
                    break
                self.read[path] = self.read.get(path, 0) + len(line)
                battle = json.loads(line)
                if "unplayable" in battle:
                    raise CampaignError(
                        FAILED,
                        f"battle {battle['index']} could not be played: this needs a decision",
                    )
                if battle["difference"] is not None:
                    raise CampaignError(
                        FAILED, f"the engines differ in battle {battle['index']}: no pass"
                    )
                known[battle["index"]] = {
                    "steps": len(battle["exercised"]),
                    "ms": sum(battle["ms"].values()),
                    "blocks": battle.get("blocks", {"requests": 0, "refused": 0}),
                }

    def of(self, folder: Path) -> dict[int, dict[str, Any]]:
        found: dict[int, dict[str, Any]] = {}
        for path, battles in self.lines.items():
            if path.parent == folder:
                found |= battles
        return found


def end_all(children: Mapping[str, subprocess.Popen[bytes]], grace: float = 30.0) -> None:
    for child in children.values():
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    until = time.monotonic() + grace
    for child in children.values():
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(max(0.0, until - time.monotonic()))
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


@dataclasses.dataclass
class Player:
    """Runs jobs side by side, counts the time, and stops them all on the first thing wrong."""

    out: Path
    processes: int
    state: dict[str, Any]
    say: Callable[[str], None]
    max_hours: float | None = None
    poll: float = POLL_SECONDS
    shards: Shards = dataclasses.field(default_factory=Shards)

    def save(self) -> None:
        part = self.out / f"{STATE}.part"
        part.write_bytes(jcs(self.state) + b"\n")
        part.replace(self.out / STATE)

    def tick(self, since: float) -> float:
        """Count the time since ``since``; the limit ends the command."""
        now = time.monotonic()
        self.state["used_ms"] += round((now - since) * 1000)
        self.save()
        if self.max_hours is not None and self.state["used_ms"] >= self.max_hours * 3_600_000:
            raise CampaignError(UNFINISHED, "the limit in hours is used up")
        return now

    def start(self, job: Job) -> subprocess.Popen[bytes]:
        if job.shard is not None:
            job.shard.parent.mkdir(parents=True, exist_ok=True)
        lead = [sys.executable, "-I", tether.__file__, str(os.getpid())]
        env = {**os.environ, tether.MARK: f"{os.getpid()}-{time.monotonic_ns()}"}
        with (self.out / LOGS / f"{job.name}.log").open("ab") as output:
            return subprocess.Popen(
                [*lead, *job.command],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                env=env,
                cwd=REPO,
                start_new_session=True,
            )

    def play(self, jobs: Sequence[Job]) -> None:
        waiting = list(jobs)
        running: dict[str, subprocess.Popen[bytes]] = {}
        paths = {job.name: job.shard for job in jobs}
        since = time.monotonic()
        try:
            while waiting or running:
                while waiting and len(running) < self.processes:
                    job = waiting.pop(0)
                    running[job.name] = self.start(job)
                time.sleep(self.poll)
                # first who has ended, then the files: a shard's last lines are then there
                ended = [name for name, child in running.items() if child.poll() is not None]
                for name in running:
                    path = paths[name]
                    if path is not None:
                        self.shards.look(path)
                for name in ended:
                    if running.pop(name).returncode != 0:
                        raise CampaignError(UNFINISHED, f"{name} failed: see its file in {LOGS}/")
                since = self.tick(since)
        finally:
            end_all(running)


# ---- the steps ----


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


@dataclasses.dataclass(frozen=True)
class Plan:
    """What is played, by the rule and the sample."""

    test_first: int
    test_end: int
    end: int
    hours: float
    test_hours: float


def sample_jobs(commands: Commands, first: int, processes: int) -> list[Job]:
    """Battles of the test range, which T3 needs anyway: as many pair shards at once as the
    campaign will have, then a few battles of each scripted player."""
    count = commands.shards
    pair = [k for k in range(count) if k % MIXES == MIXES - 1][:processes]
    scripted = list(range(MIXES - 1))
    return [
        *(commands.battles("tests", k, first, first + count * SAMPLE_PAIR) for k in pair),
        *(commands.battles("tests", k, first, first + count * SAMPLE_SCRIPTED) for k in scripted),
    ]


def plan_of(
    rule: Mapping[str, Any],
    played: Mapping[int, Mapping[str, Any]],
    processes: int,
    *,
    tested: bool = False,
    done: int = 0,
) -> Plan:
    """The size of T3 and the hours still to come, from the battles the test range has so far;
    ``tested`` and ``done`` say what an earlier start finished."""
    ranges, tests = rule["battle_ranges"], rule["pair_tests"]
    first = ranges["pair_tests"]["first"]
    by_mix = [[b for i, b in played.items() if i % MIXES == m] for m in range(MIXES)]
    if not all(by_mix):
        raise CampaignError(UNFINISHED, "the sample is not complete")
    fewest = min(mean([b["steps"] for b in mix]) for mix in by_mix)
    rounds = math.ceil(tests["t3_steps_per_group"] * STEPS_MARGIN / fewest)
    # never fewer than are there: a shard with battles past the end is refused
    held = math.ceil((max(played) + 1 - first) / MIXES)
    test_end = min(first + MIXES * max(rounds, held), ranges["pair_tests"]["last"] + 1)
    seconds = [mean([b["ms"] for b in mix]) / 1000 for mix in by_mix]
    end = rule["check_1"]["min_battles"]
    # the evaluation plays its games one after another: the anchor in two modes, and eight more
    strength = (2 * tests["t2_games"] + 8) * seconds[-1]
    test = 0.0 if tested else (test_end - first) / MIXES * sum(seconds) / processes + strength
    campaign = max(0.0, end / MIXES - done) * seconds[-1] / processes
    hour = 3600 / HOURS_MARGIN
    return Plan(first, test_end, end, (test + campaign) / hour, test / hour)


def agree(
    plan: Plan, used_hours: float, max_hours: float | None, ask: Callable[[str], str]
) -> None:
    """Whether to go on after the estimate: by the limit, or by a yes."""
    if max_hours is not None:
        if used_hours + plan.hours > max_hours:
            raise CampaignError(
                UNFINISHED, f"the estimate does not fit into {max_hours:g} hours: nothing started"
            )
        return
    if ask("Go on? Type yes: ").strip().lower() != "yes":
        raise CampaignError(UNFINISHED, "not started")


def judge(part: str, name: str, found: Mapping[str, Any], rule: Mapping[str, Any]) -> None:
    if name in pair_tests.missed({part: found}, rule):
        raise CampaignError(FAILED, f"{name} is not passed: the pair does not play the campaign")


def tests(player: Player, commands: Commands, rule: Mapping[str, Any], plan: Plan) -> None:
    """T1 to T3, cheapest first; the results file only when all are passed."""
    out, pair, marks = player.out, commands.pair, rule["pair_tests"]
    if (out / RESULTS).exists():
        return
    try:
        since = time.monotonic()
        table = commands.host.engine_data
        judge(
            "t1", "T1", pair_tests.health(pair.run_dir, pair.generation, table, out / HEALTH), rule
        )
        player.tick(since)
        player.say("T1 passed: no alarm of the health check.")
        if not commands.record.exists():
            player.play([commands.strength(marks["t2_games"])])
            commands.record.parent.mkdir(parents=True, exist_ok=True)
            made = commands.evaluation / commands.record.parent.name / commands.record.name
            shutil.copyfile(made, commands.record)
        judge("t2", "T2", pair_tests.strength(commands.record, pair.identity), rule)
        player.say("T2 passed: stronger than its own generation 0.")
        ranges = rule["battle_ranges"]["pair_tests"]
        # never fewer than an earlier start began: the shards hold those battles
        end = max(plan.test_end, player.state["test_end"])
        every = range(commands.shards)
        while True:
            player.state["test_end"] = end
            player.save()
            player.play([commands.battles("tests", k, plan.test_first, end) for k in every])
            paths = sorted((out / "tests").glob("shard-*.jsonl"))
            moves = pair_tests.move_use(paths, pair.identity, marks["t3_steps_per_group"], ranges)
            held = moves["steps_per_group"]
            if held >= marks["t3_steps_per_group"] or end > ranges["last"]:
                break
            # too few steps: play as many battles more as are missing, by what a battle gave
            more = (end - plan.test_first) * marks["t3_steps_per_group"] * STEPS_MARGIN / held
            end = min(plan.test_first + MIXES * math.ceil(more / MIXES), ranges["last"] + 1)
        judge("t3", "T3", moves, rule)
        player.say("T3 passed: it does not play at random.")
    except pair_tests.PairTestsError as error:
        raise CampaignError(FAILED, f"not measured: {error}") from error
    # the command of its own writes the results, from the same files
    member = [] if pair.member is None else ["--member", pair.member]
    part = out / f"{RESULTS}.part"
    with (out / LOGS / "pair-tests.log").open("a") as log, contextlib.redirect_stdout(log):
        code = pair_tests.main(
            ["--run-dir", str(pair.run_dir), "--generation", str(pair.generation), *member,
             "--engine-data", str(table), "--progress-record", str(commands.record),
             "--shards", *map(str, paths), "--out", str(part)]
        )  # fmt: skip
    if code != 0:
        raise CampaignError(FAILED, "the pair's tests are not passed")
    part.with_suffix(".health.json").replace(out / HEALTH)
    part.replace(out / RESULTS)


def campaign(player: Player, commands: Commands, rule: Mapping[str, Any], plan: Plan) -> None:
    """The pair's battles, and what the rule asks of them alone."""
    results = ("--pair-tests", str(player.out / RESULTS))
    mine = [k for k in range(commands.shards) if k % MIXES == MIXES - 1]
    player.play([commands.battles("shards", k, 0, plan.end, *results) for k in mine])
    played = player.shards.of(player.out / "shards")
    need = rule["check_1"]
    steps = sum(b["steps"] for b in played.values())
    asked = sum(b["blocks"]["requests"] for b in played.values())
    refused = sum(b["blocks"]["refused"] for b in played.values())
    player.say(f"{len(played)} battles of the pair, {steps} steps, no difference.")
    if len(played) < need["min_pair_battles"] or steps < need["min_pair_steps"]:
        raise CampaignError(FAILED, "the rule asks for more battles or steps of the pair")
    if refused * 1_000_000 > asked * rule["max_refused_block_ppm"]:
        raise CampaignError(FAILED, "the belief refused more sheet blocks than the rule allows")


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def personal(path: Path, words: Sequence[bytes]) -> bool:
    with path.open("rb") as handle:
        return any(word in line for line in handle for word in words)


def saved_files(out: Path) -> list[Path]:
    kept = [
        path
        for path in out.rglob("*")
        if path.is_file() and path.relative_to(out).parts[0] not in {LOGS, LOCK, FILES}
    ]
    return sorted(kept, key=lambda path: path.relative_to(out).as_posix())


def files_record(out: Path, facts: Mapping[str, Any], words: Sequence[bytes]) -> dict[str, Any]:
    """Every file to save; one that names the machine's user or home directory is refused."""
    files = saved_files(out)
    if any(personal(path, words) for path in files):
        raise CampaignError(FAILED, "a file names this machine's user or home directory")
    return {
        "schema_version": 1,
        "data_class": "synthetic",
        **facts,
        "files": [
            {
                "path": path.relative_to(out).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_of(path),
            }
            for path in files
        ],
    }


# ---- the command ----


def machine_words() -> list[bytes]:
    """What no saved file may hold: the home directory and the user's name, if it names somebody."""
    general = {"root", "ubuntu", "debian", "admin", "user", "runner"}
    user = getpass.getuser()
    return [str(Path.home()).encode(), *([] if user in general else [user.encode()])]


@contextlib.contextmanager
def locked(out: Path) -> Iterator[None]:
    with (out / LOCK).open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise wrong("another start of this campaign is running") from error
        yield


@contextlib.contextmanager
def ended_by_signals() -> Iterator[None]:
    """SIGTERM and Ctrl-C end the processes and leave whole battles; a lost terminal does not."""

    def leave(*_: object) -> None:
        raise CampaignError(UNFINISHED, "stopped")

    wanted: dict[signal.Signals, Any] = {
        signal.SIGTERM: leave,
        signal.SIGINT: leave,
        signal.SIGHUP: signal.SIG_IGN,
    }
    before = {number: signal.signal(number, handler) for number, handler in wanted.items()}
    try:
        yield
    finally:
        for number, old in before.items():
            signal.signal(number, old)


def installed_node(root: Path = REPO) -> str:
    """The Node the run-host setup installed, or the one on the path."""
    try:
        record = json.loads((root / ".tmp/run-host/installed.json").read_text(encoding="utf-8"))
        return str(Path(record["node_bin"]) / "node")
    except (OSError, ValueError, KeyError):
        return "node"


def ask_terminal(question: str) -> str:
    if not sys.stdin.isatty():
        raise wrong("without a terminal give --max-hours; --estimate-only gives the hours first")
    return input(question)


def open_state(out: Path, settings: Mapping[str, Any]) -> dict[str, Any]:
    """The state an earlier start left, if it was started with the same settings."""
    path = out / STATE
    if not path.exists():
        return {
            "format": FORMAT,
            "settings": dict(settings),
            "used_ms": 0,
            "sampled": False,
            "test_end": 0,
            "complete": False,
        }
    state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if state.get("format") != FORMAT or state["settings"] != settings:
        raise wrong("this campaign was started with other settings, or at another commit")
    return state


def processes_of(state_file: Path, asked: int | None) -> int:
    """How many battles are played at once. The first start fixes it, because it cuts the shards."""
    before = None
    if state_file.exists():
        before = json.loads(state_file.read_text(encoding="utf-8"))["settings"]["processes"]
    if asked is not None and before is not None and asked != before:
        raise wrong(f"this campaign was started with --processes {before}")
    return int(before or asked or max(1, len(os.sched_getaffinity(0)) // 2))


def run(
    args: argparse.Namespace, ask: Callable[[str], str], say: Callable[[str], None], poll: float
) -> None:
    if any(value and is_secret(name) for name, value in os.environ.items()):
        raise wrong("a credential is set in the environment; this command needs none")
    run_dir = args.run_dir.resolve()
    rule = load_native_check_rule()
    identity = pair_identity(run_dir, args.generation, args.member, args.engine_data)
    config = layout.read_json(run_dir / "run-config.json")
    dataset = config.get("team_dataset")
    if dataset is None:
        raise wrong("the run has no team dataset to draw the battles from")
    out: Path = run_dir.with_name(f"{run_dir.name}.campaign")
    (out / LOGS).mkdir(parents=True, exist_ok=True)
    with locked(out), ended_by_signals():
        processes = processes_of(out / STATE, args.processes)
        fork = fork_commit()
        settings = {
            "policy_id": identity["policy_id"],
            "fork_commit": fork,
            "dataset_hash": dataset["dataset_hash"],
            "rule_sha256": hashlib.sha256(jcs(rule)).hexdigest(),
            "processes": processes,
        }
        state = open_state(out, settings)
        host = Host(
            args.node or installed_node(),
            args.python.absolute(),
            args.native.resolve(),
            args.engine_data.resolve(),
            (REPO / dataset["path"]).resolve(),
        )
        pair = Pair(run_dir, args.generation, args.member, identity)
        commands = Commands(pair, host, fork, out, MIXES * processes)
        player = Player(out, processes, state, say, args.max_hours, poll)
        (out / IDENTITY).write_bytes(jcs(identity) + b"\n")
        for path in [*out.glob("tests/shard-*.jsonl"), *out.glob("shards/shard-*.jsonl")]:
            player.shards.look(path)
        if not state["complete"]:
            first = rule["battle_ranges"]["pair_tests"]["first"]
            if not state["sampled"]:
                say("Playing a small sample to estimate the time.")
                player.play(sample_jobs(commands, first, processes))
                state["sampled"] = True
                player.save()
            plan = plan_of(
                rule,
                player.shards.of(out / "tests"),
                processes,
                tested=(out / RESULTS).exists(),
                done=len(player.shards.of(out / "shards")),
            )
            used = state["used_ms"] / 3_600_000
            say(
                f"Estimate: {plan.hours:.1f} hours to go ({plan.test_hours:.1f} for the pair's "
                f"tests), {used:.1f} used so far, with {processes} battles at once."
            )
            if args.estimate_only:
                return
            agree(plan, used, args.max_hours, ask)
            tests(player, commands, rule, plan)
            campaign(player, commands, rule, plan)
            state["complete"] = True
            player.save()
        facts = {
            "run_key": config["seeds"]["run_key"],
            "run_config_hash": identity["run_config_hash"],
            "generation": args.generation,
            "dataset_hashes": [dataset["dataset_hash"]],
        }
        record = files_record(out, facts, machine_words())
        part = out / LOGS / FILES
        part.write_bytes(jcs(record))
        part.replace(out / FILES)
        size = sum(entry["size"] for entry in record["files"]) / 1_000_000
        say(f"DONE after {state['used_ms'] / 3_600_000:.1f} hours. These files must be saved:")
        say(f"  {out} ({len(record['files'])} files, {size:.0f} MB, listed in {FILES})")
        say("Do not give the machine back before they are stored (docs/run-results.md).")


def _hours(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("a number of hours above 0")
    return value


def _processes(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return value


def main(
    argv: Sequence[str] | None = None,
    *,
    ask: Callable[[str], str] = ask_terminal,
    poll: float = POLL_SECONDS,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m areneon_ml.loop.pair_campaign")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--member", default=None, help="of a population run")
    parser.add_argument(
        "--engine-data", type=Path, required=True, help="the table the run was trained with"
    )
    parser.add_argument(
        "--max-hours",
        type=_hours,
        help="go on without asking if the estimate fits, and stop when this much is used",
    )
    parser.add_argument(
        "--estimate-only", action="store_true", help="play the sample, print the hours and end"
    )
    parser.add_argument(
        "--processes", type=_processes, help="battles at once (default: half the processors)"
    )
    parser.add_argument("--node", help="default: the one the run-host setup installed")
    parser.add_argument("--python", type=Path, default=REPO / ".venv/bin/python")
    parser.add_argument(
        "--native", type=Path, default=REPO / ".tmp/ninjask", help="the native module's directory"
    )
    args = parser.parse_args(argv)

    def say(text: str) -> None:
        print(text, flush=True)

    try:
        run(args, ask, say, poll)
    except CampaignError as error:
        say(f"pair_campaign: {error}")
        if error.code == UNFINISHED:
            say("NOT FINISHED. The same command goes on from here.")
        return error.code
    except (NativeCheckRuleError, PairIdentityError, layout.RunDirError, OSError) as error:
        say(f"pair_campaign: {error}")
        return WRONG
    return DONE


if __name__ == "__main__":
    sys.exit(main())
