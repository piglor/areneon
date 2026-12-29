"""``python -m areneon_ml.loop.pair_campaign``: a learned pair's part of the native campaign.

One command for the machine that has the pair's checkpoints (``docs/native-pair-campaign.md``):

1. a small sample of battles, from which the hours of everything below are estimated. Without
   ``--max-hours`` it asks before it goes on;
2. the pair's own tests T1 to T3 (:mod:`areneon_ml.loop.pair_tests`), in that order. It stops at
   the first one that is not passed;
3. the pair's battles of the campaign: every fourth of the first ``min_battles`` battles of the
   rule, or of as many as ``--battles`` says; a campaign that passed can be extended with it. The
   scripted three quarters are played elsewhere, under the same identity and results;
4. ``files.json``: how it ended, and every file to save with its size and SHA-256. It is written at
   every end, also of a campaign that did not pass: a difference between the engines is worth more
   than a pass. Only a campaign that passed is taken by the ledger step.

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
import collections
import contextlib
import dataclasses
import fcntl
import getpass
import hashlib
import json
import math
import os
import re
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
from areneon_ml.loop.native_check_rule import (
    RULE_FILE,
    NativeCheckRuleError,
    load_native_check_rule,
)
from areneon_ml.loop.pair_identity import PairIdentityError, pair_identity
from areneon_ml.loop.run_limits import is_secret
from areneon_ml.node_flags import NODE_FLAGS
from areneon_ml.progress.eval_dataset import (
    EvalDataset,
    EvalDatasetError,
    add_arguments,
    from_values,
    validation_teams,
)

FORMAT = "pair-campaign/1"
STATE, FILES, LOCK, LOGS = "campaign.json", "files.json", ".lock", "logs"
REFUSED = "refused-teams.json"
IDENTITY, RESULTS, HEALTH = "pair-identity.json", "pair-tests.json", "pair-tests.health.json"
#: The mixes a battle's index takes in turn; the pair plays the last.
MIXES = 4
CAMPAIGN = str(REPO / "packages/team-dataset/scripts/native-campaign.ts")
#: More than the steps asked for, so that battles shorter than the sample's need no second round.
STEPS_MARGIN = 1.1
#: The estimate leaves out the start of every process and the few larger battles of a small sample.
HOURS_MARGIN = 1.25
#: Battles per process of the sample: the pair's, and those of each scripted player.
SAMPLE_PAIR, SAMPLE_SCRIPTED = 6, 2
POLL_SECONDS = 5.0
#: How long processes of an earlier start may take to end before this one gives up.
LEFT_SECONDS = tether.GRACE + 30.0
#: Free disk at the start: several times what a whole campaign and its logs take.
FREE_BYTES = 2 * 1024**3
HOME = re.compile(r"[/\\](?:home|Users)[/\\]+[^/\\\s\"']", re.IGNORECASE)
#: Accounts that name nobody: those of rented machines' images and of CI.
NOBODY = frozenset({"root", "ubuntu", "debian", "admin", "user", "runner"})
SAVED = re.compile(
    r"campaign\.json|pair-identity\.json|pair-tests(\.health)?\.json"
    r"|progress/g\d{6}/progress\.json|(shards|tests)/shard-\d{3,}\.jsonl"
)
DONE, FAILED, WRONG, UNFINISHED = 0, 1, 2, 3


#: How a campaign can end. ``files.json`` says it, and only ``PASSED`` is evidence for a ledger.
PASSED, DIFFERENCE, UNPLAYABLE = "passed", "difference", "unplayable"
TESTS_FAILED, RULE_NOT_MET = "tests_failed", "rule_not_met"
HOURS_USED, STOPPED = "hours_used", "stopped"
#: The ends after which the same command goes on; after any other nothing is played again.
RESUMABLE = frozenset({HOURS_USED, STOPPED})
#: A campaign that is playing, or whose machine was cut off: no end, and no ``files.json``.
RUNNING = "running"


class CampaignError(Exception):
    """Ends the command. ``state`` is the campaign's end and ``cause`` a fixed word for it; without
    a state the request was wrong and nothing changed. The message states the rule, never a value
    of a battle."""

    def __init__(
        self, message: str, state: str | None = None, cause: str | None = None, battle: int = -1
    ) -> None:
        super().__init__(message)
        self.state, self.cause, self.battle = state, cause, battle


def wrong(message: str) -> CampaignError:
    return CampaignError(message)


#: How often one battle process is started before its deaths end the command.
SHARD_STARTS = 3
#: From here on an exit code is a signal's (``tether``): the process died and said nothing itself.
SIGNALLED = 128


def stopped(cause: str, message: str) -> CampaignError:
    return CampaignError(message, STOPPED, cause)


def exit_code(state: str | None) -> int:
    if state is None:
        return WRONG
    if state == PASSED:
        return DONE
    return UNFINISHED if state in RESUMABLE else FAILED


# ---- what is played ----


@dataclasses.dataclass(frozen=True)
class Host:
    """The programs and files of the machine (``scripts/setup-run-host.sh`` installs them)."""

    node: str
    python: Path
    native: Mapping[str, str]
    engine_data: Path
    dataset: Path


@dataclasses.dataclass(frozen=True)
class Pair:
    run_dir: Path
    generation: int
    member: str | None
    identity: Mapping[str, Any]
    #: It learned on real teams: only the check with the run's own model takes such a pair.
    real_teams: bool = False


@dataclasses.dataclass(frozen=True)
class Job:
    """One process: its command, and the shard it adds battles to (None: another command)."""

    name: str
    command: tuple[str, ...]
    shard: Path | None = None


def native_facts(node: str) -> dict[str, str]:
    """The native engine of this checkout, as the campaign's own command states it: its commit and
    the hash of its build."""
    done = subprocess.run(
        [node, *NODE_FLAGS, CAMPAIGN, "host"], cwd=REPO, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise wrong("the native module is not installed (docs/run-host.md)")
    facts: dict[str, str] = json.loads(done.stdout)
    return facts


@dataclasses.dataclass(frozen=True)
class Commands:
    pair: Pair
    host: Host
    out: Path
    shards: int
    #: Whose validation teams T2 is played with; None: the run's own dataset.
    teams: EvalDataset | None = None

    @property
    def refused(self) -> Path:
        """The native engine's verdict on every team of the dataset, for every process here."""
        return self.out / LOGS / REFUSED

    def refusals(self) -> Job:
        """Asks the native engine once which teams it refuses; a file that still holds is kept."""
        command = (
            self.host.node, *NODE_FLAGS, CAMPAIGN, "refusals",
            "--fork-commit", self.host.native["fork_commit"],
            "--pool", f"dataset:{self.host.dataset}",
            "--native-python", str(self.host.python),
            "--native-threads", "1", "--out", str(self.refused),
        )  # fmt: skip
        return Job("refusals", command)

    def battles(self, folder: str, shard: int, first: int, end: int, *more: str) -> Job:
        """Battles ``first`` to ``end - 1`` of one shard; those already in its file are kept."""
        path = self.out / folder / f"shard-{shard:03d}.jsonl"
        member = () if self.pair.member is None else ("--pair-member", self.pair.member)
        command = (
            self.host.node, *NODE_FLAGS, CAMPAIGN, "shard",
            "--fork-commit", self.host.native["fork_commit"], "--shard", f"{shard}/{self.shards}",
            "--from", str(first), "--battles", str(end), "--pool", f"dataset:{self.host.dataset}",
            "--pair-run-dir", str(self.pair.run_dir),
            "--pair-generation", str(self.pair.generation), *member,
            *(["--pair-real-teams"] if self.pair.real_teams else []),
            "--pair-python", str(self.host.python),
            "--pair-engine-data", str(self.host.engine_data),
            "--native-python", str(self.host.python),
            "--native-threads", "1", "--refusals", str(self.refused), "--out", str(path), *more,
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
            *(() if self.teams is None else self.teams.node_args()),
        )  # fmt: skip
        return Job("strength", command)


# ---- playing it ----


def counted(battle: Mapping[str, Any]) -> dict[str, Any]:
    """A battle's compared steps, those of each class, and whether the engines differ."""
    if "unplayable" in battle:
        return {"steps": 0, "classes": {}, "differs": False}
    found = battle["difference"]
    steps = len(battle["exercised"]) if found is None else found["step"] + 1
    classes = collections.Counter(name for step in battle["classes"][:steps] for name in step)
    return {"steps": steps, "classes": dict(classes), "differs": found is not None}


class Shards:
    """What the shard files hold, read as they grow. A line half written is left for later.

    ``collect`` keeps a battle that ends a pair's campaign as one more line, for a check that has to
    play every declared battle whatever it finds: it is called with the number of each battle in
    which the engines differ. The steps of each class are then counted too."""

    def __init__(self, collect: Callable[[int], None] | None = None) -> None:
        self.collect = collect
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
                if self.collect is not None:
                    known[battle["index"]] = row = counted(battle)
                    if row["differs"]:
                        self.collect(battle["index"])
                    continue
                if "unplayable" in battle:
                    raise CampaignError(
                        f"battle {battle['index']} could not be played: this needs a decision",
                        UNPLAYABLE,
                        battle=battle["index"],
                    )
                if battle["difference"] is not None:
                    raise CampaignError(
                        f"the engines differ in battle {battle['index']}: no pass",
                        DIFFERENCE,
                        battle=battle["index"],
                    )
                known[battle["index"]] = {
                    "steps": len(battle["exercised"]),
                    "ms": sum(battle["ms"].values()),
                    "blocks": battle.get("blocks", {"requests": 0, "refused": 0}),
                }

    def may_differ(self, path: Path) -> bool:
        """Whether a line cut short does not show that its battle had no difference."""
        if not path.exists():
            return False
        with path.open("rb") as handle:
            handle.seek(self.read.get(path, 0))
            torn = handle.read()
        return bool(torn) and re.search(rb'"difference": ?null', torn) is None

    def of(self, folder: Path) -> dict[int, dict[str, Any]]:
        found: dict[int, dict[str, Any]] = {}
        for path, battles in self.lines.items():
            if path.parent == folder:
                found |= battles
        return found


def mark_of(out: Path) -> str:
    """What every process of this campaign carries, whichever start it is of."""
    return f"pair-campaign-{hashlib.sha256(os.fsencode(out)).hexdigest()[:32]}"


def wait_for_left(out: Path, *, end: bool = False, seconds: float = LEFT_SECONDS) -> None:
    """Until no process of this campaign is left: one that is ending may still add a battle to its
    shard, and two of them on one file would spoil it. ``end`` ends them at once."""
    until = time.monotonic() + seconds
    while left := tether.marked(mark_of(out)):
        if end:
            for pid in left:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
        if time.monotonic() > until:
            raise wrong("processes of an earlier start of this campaign are still running")
        time.sleep(0.2)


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
        layout.write_atomic(self.out / STATE, jcs(self.state) + b"\n")

    def tick(self, since: float) -> float:
        """Count the time since ``since``; the limit ends the command."""
        now = time.monotonic()
        self.state["used_ms"] += round((now - since) * 1000)
        self.save()
        if self.max_hours is not None and self.state["used_ms"] >= self.max_hours * 3_600_000:
            raise CampaignError("the limit in hours is used up", HOURS_USED)
        return now

    def start(self, job: Job) -> subprocess.Popen[bytes]:
        if job.shard is not None:
            job.shard.parent.mkdir(parents=True, exist_ok=True)
        lead = [sys.executable, "-I", tether.__file__, str(os.getpid())]
        env = {**os.environ, tether.MARK: mark_of(self.out)}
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

    def again(self, job: Job, code: int, starts: int) -> bool:
        """Whether a process that failed is started again: only battles, only when it died of a
        signal, as when Node itself crashes (an error it states would come back), and never when
        the battle it was writing may have ended in a difference. Its whole battles are kept, and
        the others are the same ones: their numbers give their seeds."""
        if job.shard is None or code <= SIGNALLED or starts >= SHARD_STARTS:
            return False
        if self.shards.may_differ(job.shard):
            return False
        self.say(
            f"{job.name} died (exit code {code}): started again, try {starts + 1} of {SHARD_STARTS}"
        )
        return True

    def play(self, jobs: Sequence[Job]) -> None:
        waiting = list(jobs)
        running: dict[str, subprocess.Popen[bytes]] = {}
        known = {job.name: job for job in jobs}
        starts = dict.fromkeys(known, 0)
        since = time.monotonic()
        try:
            while waiting or running:
                while waiting and len(running) < self.processes:
                    job = waiting.pop(0)
                    running[job.name] = self.start(job)
                    starts[job.name] += 1
                time.sleep(self.poll)
                # first who has ended, then the files: a shard's last lines are then there
                ended = [name for name, child in running.items() if child.poll() is not None]
                for name in running:
                    path = known[name].shard
                    if path is not None:
                        self.shards.look(path)
                for name in ended:
                    child = running.pop(name)
                    if child.returncode == 0:
                        continue
                    if not self.again(known[name], child.returncode, starts[name]):
                        raise stopped("process_failed", f"{name} failed: see its file in {LOGS}/")
                    with contextlib.suppress(ProcessLookupError):  # what it started
                        os.killpg(child.pid, signal.SIGKILL)
                    waiting.insert(0, known[name])
                since = self.tick(since)
        finally:
            end_all(running)
            wait_for_left(self.out, end=True)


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
        raise stopped("process_failed", "the sample is not complete")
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
            raise stopped(
                "not_agreed", f"the estimate is over the {max_hours:g} hours: nothing started"
            )
        return
    if ask("Go on? Type yes: ").strip().lower() != "yes":
        raise stopped("not_agreed", "not started")


def judge(
    player: Player, pair: Pair, part: str, found: Mapping[str, Any], rule: Mapping[str, Any]
) -> bool:
    """Keep a test's figures, passed or not. Whether it is passed; one that is not ends the
    campaign, unless the rule's exception allows it for this very pair."""
    player.state["tests"][part] = dict(found)
    player.save()
    name = part.upper()
    judged = {"policy_id": pair.identity["policy_id"], part: found}
    if name not in pair_tests.missed(judged, rule):
        return True
    if name not in pair_tests.allowed(judged, rule):
        message = f"{name} is not passed: the pair does not play the campaign"
        raise CampaignError(message, TESTS_FAILED, part)
    return False


def tests(player: Player, commands: Commands, rule: Mapping[str, Any], plan: Plan) -> None:
    """T1 to T3, cheapest first; the results file only when all are passed or allowed."""
    out, pair, marks = player.out, commands.pair, rule["pair_tests"]
    if (out / RESULTS).exists():
        return
    try:
        since = time.monotonic()
        table = commands.host.engine_data
        found = pair_tests.health(pair.run_dir, pair.generation, table, out / HEALTH)
        judge(player, pair, "t1", found, rule)
        player.tick(since)
        player.say("T1 passed: no alarm of the health check.")
        if not commands.record.exists():
            player.play([commands.strength(marks["t2_games"])])
            commands.record.parent.mkdir(parents=True, exist_ok=True)
            made = commands.evaluation / commands.record.parent.name / commands.record.name
            shutil.copyfile(made, commands.record)
        judge(player, pair, "t2", pair_tests.strength(commands.record, pair.identity), rule)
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
        if judge(player, pair, "t3", moves, rule):
            player.say("T3 passed: it does not play at random.")
        else:
            player.say(
                f"T3 is NOT passed ({moves['distance_ppm']} ppm, needed "
                f"{marks['t3_min_distance_ppm']}). {rule['pair_exception']['decision']} allows "
                "exactly this pair with exactly this figure to play the campaign."
            )
    except pair_tests.PairTestsError as error:
        raise stopped("not_measured", f"not measured: {error}") from error
    # the command of its own writes the results, from the same files
    member = [] if pair.member is None else ["--member", pair.member]
    part = out / LOGS / RESULTS
    with (out / LOGS / "pair-tests.log").open("a") as log, contextlib.redirect_stdout(log):
        code = pair_tests.main(
            ["--run-dir", str(pair.run_dir), "--generation", str(pair.generation), *member,
             "--engine-data", str(table), "--progress-record", str(commands.record),
             "--shards", *map(str, paths), "--out", str(part)]
        )  # fmt: skip
    if code not in {0, pair_tests.ALLOWED}:
        raise stopped("not_measured", "the pair's tests gave no results file")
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
        raise CampaignError("the rule asks for more battles or steps", RULE_NOT_MET, "too_few")
    if refused * 1_000_000 > asked * rule["max_refused_block_ppm"]:
        raise CampaignError("the belief refused too many sheet blocks", RULE_NOT_MET, "refused")


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def person(text: str, user: str) -> bool:
    """Whether a text names a home directory, or the machine's user as a word of its own (a short
    name inside another word is chance). The same rules as the archive's scan, which reads the
    files once more before they leave the machine."""
    while True:
        name = rf"(?<![^\W_]){re.escape(user)}(?![^\W_])"
        if HOME.search(text) or (user not in NOBODY and re.search(name, text, re.IGNORECASE)):
            return True
        plain = re.sub(r"\\u([0-9a-fA-F]{4})", lambda found: chr(int(found[1], 16)), text)
        plain = re.sub(r"\\([\"\\/])", r"\1", plain)
        if plain == text:
            return False
        text = plain


def refuse_personal(files: Sequence[Path]) -> None:
    for path in files:
        with path.open(encoding="utf-8") as handle:
            if any(person(line, getpass.getuser()) for line in handle):
                raise wrong(
                    f"{path.name} names this machine's user or a home directory: it could not be "
                    "saved, so nothing more is played"
                )


def saved_files(out: Path) -> list[Path]:
    """What the ledger step and a later look need; anything else in the folder is not listed."""
    named = {path: path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()}
    return sorted((p for p, name in named.items() if SAVED.fullmatch(name)), key=named.__getitem__)


def cut_torn_lines(out: Path) -> None:
    """A battle whose writing was cut short is none: the next start plays it again."""
    for path in out.glob("*/shard-*.jsonl"):
        data = path.read_bytes()
        if not data.endswith(b"\n"):
            os.truncate(path, data.rfind(b"\n") + 1)


def files_record(out: Path, facts: Mapping[str, Any]) -> dict[str, Any]:
    """Every file to save. ``data_class`` alone proves nothing: whoever stores the files checks
    that their teams are the synthetic dataset's."""
    files = saved_files(out)
    refuse_personal(files)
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
        raise stopped("signal", "stopped by a signal")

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
    return input(question)


def read_state(out: Path) -> dict[str, Any] | None:
    """The state an earlier start left. One that cannot be read is refused: a new one would count
    the hours from zero again."""
    if not (out / STATE).exists():
        if saved_files(out):
            raise wrong(f"{STATE} is missing beside files of this campaign: the hours are unknown")
        return None
    try:
        state = layout.read_json(out / STATE)
    except layout.RunDirError:
        state = None
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise wrong(f"{STATE} cannot be read, so the hours used so far are unknown")
    return state


def open_state(before: dict[str, Any] | None, settings: Mapping[str, Any]) -> dict[str, Any]:
    if before is None:
        return {
            "format": FORMAT,
            "settings": dict(settings),
            "used_ms": 0,
            "sampled": False,
            "test_end": 0,
            "state": RUNNING,
            "cause": None,
            "battle": None,
            "tests": {},
        }
    if before["settings"] != settings:
        raise wrong(
            "this campaign was started with other settings, another commit or native module"
        )
    return before


def processes_of(before: Mapping[str, Any] | None, asked: int | None) -> int:
    """How many battles are played at once. The first start fixes it, because it cuts the shards."""
    fixed = None if before is None else before["settings"]["processes"]
    if asked is not None and fixed is not None and asked != fixed:
        raise wrong(f"this campaign was started with --processes {fixed}")
    return int(fixed or asked or max(1, len(os.sched_getaffinity(0)) // 2))


def size_of(rule: Mapping[str, Any], asked: int | None) -> int:
    """How many battles the whole campaign has, the scripted ones included."""
    least, most = rule["check_1"]["min_battles"], rule["battle_ranges"]["check_1"]["last"] + 1
    end = least if asked is None else asked
    if not least <= end <= most or end % MIXES:
        raise wrong(f"--battles is a multiple of {MIXES} from {least} to {most}")
    return int(end)


def is_extended(out: Path, end: int, state: str, *, asked: bool) -> bool:
    """Whether a passed campaign has battles to play up to ``end``; those it has are kept, and its
    shards go on where they ended. A size that leaves out battles already played is refused."""
    count = held = 0
    for path in out.glob("shards/shard-*.jsonl"):
        with path.open("rb") as handle:
            for line in handle:
                if line.endswith(b"\n"):
                    count, held = count + 1, max(held, json.loads(line)["index"] + 1)
    if held > end and (asked or state != PASSED):
        raise wrong(f"this campaign was begun with more battles: give --battles {held} or more")
    return state == PASSED and count < end // MIXES


def played_bytes(out: Path) -> int:
    return sum(path.stat().st_size for path in out.glob("shards/shard-*.jsonl"))


def nothing_added(error: CampaignError) -> bool:
    """Whether an extension that ended so was only not wanted or out of time. A process that failed
    is not among them: the battle it was in may be the reason."""
    return error.state in RESUMABLE and error.cause in {None, "not_agreed", "signal"}


def refuse_changed_rule(root: Path = REPO) -> None:
    """The marks are the committed ones: a campaign on others is worth nothing."""
    name = RULE_FILE.relative_to(REPO).as_posix()
    done = subprocess.run(
        ["git", "show", f"HEAD:{name}"], cwd=root, capture_output=True, check=False
    )
    if done.returncode != 0 or done.stdout != (root / name).read_bytes():
        raise wrong("the rule file is not the committed one")


def play_all(
    player: Player,
    commands: Commands,
    rule: Mapping[str, Any],
    args: argparse.Namespace,
    ask: Callable[[str], str],
) -> None:
    """Everything that is still to play; returns when the campaign is passed."""
    out, state = player.out, player.state
    for path in sorted(out.glob("*/shard-*.jsonl")):
        player.shards.look(path)
    player.play([commands.refusals()])
    first = rule["battle_ranges"]["pair_tests"]["first"]
    if not state["sampled"]:
        player.say("Playing a small sample to estimate the time.")
        player.play(sample_jobs(commands, first, player.processes))
        state["sampled"] = True
        player.save()
    # now, on the first files, and not after all hours are paid
    refuse_personal(saved_files(out))
    plan = plan_of(
        rule,
        player.shards.of(out / "tests"),
        player.processes,
        tested=(out / RESULTS).exists(),
        done=len(player.shards.of(out / "shards")),
    )
    used = state["used_ms"] / 3_600_000
    player.say(
        f"Estimate: {plan.hours:.1f} hours to go ({plan.test_hours:.1f} for the pair's tests), "
        f"{used:.1f} used so far, with {player.processes} battles at once."
    )
    player.say(
        "Not in it: the start of each process, battles longer than the sample's, and more battles "
        "if T3 needs them. A quarter is added for these. It was never compared with a long run."
    )
    if args.estimate_only:
        raise stopped("not_agreed", "only the estimate was asked for")
    agree(plan, used, args.max_hours, ask)
    tests(player, commands, rule, plan)
    refuse_personal(saved_files(out))
    campaign(player, commands, rule, plan)


def end_of(player: Player, play: Callable[[], None], *, extended: bool) -> str:
    """Play, and keep in the state how it ended. A passed campaign that was only asked about more
    battles stays passed; the answer is still that they were not played."""
    out, state, size = player.out, player.state, played_bytes(player.out)
    try:
        with ended_by_signals():
            play()
    except CampaignError as error:
        if error.state is None:
            raise
        player.say(f"pair_campaign: {error}")
        battle = None if error.battle < 0 else error.battle
        state |= {"state": error.state, "cause": error.cause, "battle": battle}
        if extended and nothing_added(error) and played_bytes(out) == size:
            player.say("Nothing was added, so the campaign stays passed.")
            state |= {"state": PASSED, "cause": None}
        return error.state
    state["state"] = PASSED
    return PASSED


def finish(player: Player, facts: Mapping[str, Any]) -> None:
    """Write the list of files, whatever the end was, and say what to do with them."""
    out, state = player.out, player.state
    cut_torn_lines(out)
    record = files_record(out, {**facts, "state": state["state"]})
    layout.write_atomic(out / FILES, jcs(record))
    size = sum(entry["size"] for entry in record["files"]) / 1_000_000
    hours = state["used_ms"] / 3_600_000
    if state["state"] == PASSED:
        player.say(f"DONE after {hours:.1f} hours. These files must be saved:")
    elif state["state"] in RESUMABLE:
        player.say(f"NOT FINISHED after {hours:.1f} hours. The same command goes on from here.")
        player.say("If it does not go on, these files must still be saved:")
    else:
        player.say(f"THE CAMPAIGN DID NOT PASS ({state['state']}), after {hours:.1f} hours.")
        player.say("More hours do not help. These files must still be saved, they show why:")
    player.say(f"  {out} ({len(record['files'])} files, {size:.0f} MB, listed in {FILES})")
    player.say("Do not give the machine back before they are stored (docs/run-results.md).")


def refuse_unmeasurable(commands: Commands, games: int) -> None:
    """What T2 needs and the evaluation would refuse only after the sample: generation 0 with its
    learner state, and enough teams that the run did not train on. The evaluation asks again."""
    try:
        layout.verify_without_games(commands.pair.run_dir, 0)
    except layout.RunDirError as error:
        raise wrong(f"generation 0 is not whole, and T2 plays against it: {error}") from error
    folder = commands.host.dataset if commands.teams is None else commands.teams.path
    needed, held = games // 2, validation_teams(folder) // 2
    if held < needed:
        raise wrong(
            f"T2 needs {needed} pairs of validation teams, the dataset has {held}: name another "
            "one with --eval-dataset-dir and --eval-dataset-hash"
        )


def check_start(args: argparse.Namespace, ask: Callable[[str], str], *, any_rule: bool) -> None:
    """What can be known before anything is played or written."""
    if not any_rule:
        refuse_changed_rule()
    unasked = args.max_hours is None and not args.estimate_only
    if unasked and ask is ask_terminal and not sys.stdin.isatty():
        raise wrong("without a terminal give --max-hours; --estimate-only shows the hours first")
    if shutil.disk_usage(args.run_dir).free < FREE_BYTES:
        raise wrong(f"less than {FREE_BYTES // 1024**3} GiB of disk are free")


def run(
    args: argparse.Namespace,
    ask: Callable[[str], str],
    say: Callable[[str], None],
    poll: float,
    *,
    any_rule: bool,
) -> str:
    """The campaign's end."""
    if any(value and is_secret(name) for name, value in os.environ.items()):
        raise wrong("a credential is set in the environment; this command needs none")
    check_start(args, ask, any_rule=any_rule)
    run_dir = args.run_dir.resolve()
    teams = from_values(args.eval_dataset_dir, args.eval_dataset_hash)
    rule = load_native_check_rule()
    end = size_of(rule, args.battles)
    identity = pair_identity(run_dir, args.generation, args.member, args.engine_data)
    config = layout.read_json(run_dir / "run-config.json")
    dataset = config.get("team_dataset")
    if dataset is None:
        raise wrong("the run has no team dataset to draw the battles from")
    out: Path = run_dir.with_name(f"{run_dir.name}.campaign")
    (out / LOGS).mkdir(parents=True, exist_ok=True)
    with locked(out):
        wait_for_left(out)
        before = read_state(out)
        processes = processes_of(before, args.processes)
        node = args.node or installed_node()
        native = native_facts(node)
        settings = {
            "policy_id": identity["policy_id"],
            "fork_commit": native["fork_commit"],
            "dataset_hash": dataset["dataset_hash"],
            "rule_sha256": hashlib.sha256(jcs(rule)).hexdigest(),
            "native_sha256": native["native_sha256"],
            "processes": processes,
            # absent when not given, so that a campaign begun without the option goes on
            **({} if teams is None else {"evaluation_dataset_hash": teams.dataset_hash}),
        }
        state = open_state(before, settings)
        stop = str(state["state"])
        extended = is_extended(out, end, state["state"], asked=args.battles is not None)
        # the marks are the rule's; only the number of battles is what was asked for
        sized = {**rule, "check_1": {**rule["check_1"], "min_battles": end}}
        host = Host(
            node,
            args.python.absolute(),
            native,
            args.engine_data.resolve(),
            (REPO / dataset["path"]).resolve(),
        )
        pair = Pair(run_dir, args.generation, args.member, identity)
        commands = Commands(pair, host, out, MIXES * processes, teams)
        player = Player(out, processes, state, say, args.max_hours, poll)
        if extended or state["state"] in {RUNNING, *RESUMABLE}:
            if not commands.record.exists():
                refuse_unmeasurable(commands, rule["pair_tests"]["t2_games"])
            # first of all: while it goes on, no list says how it ended
            (out / FILES).unlink(missing_ok=True)
            state |= {"state": RUNNING, "cause": None, "battle": None}
            player.save()
            (out / IDENTITY).write_bytes(jcs(identity) + b"\n")
            stop = end_of(
                player, lambda: play_all(player, commands, sized, args, ask), extended=extended
            )
            player.save()
        finish(
            player,
            {
                "run_key": config["seeds"]["run_key"],
                "run_config_hash": identity["run_config_hash"],
                "generation": args.generation,
                "dataset_hashes": [dataset["dataset_hash"]],
            },
        )
        return stop


def hours(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("a number of hours above 0")
    return value


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return value


def main(
    argv: Sequence[str] | None = None,
    *,
    ask: Callable[[str], str] = ask_terminal,
    poll: float = POLL_SECONDS,
    any_rule: bool = False,
) -> int:
    """``any_rule`` is for tests alone and no option: it takes a rule that is not committed."""
    parser = argparse.ArgumentParser(prog="python -m areneon_ml.loop.pair_campaign")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--member", default=None, help="of a population run")
    parser.add_argument(
        "--engine-data", type=Path, required=True, help="the table the run was trained with"
    )
    parser.add_argument(
        "--max-hours",
        type=hours,
        help="go on without asking if the estimate fits, and stop when this much is used",
    )
    parser.add_argument(
        "--estimate-only", action="store_true", help="play the sample, print the hours and end"
    )
    parser.add_argument(
        "--processes", type=positive, help="battles at once (default: half the processors)"
    )
    parser.add_argument(
        "--battles",
        type=positive,
        help="of the whole campaign, scripted ones included (default: the rule's least); "
        "a larger number extends a campaign that passed",
    )
    add_arguments(parser)
    parser.add_argument("--node", help="default: the one the run-host setup installed")
    parser.add_argument("--python", type=Path, default=REPO / ".venv/bin/python")
    args = parser.parse_args(argv)

    def say(text: str) -> None:
        print(text, flush=True)

    try:
        end = run(args, ask, say, poll, any_rule=any_rule)
    except (
        CampaignError,
        EvalDatasetError,
        NativeCheckRuleError,
        PairIdentityError,
        layout.RunDirError,
        OSError,
    ) as error:
        say(f"pair_campaign: {error}")
        return WRONG
    return DONE if args.estimate_only and end == STOPPED else exit_code(end)


if __name__ == "__main__":
    sys.exit(main())
