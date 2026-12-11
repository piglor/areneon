"""The CI sweeps of the native observation path (ADR-033 section 3, #1591). Standard library only.

    python3 scripts/native_observation_sweep.py light|heavy --commit SHA [--out DIR] [--battles N]

A sweep draws fresh seeded battles (`native-observation-fresh.ts`: `runBattle` on the pinned
Showdown, the three mixes in turn, the fixtures' dev teams, seeds from the commit) and replays the
regression corpus, then runs the harness (`bit-equality self-run --all --fresh DIR`) once per
view, the views in parallel, over every committed corpus and the fresh battles. A view whose Rust
twin exists is compared with it (`--rust`); the others run their reference against itself, so each
comparison switches on as its component lands (PORTED below, one line per port).

    light   16 fresh battles, 15 minutes: every non-documentation pull request
    heavy   2,000 fresh battles, 3 hours: nightly on main, and a release pull request

A failing fresh battle turns the run red and writes its recipe, which replays it, to
`DIR/artifact/fixtures/native-observation/regressions/<seed hex>.json`: the artifact the fixing
pull request commits. A sweep over budget fails (exit 3), it is never skipped or shortened.
Exit codes: 0 passed, 1 a difference or a failure, 2 usage or a failure to run, 3 over budget.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRESH_SCRIPT = "packages/team-dataset/scripts/native-observation-fresh.ts"
REGRESSIONS = "fixtures/native-observation/regressions"
BIN = "target/release/bit-equality"

# The harness views, heaviest first so the parallel run finishes together.
VIEWS = ("reducer", "rows", "assumed-sets", "public", "world-facts", "history-facts", "encoder")
# The views whose Rust twin exists: compared with it. One line moves when a component lands.
PORTED = frozenset({"reducer", "public", "world-facts", "history-facts"})
# The views split over several processes: the feature builders of `rows` are the long pole.
SHARDS = {"rows": 3}


@dataclass(frozen=True)
class Mode:
    battles: int
    budget_seconds: int


MODES = {"light": Mode(16, 15 * 60), "heavy": Mode(2000, 3 * 60 * 60)}

EXIT_PASSED, EXIT_FAILED, EXIT_USAGE, EXIT_OVER_BUDGET = 0, 1, 2, 3
# Where the fresh script lists the battles that did not finish. It is below `recipes/` because the
# harness reads every .json file of the fresh directory itself.
FAILURES = "_failures.json"
_SEED_FILE = re.compile(r"^[0-9a-f]{32}$")
_PROBLEM = re.compile(
    rf"(?:^|\s)(?P<view>{'|'.join(VIEWS)}) (?P<file>\S+\.json) (?P<seat>p1|p2|a1|a2): "
)
_SUMMARY = re.compile(
    r"equal (?P<equal>\d+) / differing or failed (?P<bad>\d+) / not ported (?P<unported>\d+)"
)


@dataclass
class RunResult:
    code: int
    output: str
    over_budget: bool = False


# How a command is run: (name, argv, seconds left) -> its result. The seam of the tests.
Runner = Callable[[str, list[str], float], RunResult]


def run_command(
    name: str, argv: list[str], timeout: float, log: Path, cwd: Path = ROOT
) -> RunResult:
    """Run `argv`, its output in `log` too; kill the process group when `timeout` seconds pass."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as sink:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "ARENEON_ROOT": str(cwd)},
        )
        try:
            code = process.wait(timeout=max(timeout, 0.001))
            over = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code, over = 124, True
    return RunResult(code, log.read_text(encoding="utf-8", errors="replace"), over)


def tasks() -> list[tuple[str, str]]:
    """(task name, view): a sharded view is several tasks, `rows.1` to `rows.3`."""
    found: list[tuple[str, str]] = []
    for view in VIEWS:
        count = SHARDS.get(view, 1)
        found += [(f"{view}.{k + 1}" if count > 1 else view, view) for k in range(count)]
    return found


def view_argv(binary: str, task: str, fresh: str) -> list[str]:
    view, _, number = task.partition(".")
    argv = [binary, "self-run", "--all", "--views", view, "--fresh", fresh]
    if number:
        argv += ["--shard", f"{int(number) - 1}/{SHARDS[view]}"]
    return [*argv, "--rust"] if view in PORTED else argv


def problem_files(output: str) -> list[tuple[str, str]]:
    """The (view, file) of each job a harness report names as differing or failed."""
    found: list[tuple[str, str]] = []
    for line in output.splitlines():
        match = _PROBLEM.search(line)
        if match and (match["view"], match["file"]) not in found:
            found.append((match["view"], match["file"]))
    return found


def counts(output: str) -> tuple[int, int, int]:
    match = _SUMMARY.search(output)
    return (int(match["equal"]), int(match["bad"]), int(match["unported"])) if match else (0, 0, 0)


@dataclass
class Report:
    mode: str
    commit: str
    seconds: float = 0.0
    budget_seconds: int = 0
    over_budget: bool = False
    battles_requested: int = 0
    fresh_failures: list[dict[str, str]] = field(default_factory=list)
    views: dict[str, dict[str, int]] = field(default_factory=dict)
    differing: list[dict[str, str]] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    verdict: str = "passed"

    def exit_code(self) -> int:
        if self.over_budget:
            return EXIT_OVER_BUDGET
        return EXIT_PASSED if self.verdict == "passed" else EXIT_FAILED


def write_artifact(out: Path, fresh_rel: str, seeds: list[str]) -> list[str]:
    """Copy the recipe of each failing seed to the path the fixing pull request commits it at."""
    written: list[str] = []
    for seed in seeds:
        source = ROOT / fresh_rel / "recipes" / f"{seed}.json"
        if not source.is_file():
            continue
        target = out / "artifact" / REGRESSIONS / f"{seed}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        written.append(f"{REGRESSIONS}/{seed}.json")
    return written


def failing_seeds(report: Report, fresh_rel: str) -> list[str]:
    seeds: list[str] = []
    for entry in report.differing:
        path = Path(entry["file"])
        if (
            path.parent.as_posix() == fresh_rel
            and _SEED_FILE.match(path.stem)
            and path.stem not in seeds
        ):
            seeds.append(path.stem)
    for failure in report.fresh_failures:
        seed = failure["seed"].removeprefix("sodium,")
        if seed not in seeds:
            seeds.append(seed)
    return seeds


@dataclass(frozen=True)
class Plan:
    mode: str
    commit: str
    out: Path
    battles: int
    budget_seconds: int
    jobs: int
    started: float

    @property
    def fresh(self) -> str:
        return (self.out / "fresh").relative_to(ROOT).as_posix()


def play_fresh(plan: Plan, report: Report, runner: Runner, left: Callable[[], float]) -> None:
    """Draw the fresh battles and replay the regression corpus; failures go in the report."""
    command = [
        "node",
        FRESH_SCRIPT,
        "--commit",
        plan.commit,
        "--battles",
        str(plan.battles),
        "--out",
        plan.fresh,
        "--regressions",
        REGRESSIONS,
    ]
    played = runner("fresh", command, left())
    failures = plan.out / "fresh" / "recipes" / FAILURES
    if played.over_budget:
        report.over_budget = True
    elif played.code not in (0, 1):
        report.verdict = "the fresh battles could not be played"
        message = played.output[-400:]
        report.fresh_failures.append({"seed": "-", "kind": "FreshScript", "message": message})
    else:
        listed: list[dict[str, str]] = (
            json.loads(failures.read_text(encoding="utf-8")) if failures.is_file() else []
        )
        report.fresh_failures = listed
        files = [p for p in (plan.out / "fresh").glob("*.json") if _SEED_FILE.match(p.stem)]
        # Exit 1 is "a battle failed", and it names it; any other exit 1 is a crash of the script,
        # and fewer battles than asked is a sweep of less than it claims: neither may pass.
        if (played.code == 1 and not listed) or len(files) + len(listed) < plan.battles:
            report.verdict = "the fresh battles could not be played"
            note = "exit 1 without a failure list" if not listed else "fewer battles than asked"
            report.fresh_failures.append({"seed": "-", "kind": "FreshScript", "message": note})


def compare_views(plan: Plan, report: Report, runner: Runner, left: Callable[[], float]) -> None:
    """Every view in parallel; a view that differs, fails or is over budget goes in the report."""
    with ThreadPoolExecutor(max_workers=max(plan.jobs, 1)) as pool:
        futures = {
            task: pool.submit(runner, task, view_argv(BIN, task, plan.fresh), left())
            for task, _ in tasks()
        }
        results = {task: future.result() for task, future in futures.items()}
    for task, result in results.items():
        view = task.partition(".")[0]
        equal, bad, unported = counts(result.output)
        report.views[task] = {
            "exit": result.code,
            "equal": equal,
            "differing_or_failed": bad,
            "not_ported": unported,
        }
        if result.over_budget:
            report.over_budget = True
        elif result.code != 0:
            report.verdict = "failed"
            named = problem_files(result.output)
            report.differing += [{"view": v, "file": f} for v, f in named]
            if not named:
                note = f"(exit {result.code}, see the log)"
                report.differing.append({"view": view, "file": note})


def sweep(plan: Plan, runner: Runner, clock: Callable[[], float] = time.time) -> Report:
    """Fresh battles, then every view; the report says what failed and where the recipes are."""
    report = Report(
        plan.mode, plan.commit, budget_seconds=plan.budget_seconds, battles_requested=plan.battles
    )
    deadline = plan.started + plan.budget_seconds

    def left() -> float:
        return deadline - clock()

    play_fresh(plan, report, runner, left)
    if not report.over_budget and report.verdict == "passed":
        compare_views(plan, report, runner, left)
    if report.fresh_failures and report.verdict == "passed":
        report.verdict = "failed"
    report.seconds = round(clock() - plan.started, 1)
    if report.seconds > plan.budget_seconds:
        report.over_budget = True
    if report.over_budget:
        report.verdict = "over budget"
    elif report.verdict != "passed":
        report.regressions = write_artifact(plan.out, plan.fresh, failing_seeds(report, plan.fresh))
    return report


def planted(real: Runner) -> Runner:
    """The negative control: real fresh battles, and the reducer view differs on one."""

    def run(name: str, argv: list[str], timeout: float) -> RunResult:
        if name == "fresh":
            return real(name, argv, timeout)
        if name != "reducer":
            return RunResult(0, "equal 1 / differing or failed 0 / not ported 0\n")
        fresh = argv[argv.index("--fresh") + 1]
        first = sorted(p.name for p in (ROOT / fresh).glob("*.json") if _SEED_FILE.match(p.stem))[0]
        line = f"reducer: reducer {fresh}/{first} p1: Compared(Differs(planted))\n"
        return RunResult(1, line + "equal 0 / differing or failed 1 / not ported 0\n")

    return run


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("mode", choices=sorted(MODES))
    parser.add_argument("--commit", required=True, help="the head commit: the seeds derive from it")
    parser.add_argument(
        "--out", default=".tmp/native-sweep", help="a directory below the repository root"
    )
    parser.add_argument("--battles", type=int, help="fresh battles (default: the mode's)")
    parser.add_argument("--budget", type=int, help="seconds (default: the mode's)")
    parser.add_argument(
        "--started",
        type=float,
        help="epoch seconds the job started, so set-up counts against the budget",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2, help="views run at once")
    parser.add_argument(
        "--plant-failure", action="store_true", help="negative control: report a planted difference"
    )
    return parser.parse_args(argv)


def main(
    argv: list[str], runner: Runner | None = None, clock: Callable[[], float] = time.time
) -> int:
    try:
        args = parse(argv)
    except SystemExit:
        return EXIT_USAGE
    mode = MODES[args.mode]
    battles = mode.battles if args.battles is None else args.battles
    budget = mode.budget_seconds if args.budget is None else args.budget
    out = (ROOT / args.out).resolve()
    if (
        not re.fullmatch(r"[0-9a-f]{40}", args.commit)
        or battles < 1
        or budget < 1
        or not out.is_relative_to(ROOT)
    ):
        sys.stderr.write(
            "native_observation_sweep: --commit is 40 hex digits, counts are positive, "
            "--out is below the repository\n"
        )
        return EXIT_USAGE
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    started = clock() if args.started is None else args.started

    def real(name: str, command: list[str], timeout: float) -> RunResult:
        return run_command(name, command, timeout, out / "logs" / f"{name}.log")

    chosen = runner or real
    plan = Plan(args.mode, args.commit, out, battles, budget, args.jobs, started)
    report = sweep(plan, planted(chosen) if args.plant_failure else chosen, clock)
    (out / "report.json").write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"{report.mode} sweep {report.verdict}: {report.seconds}s of {report.budget_seconds}s, "
        f"{len(report.fresh_failures)} fresh battle failures, "
        f"{len(report.differing)} differing jobs, "
        f"{len(report.regressions)} regression recipes in {out}/artifact\n"
    )
    for view, row in report.views.items():
        sys.stdout.write(f"  {view}: {row}\n")
    for entry in report.differing[:50]:
        sys.stdout.write(f"  differs: {entry['view']} {entry['file']}\n")
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
