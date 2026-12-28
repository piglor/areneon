"""The runs of the sheet experiment: does a policy that reads the opponent's sheet play closed games better?

  .venv/bin/python -m scripts.sheet_experiment write --ledger HEX12 --games 2304 --generations 40 --seeds A [B] --trial-result FILE --learning-rate NAME
  .venv/bin/python -m scripts.sheet_experiment report

Two arms with one seed or two each, all from fresh networks on the public synthetic training teams. The sheet arm reads the
opponent's sheet, plays open sheets only at first and then half its games closed. The control arm has no sheet input and
plays closed games only. Everything else is the same in both. `--games` counts the baselines' games too. A seed N gives
the initial weights N (Preview) and N + 1 (Battle) and the learner's shuffles N + 2.

`write` makes, under `.tmp/sheet-experiment/`, a config and a limits file for each run, and `declaration.json`: the config
hashes, the engine, the evaluation teams of each pair of runs and where the untested values come from. Record it before
the first game. The hours of a run come from what `scripts.trial result` printed. The match is played at generation 40 and
the sheet arm plays open sheets only for 10 generations; with another `--generations` both have to be given. It needs a checkout at the commit the
runs play at, with its TypeScript packages and Showdown built, and Node in `PATH`. It writes over nothing: another choice
needs another `--out`.

One run goes first and alone, up to generation 12, whatever the learning rate: its safety stops see the full rate at the
full size before the others cost anything. Its strength is not looked at then.

The hours and the money of the whole experiment have a limit, in a private file of the owner (`scripts/run_budget.py`). `write`
refuses a trial result over it, and one above the mark at which the owner is asked again, unless the yes is recorded:
`--owner-agreed USD WHERE`. `scripts/run_budget.py` says how the hours count; `elsewhere --hours H` adds those of earlier machines.

`report`, on the machine of the runs, says whether the comparison still holds: a run that was stopped because its training
or its games went wrong ends it for all of them, also when that stop was accepted. A collapsed network is such a cause, by
the learning-rate pilot's rule (`COLLAPSE_RULE`); a single alarm before the last generation is only reported.
`scripts/start_run.py` starts no run of an experiment whose declaration calls that rule provisional. Exit code 0: every
match may be played; 1: not yet, not any more, or refused.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from areneon_ml.inspector import collapse_check
from areneon_ml.inspector.checkpoint_health import Thresholds
from areneon_ml.learner.config import read_run_config
from areneon_ml.model.encoder import ENCODER_FORMAT

from scripts import (
    learning_rate_pilot,
    native_profile,
    run_budget,
    run_host,
    run_status,
    start_run,
    start_settings,
    trial,
)

ROOT = Path(__file__).resolve().parent.parent
FILES = ".tmp/sheet-experiment"
TEAMS = "config/evaluation/sheet-policy-teams.json"
DECLARATION = "declaration.json"
#: What the runs' names begin with; a repeated experiment needs another, for a name decides which games are played.
NAME = "sheet-experiment"
#: Each arm, and the trial's run with the same inputs.
ARMS = {"sheet": trial.SHEET, "control": trial.CONTROL}
SEEDS = ("a", "b")
SEEDED = ("init_preview", "init_battle", "learner")
#: The sheet arm's first generations, in which it learns to use a sheet that is true.
OPEN_ONLY = 10
#: The match that is judged, and its size: every team pair from both seats.
MATCH = "run-argmax"
MATCH_GAMES, MATCH_PAIRS = 1070, 535
#: With more forfeits than this among its games a match does not count.
MATCH_FORFEITS_PPM = 20_000
ONE_HALF_PPM = 500_000
#: The generation that is judged; both are declared for runs of this length.
JUDGED = 40
#: The hours a run may use, over what the trial's speed predicts.
SPARE = 1.25
#: Stops that say something about the training or the games of a run, not about its machine: the comparison is over.
UNSOUND = (
    "non_finite_loss",
    "clip_fraction",
    "approx_kl",
    "forfeits",
    "unreadable_generation",
    "collapse",
)
#: The run that goes first and alone, and how far: a rate that rises reaches its last value in generation 11.
FIRST_ARM, FIRST_SEED, FIRST_GENERATIONS = "control", "a", 12
ORDER = (
    "the first run plays alone up to this generation; if no safety stop came, it goes on and the others follow. "
    "Only its safety values are looked at before that, never its strength"
)
RULE = "a run stopped for one of these causes ends the comparison of all runs"
#: The learning-rate pilot's own rule; its numbers are read from the pilot's declaration. `start_run` asks for the status.
COLLAPSE_RULE = {
    "status": start_run.DECIDED,
    "source": learning_rate_pilot.DECLARATION,
    "rule": "every generation is checked, both networks. A run is stopped, which ends the comparison, when the same network has "
    "an alarm in `alarms_in_a_row` generations in a row, or has one at the last generation, or has numbers that are not "
    "finite. Any other alarm is only reported",
    "unchecked": "a check that cannot be made stops the run too. It is made by hand and judged by this rule before that stop is "
    "accepted, with the check's own output; until then no match is played and no other run is started",
}
#: What nobody has tested for this experiment.
UNTESTED = {
    "source": trial.TEMPLATE,
    "note": "taken over from the speed test's config, the same in all runs; not a tested choice",
    "values": [
        "network",
        "opponents and their shares",
        "max_turns",
        "excluded_abilities",
        "the rest of ppo",
    ],
}
#: What the experiment is declared with: the encoder's format and the version of the engine-data table.
VERSIONS = {"encoder_format": 5, "engine_data": 2}


class Refused(Exception):
    """What keeps the configs from being written; the message states the rule."""


def versions(root: Path, format_id: str) -> dict[str, int]:
    """What this checkout would play with."""
    number = start_run.engine_data(root, format_id).stem.removeprefix("engine-data").lstrip("-")
    return {"encoder_format": ENCODER_FORMAT, "engine_data": int(number or 1)}


def run_key(arm: str, seed: str, name: str = NAME) -> str:
    return f"{name}-{arm}-{seed}"


def run_config(
    template: Mapping[str, Any],
    arm: str,
    seed: str,
    number: int,
    *,
    games: int,
    engines: list[dict[str, Any]],
    open_only: int = OPEN_ONLY,
    name: str = NAME,
) -> dict[str, Any]:
    """One run; the source hashes are placeholders still."""
    config = trial.run_config(template, ARMS[arm], games, engines, rows=True)
    key = run_key(arm, seed, name)
    config["seeds"] = {"run_key": key} | {seeded: number + i for i, seeded in enumerate(SEEDED)}
    config["team_dataset"]["path"] = f".tmp/inputs/{key}/dataset"
    if "sheet_regimes" in config:
        config["sheet_regimes"]["open_only_generations"] = open_only
    return config


def schedule(generations: int, judged: int | None, open_only: int | None) -> tuple[int, int]:
    """The judged generation and the open-only ones: declared for runs of 40, to be given for any other length."""
    if generations == JUDGED:
        judged, open_only = (
            JUDGED if judged is None else judged,
            OPEN_ONLY if open_only is None else open_only,
        )
        if (judged, open_only) != (JUDGED, OPEN_ONLY):
            raise Refused(
                f"runs of {JUDGED} generations are declared: judged at {JUDGED}, {OPEN_ONLY} open only"
            )
    elif judged is None or open_only is None:
        raise Refused(
            f"other than {JUDGED} generations need --judged-generation and --open-only: they are set before the start"
        )
    if not 0 <= open_only < judged <= generations:
        raise Refused(
            "--open-only is below --judged-generation, and that is no later than --generations"
        )
    return judged, open_only


def seconds(timed: Mapping[str, Any], arm: str, games: int) -> int:
    """A generation of this arm, at the speed the trial had."""
    try:
        return math.ceil(trial.generation_seconds(timed["runs"], ARMS[arm], games))
    except (KeyError, TypeError):
        raise Refused("--trial-result is not what `scripts.trial result` prints") from None
    except trial.Refused as exc:
        raise Refused(f"--trial-result: {exc}") from None


def limits(key: str, each: int, generations: int, alarms_in_a_row: int) -> dict[str, Any]:
    """The watchdog's limits: its safety stops, and no rule that ends one run earlier than another."""
    return {
        "format": "run-limits/1",
        "run_key": key,
        "max_hours": math.ceil(each * generations * SPARE / 3600),
        "max_generations": generations,
        "calibration_generation": 2,
        "calibration_seconds": each,
        "calibration_permille": 1300,
        # The bounds the long single lineage was held to.
        "clip_ppm": 600_000,
        "kl_ppm": 200_000,
        "forfeit_ppm": 20_000,
        "collapse_generations": list(range(1, generations + 1)),
        "collapse_alarms_in_a_row": alarms_in_a_row,
        "disk_used_permille": 900,
        "max_unpushed_generations": 3,
        # Off: no such generation is ever played.
        "plateau_every": generations + 1,
        "plateau_games": 2,
        "plateau_score_ppm": 1,
        "plateau_results": 1,
    }


def budget_of(
    root: Path,
    timed: Mapping[str, Any],
    games: int,
    generations: int,
    *,
    seeds: int,
    agreed: tuple[float, str] | None,
) -> dict[str, Any]:
    """What the experiment may use and is expected to cost, for the declaration; refused when the owner has to be asked."""
    try:
        budget = run_budget.read_budget(root)
    except run_budget.OverBudget as exc:
        raise Refused(str(exc)) from None
    try:
        price, on_top = float(timed["price"]), float(timed["hours_on_top"])
        machine = timed["machine"]
        hours, usd = trial.cost(
            timed["runs"],
            games,
            generations,
            seeds=seeds,
            on_top=on_top,
            price=price,
            machine=machine,
        )
    except (KeyError, TypeError, ValueError):
        raise Refused("--trial-result is not what `scripts.trial result` prints") from None
    if machine is None:
        raise Refused(
            "--trial-result does not say how long the trial's machine ran: ask for it on that machine"
        )
    said = f"at the trial's speed the experiment takes {hours:.1f} h and costs {usd:.2f} USD"
    if hours > budget.hours:
        raise Refused(f"{said}: over the hours of the budget")
    if usd > budget.usd:
        raise Refused(f"{said}: over the budget")
    if agreed is None and usd > budget.ask_above_usd:
        raise Refused(
            f"{said}: above the sum at which the owner is asked again; record the yes with --owner-agreed USD WHERE"
        )
    if agreed is not None:
        if usd <= budget.ask_above_usd:
            raise Refused("--owner-agreed is only for a cost above the sum at which they are asked")
        if usd > agreed[0]:
            raise Refused(f"{said}: more than the owner agreed to")
        if not agreed[1].strip():
            raise Refused("--owner-agreed names where the owner's yes is written down")
    return {
        # The limits themselves are private, and a declaration is not.
        "limits_hash": budget.hash,
        "price": price,
        "expected_hours": round(hours, 1),
        "expected_usd": round(usd, 2),
        "owner_agreed": None if agreed is None else {"where": agreed[1]},
        "trial_machine": machine,
    }


def write(
    root: Path,
    out: Path,
    *,
    ledger: str,
    games: int,
    generations: int,
    seeds: Sequence[int],
    trial_result: Path,
    learning_rate: str,
    judged: int | None = None,
    open_only: int | None = None,
    agreed: tuple[float, str] | None = None,
    name: str = NAME,
    node: str = "node",
    run: Callable[..., str] = native_profile.shell,
) -> dict[str, Any]:
    """Write the configs of the runs; the declaration."""
    template = json.loads((root / trial.TEMPLATE).read_text(encoding="utf-8"))
    try:
        template["ppo"] |= learning_rate_pilot.rate(root, learning_rate)
    except learning_rate_pilot.Refused as exc:
        raise Refused(str(exc)) from None
    pilot = json.loads((root / learning_rate_pilot.DECLARATION).read_text(encoding="utf-8"))
    in_a_row = pilot["stops"]["alarms_in_a_row"]
    teams = json.loads((root / TEAMS).read_text(encoding="utf-8"))
    judged, open_only = schedule(generations, judged, open_only)
    timed = start_run.read(trial_result, "--trial-result")
    each = {arm: seconds(timed, arm, games) for arm in ARMS}
    if (trialled := timed.get("learning_rate")) != learning_rate:
        raise Refused(
            f"--trial-result is of a trial at the learning rate {trialled}: its times do not count here"
        )
    try:
        settings = start_settings.check(timed.get(start_settings.FIELD), "--trial-result")
    except start_settings.Wrong as exc:
        raise Refused(str(exc)) from None
    if not 1 <= len(seeds) <= len(SEEDS):
        raise Refused("--seeds takes one seed or two")
    if len(seeds) > 1 and abs(seeds[0] - seeds[1]) < len(SEEDED):
        raise Refused(f"the two seeds are at least {len(SEEDED)} apart: each gives that many")
    budget = budget_of(root, timed, games, generations, seeds=len(seeds), agreed=agreed)
    if (found := versions(root, template["format_id"])) != VERSIONS:
        raise Refused(f"the experiment is declared with {VERSIONS}, this checkout has {found}")
    if teams["training"]["dataset_hash"] != native_profile.DATASET_HASH:
        raise Refused("the evaluation teams were kept apart from another training dataset")
    if out.exists():
        raise Refused("--out exists already: a config that a run may have used is not replaced")
    engines = trial.engines(root, ledger)
    numbers = dict(zip(SEEDS, seeds, strict=False))
    configs = {
        run_key(arm, seed, name): run_config(
            template,
            arm,
            seed,
            number,
            games=games,
            engines=engines,
            open_only=open_only,
            name=name,
        )
        for seed, number in numbers.items()
        for arm in ARMS
    }
    bounds = {
        run_key(arm, seed, name): limits(run_key(arm, seed, name), each[arm], generations, in_a_row)
        for seed in numbers
        for arm in ARMS
    }
    hashes = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(prefix=f"{out.name}.", dir=out.parent))
    try:
        for key, config in configs.items():
            path = made / f"{key}.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            trial.fill_sources(root, path, node, run)
            text = json.dumps(bounds[key], indent=1) + "\n"
            (made / f"limits-{key}.json").write_text(text, encoding="utf-8")
            hashes[key] = read_run_config(json.loads(path.read_text(encoding="utf-8"))).hash
        declaration = {
            "run_config_hashes": hashes,
            "games": games,
            "generations": generations,
            "judged_generation": judged,
            "open_only_generations": open_only,
            "seeds": numbers,
            "predicted_seconds_per_generation": each,
            "max_hours": {key: bound["max_hours"] for key, bound in bounds.items()},
            "limits": bounds,
            "budget": budget,
            start_settings.FIELD: settings,
            "order": {
                "first": run_key(FIRST_ARM, FIRST_SEED, name),
                "alone_up_to": min(FIRST_GENERATIONS, generations),
                "rule": ORDER,
            },
            "stop_rule": {"causes": list(UNSOUND), "rule": RULE},
            "collapse_rule": COLLAPSE_RULE
            | {
                "alarms_in_a_row": in_a_row,
                "last_generation": generations,
                "thresholds": asdict(Thresholds()),
            },
            "learning_rate": {"name": learning_rate, "source": learning_rate_pilot.DECLARATION},
            "untested": UNTESTED,
            **found,
            "training_dataset_hash": native_profile.DATASET_HASH,
            "backends": engines,
            "matches": [
                {
                    "sheet": run_key("sheet", seed, name),
                    "control": run_key("control", seed, name),
                    "generation": judged,
                    "dataset_id": one["dataset_id"],
                    "dataset_hash": one["dataset_hash"],
                }
                for seed, one in zip(numbers, teams["sets"], strict=False)
            ],
        }
        (made / DECLARATION).write_text(json.dumps(declaration, indent=1) + "\n", encoding="utf-8")
        made.chmod(0o755)
        made.rename(out)
    except BaseException:  # nothing half-written stays, whatever went wrong
        shutil.rmtree(made)
        raise
    return declaration


def _not_checked(
    record: Mapping[str, Any], run: Path, rule: Mapping[str, Any], accepted: bool
) -> str | None:
    """Why the check made by hand does not settle this stop, or None when it does. The output is in the accepted stop; when it was
    lost on the way to another machine, one made again beside the run is as good. A stop still open is not settled by it."""
    generation = int(record.get("generation", 0))
    path = collapse_check.output_file(run, generation)
    made = record.get("collapse_check") or run_status.read(path)
    if not made:
        return "no output of the check"
    return collapse_check.problem(made, run, generation, rule) or (
        None if accepted else "the stop is not accepted yet"
    )


def report(out: Path, runs: Path) -> tuple[list[str], bool]:
    """One line for each run, then whether the matches may be played."""
    declared = start_run.read(out / DECLARATION, "the declaration")
    judged = declared["judged_generation"]
    first, alone = declared["order"]["first"], declared["order"]["alone_up_to"]
    lines: list[str] = []
    unsound: list[str] = []
    unchecked: list[str] = []
    unknown: list[str] = []
    ready = True
    for key in declared["run_config_hashes"]:
        folder = runs / f"{key}.watch"
        stops = sorted(
            folder.glob("accepted-stop-*.json"), key=lambda path: (len(path.name), path.name)
        )
        records = [run_status.read(p) for p in [*stops, folder / "stop.json"] if p.exists()]
        found = [str(record.get("cause", "not known")) for record in records]
        newest = run_status.newest(runs / key)
        ready = ready and newest >= judged
        lines.append(
            f"{key}: generation {newest} of {judged}"
            + (f", stops: {', '.join(found)}" if found else "")
        )
        unsound += [f"{key} ({c})" for c in found if c in declared["stop_rule"]["causes"]]
        for at, record in enumerate(records):
            if record.get("cause") == start_run.UNCHECKED:
                why = _not_checked(
                    record, runs / key, declared["collapse_rule"], accepted=at < len(stops)
                )
                unchecked += [] if why is None else [f"{key} ({why})"]
        if any("cause" not in record for record in records):
            unknown.append(key)
    if unsound:
        lines.append(
            f"THE COMPARISON IS OVER: {', '.join(unsound)}. {RULE}: play no match, and start all of them again with another --name."
        )
    elif unchecked:
        lines.append(
            f"NOT CHECKED: {', '.join(unchecked)}. Make the collapse check by hand (docs/rented-run.md) and accept the stop with its output; until then play no match and start no other run. If the reason is a collapse, or numbers that are not finite, the comparison is over."
        )
    elif unknown:
        lines.append(
            f"CAUSE NOT KNOWN: {', '.join(unknown)}. The file of an accepted stop does not name it: read it in the run's stored stops, and play no match before."
        )
    elif run_status.newest(runs / first) < alone:
        lines.append(f"Start no other run before {first} has reached generation {alone}.")
    elif ready:
        lines.append("The comparison holds, and every match may be played.")
    else:
        lines.append(
            "The comparison holds so far. No match is played before every run has reached its generation."
        )
    return lines, ready and not (unsound or unchecked or unknown)


def _judged(printed: Mapping[str, Any], declared: Mapping[str, Any]) -> bool:
    """Whether this result of a match has the sheet policy above one half; refused when it is another match or does not count."""
    try:
        (found,) = printed["generations"]
        match = next(one for one in found["matches"] if one["match_id"] == MATCH)
        played = (found["generation"], found["head_to_head"]["generation"])
        size, forfeits = (match["games"], match["pairs"]), match["forfeits"]
        sheets, low = match["sheet"]["valid"], match["interval_low_ppm"]
    except (KeyError, TypeError, ValueError, StopIteration):
        raise Refused(
            "a result is not what `loop progress` prints of a match of the sheet policy"
        ) from None
    if played != (declared["generation"], declared["generation"]):
        raise Refused("a result is of another generation than the declared one")
    if size != (MATCH_GAMES, MATCH_PAIRS):
        raise Refused(
            f"a match has {MATCH_GAMES} games and {MATCH_PAIRS} team pairs, and a result has not"
        )
    if forfeits * 1_000_000 > MATCH_FORFEITS_PPM * MATCH_GAMES or sheets is not True:
        raise Refused(
            "a match does not count: too many forfeits or refused sheets. It is played again, whole"
        )
    return bool(low > ONE_HALF_PPM)


def chosen_arm(declared: Mapping[str, Any], results: Sequence[Mapping[str, Any]]) -> str:
    """The arm the matches chose. `results`: what `loop progress` printed, one for each declared match. The sheet arm needs
    the lower end of the 95% interval above one half in every one of them."""
    try:
        matches = {one["control"]: one for one in declared["matches"]}
        played = {one["generations"][0]["head_to_head"]["run_id"]: one for one in results}
    except (KeyError, TypeError, IndexError):
        raise Refused("this is no declaration of the experiment, or no result of a match") from None
    if not matches or len(results) != len(matches) or played.keys() != matches.keys():
        raise Refused("one result of every declared match is needed, and no other")
    above = [_judged(played[name], one) for name, one in matches.items()]
    return "sheet" if all(above) else "control"


def _hours(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError("a number from 0")
    return value


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.sheet_experiment", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("write", help="the configs, the limits and the declaration")
    make.add_argument("--ledger", required=True, help="12 digits of the battle ledger's hash")
    make.add_argument("--games", type=int, required=True, help="of a generation, baselines too")
    make.add_argument("--generations", type=int, required=True, help="of every run")
    make.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        required=True,
        help="one, or two: each gives a run of either arm",
    )
    make.add_argument(
        "--trial-result", type=Path, required=True, help="what `scripts.trial result` printed"
    )
    make.add_argument(
        "--judged-generation", type=int, help=f"given when --generations is not {JUDGED}"
    )
    make.add_argument(
        "--open-only", type=int, help="the sheet arm's first generations; given likewise"
    )
    make.add_argument(
        "--learning-rate", required=True, help="the winner of the learning-rate pilot, by its name"
    )
    make.add_argument("--name", default=NAME, help="of the experiment; another when it is repeated")
    make.add_argument(
        "--owner-agreed",
        nargs=2,
        metavar=("USD", "WHERE"),
        help="the owner's yes to a cost above the mark of the budget: up to how much, and where it is written down",
    )
    spent = commands.add_parser(
        "elsewhere", help="write down the hours of the machines before this one"
    )
    spent.add_argument("--hours", type=_hours, required=True, help="all of them, the trial's too")
    told = commands.add_parser("report", help="whether the comparison still holds")
    told.add_argument("--runs", type=Path, default=Path(".tmp/runs"))
    for command in (make, told):
        command.add_argument("--out", type=Path, default=Path(FILES))
    args = parser.parse_args(argv)
    if args.command == "elsewhere":
        run_budget.write_elsewhere(root, args.hours)
        print(f"{args.hours:g} h on other machines count towards the experiment's budget")
        return 0
    try:
        agreed = None
        if args.command == "write" and args.owner_agreed is not None:
            agreed = (_hours(args.owner_agreed[0]), args.owner_agreed[1])
        if args.command == "report":
            lines, ready = report(root / args.out, root / args.runs)
            print("\n".join(lines))
            return 0 if ready else 1
        declaration = write(
            root,
            root / args.out,
            ledger=args.ledger,
            games=args.games,
            generations=args.generations,
            seeds=args.seeds,
            trial_result=args.trial_result.resolve(),
            judged=args.judged_generation,
            open_only=args.open_only,
            learning_rate=args.learning_rate,
            agreed=agreed,
            name=args.name,
        )
    except (
        Refused,
        trial.Refused,
        run_host.Refused,
        native_profile.Refused,
        start_run.Refused,
    ) as exc:
        print(f"sheet-experiment: refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(declaration, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
