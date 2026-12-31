"""The production run's config, from a declaration in which nothing is open any more.

  .venv/bin/python -m scripts.production_run open config/production/FILE.json
  .venv/bin/python -m scripts.production_run write config/production/FILE.json
  .venv/bin/python -m scripts.production_run write config/production/FILE.json --experiment DECLARATION --match RESULT --match RESULT

A declaration (`config/production/`) says what of the production run is decided. What is not decided yet is `null` there or
stands under `open`, with what it waits for: the sheet experiment (E1), the engine pin, the engine's
check, a trial on the machine, or the owner.
`open` prints that list; its exit code is 1 while there is one.

`write` makes the run config and the watchdog's limits in `.tmp/production/`, and refuses while anything is open. It also
records there what they were made of: `scripts/start_run.py` starts the run only from that config with those limits, and only while
the declaration is still the same, so a machine that plays the run needs the record too. Everything
the declaration does not name is as in the sheet experiment (`scripts/sheet_experiment.py`): the network, the encoder's
inputs, the opponents, and a collapse check after every generation. It writes over nothing.

`arm` may be "experiment": then the sheet experiment's matches decide it, so that the commit can be ready before they are played.
`write` needs its declaration and what `loop progress` printed of every match, judges them by the experiment's rule, and
records their hashes.

`teams` is "generated", or `{"real_permille": N}`: that share of the seats plays whole real teams, public ones and the owner's
own. `write` then needs `--real-teams FILE`, a JSON file on this computer that the public repository never holds:

  {"format": "real-teams/1",
   "own": {"snapshot_hash": "...", "pool_commitment": "...", "training_teams": 40},
   "public": {"snapshot_hash": "...", "source_weights": [{"source_id": "...", "weight": 4}]}}

The owner's share is 1.5 thousandths for each of their training teams, at most 150; the public teams have the rest. Without both,
nothing is written. Such a run is private, and starts with the owner's permit only (docs/own-teams.md).

`strength_check` is "off", or how often the newest networks play their own earlier ones, with which generated teams
(`config/evaluation/`), and when that stops the run. The start finds these teams in `.tmp/inputs/<run_key>/strength-teams/`.

`start` is there only for a run that starts from a stored round of an earlier run: `{"run_key": ..., "generation": N, "optimiser":
"carried"}`. `write` then needs `--start-point FILE`, what `python -m areneon_ml.loop start-point` printed for that round. `minibatch`
is there only when the run learns with another `minibatch_size` than the template: `"declared"`.

A decision is filled in in the declaration until the first game. After that the file stays as it is: a new version is a new file with another
`run_key`.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner.config import RunConfigError, read_run_config

from scripts import learning_rate_pilot, native_profile, run_host, start_run, start_settings, trial
from scripts import sheet_experiment as experiment

ROOT = Path(__file__).resolve().parent.parent
FOLDER = start_run.PRODUCTION
FORMAT = start_run.PRODUCTION_FORMAT
FILES = start_run.PRODUCTION_FILES
VERSIONS = ("encoder_format", "engine_data")
KEYS = {
    *("format", "format_id", "run_key", "template", "learning_rate", "minibatch_size"),
    *(
        "feature_sets",
        "closed_share_ppm",
        "excluded_abilities",
        *VERSIONS,
        "arm",
        "ledger",
        "experiment_arm",
        "games",
    ),
    *("generations", "open_only_generations", "seed", "seconds_per_generation"),
    *("start_settings", "strength_check", "teams", "open"),
}
#: Only in the declaration of a run that starts from a stored round of an earlier run.
START = "start"
START_KEYS = {"run_key", "generation", "optimiser"}
#: Only in one whose `minibatch_size` counts in place of the template's.
MINIBATCH = "minibatch"
DECLARED = "declared"
#: Only in one that does not take the template's: how much later decisions count in the grade of a choice, in millionths.
LAMBDA = "gae_lambda_micro"
MICRO = 1_000_000
OPTIONAL = {START, MINIBATCH, LAMBDA}
#: The least each number may be.
NUMBERS = {
    "minibatch_size": 1,
    "closed_share_ppm": 0,
    "encoder_format": 1,
    "engine_data": 1,
    "games": 1,
    "generations": 1,
    "open_only_generations": 0,
    "seed": 0,
    "seconds_per_generation": 1,
}
#: What may still be undecided.
UNDECIDED = {
    *("arm", "ledger", "experiment_arm", "games", "generations", "open_only_generations"),
    *("seed", "seconds_per_generation", "start_settings", "strength_check", "teams"),
}
#: `arm` when the experiment's matches decide it.
BY_EXPERIMENT = "experiment"
#: Every so many generations a match of so many games; so many scores in a row below the mark stop the run.
CHECK_KEYS = {"every", "games", "stop_below_ppm", "in_a_row", "teams"}
#: A score of every point, in millionths.
EVERY_POINT = 1_000_000
#: `teams` of a run without a real one.
GENERATED = "generated"
REAL_TEAMS_FORMAT = "real-teams/1"
#: What one training team of the owner's adds to their share of the seats, in millionths, and the most that share may be.
OWN_TEAM_PPM = 1500
OWN_PERMILLE = 150
PERMILLE = 1000
#: Where the public teams lie on every machine of such a run.
PUBLIC_TEAMS = ".tmp/public-teams"
OPEN_KEYS = {"name", "waits_for", "question"}
REFUSALS = (
    start_run.Refused,
    trial.Refused,
    experiment.Refused,
    learning_rate_pilot.Refused,
    run_host.Refused,
    native_profile.Refused,
)


class Refused(Exception):
    """What keeps the config from being written; the message states the rule."""


def expected_of_start(name: str, value: Any) -> str | None:
    """As `expected`, for the fields that a declaration may leave out."""
    if name == LAMBDA:
        share = type(value) is int and 0 <= value <= MICRO
        return None if share else "a whole number from 0 to 1000000"
    if name == MINIBATCH:
        return None if value == DECLARED else f'"{DECLARED}", or left out'
    good = (
        isinstance(value, dict)
        and set(value) == START_KEYS
        and isinstance(value["run_key"], str)
        and value["run_key"] != ""
        and type(value["generation"]) is int
        and value["generation"] > 0
        and value["optimiser"] in ("carried", "fresh")
    )
    rule = "an object with the earlier run's run_key, a generation from 1, and optimiser, carried or fresh"
    return None if good else rule


def expected(name: str, value: Any) -> str | None:
    """What this value has to be, or None when it is that: "768" is no number, and "no" would count as true."""
    if name in OPTIONAL:
        return expected_of_start(name, value)
    if name in NUMBERS:
        good = type(value) is int and value >= NUMBERS[name]
        rule = f"a whole number from {NUMBERS[name]}"
    elif name == "experiment_arm":
        good, rule = type(value) is bool, "true or false, without quotes"
    elif name == "ledger":
        good = isinstance(value, str) and re.fullmatch(r"[0-9a-f]{12}", value) is not None
        rule = "12 digits of the ledger's hash, in quotes"
    elif name == "feature_sets":
        good = isinstance(value, dict) and set(value) == set(experiment.ARMS)
        rule = "an object that names one set for each arm"
    elif name == "start_settings":
        # The start reads them with the same check: what is written here is never refused there for its form.
        try:
            start_settings.check(value, name)
        except start_settings.Wrong as exc:
            return f"an object from an option of the start to its text, or to true for an option without one: {exc}"
        return None
    elif name == "strength_check":
        good = value == "off" or (
            isinstance(value, dict)
            and set(value) == CHECK_KEYS
            and all(type(value[one]) is int and value[one] > 0 for one in CHECK_KEYS - {"teams"})
            and isinstance(value["teams"], str)
        )
        rule = f'"off", or an object of whole numbers from 1 with {", ".join(sorted(CHECK_KEYS))}, where teams is a file of config/evaluation/'
    elif name == "teams":
        good = value == GENERATED or (
            isinstance(value, dict)
            and set(value) == {"real_permille"}
            and type(value["real_permille"]) is int
            and 0 < value["real_permille"] < PERMILLE
        )
        rule = f'"{GENERATED}", or an object with real_permille, from 1 to 999'
    elif name == "excluded_abilities":
        good = isinstance(value, list) and all(isinstance(one, str) and one for one in value)
        rule = "a list of names"
    elif name == "open":
        good = isinstance(value, list) and all(
            isinstance(one, dict) and set(one) == OPEN_KEYS for one in value
        )
        rule = f"a list of points, each with {', '.join(sorted(OPEN_KEYS))}"
    else:
        good, rule = isinstance(value, str) and value != "", "a text"
    return None if good else rule


def read(path: Path) -> dict[str, Any]:
    declared = start_run.read(path, "the declaration")
    if declared.get("format") != FORMAT or set(declared) - OPTIONAL != KEYS:
        raise Refused(f"the file is not a {FORMAT} declaration with all its fields")
    for name, value in declared.items():
        undecided = value is None and (
            name in UNDECIDED | {LAMBDA} or (name == "minibatch_size" and MINIBATCH in declared)
        )
        if not undecided and (rule := expected(name, value)) is not None:
            raise Refused(f"{name} is {rule}")
    return declared


def strength_limits(root: Path, declared: Mapping[str, Any]) -> dict[str, Any]:
    """What the watchdog's limits say of the strength check."""
    check = declared["strength_check"]
    if check == "off":
        return {}
    teams = start_run.strength_teams(root, declared)
    if check["every"] > declared["generations"]:
        raise Refused("strength_check: every is above generations, so it would never be played")
    if check["games"] % 2 or check["games"] > teams["usable_teams_min"]:
        raise Refused(
            f"strength_check: games is an even number up to {teams['usable_teams_min']}, for a pair of teams plays two"
        )
    if check["stop_below_ppm"] >= EVERY_POINT:
        raise Refused("strength_check: stop_below_ppm is below 1000000, which is every point")
    if teams["excluded_abilities"] != declared["excluded_abilities"]:
        raise Refused("strength_check: its teams leave out other abilities than the run")
    if teams["training"]["dataset_hash"] != native_profile.DATASET_HASH:
        raise Refused("strength_check: its teams were kept apart from another training dataset")
    return {
        "plateau_every": check["every"],
        "plateau_games": check["games"],
        "plateau_score_ppm": check["stop_below_ppm"],
        "plateau_results": check["in_a_row"],
        "plateau_teams_hash": teams["sets"][0]["dataset_hash"],
    }


def by_experiment(
    declared: Mapping[str, Any], experiment_file: Path | None, matches: Sequence[Path]
) -> tuple[str, dict[str, Any]]:
    """The run's arm, and for the record what decided it when the declaration leaves it to the experiment."""
    if declared["arm"] != BY_EXPERIMENT:
        if experiment_file is not None or matches:
            raise Refused(
                "the declaration names the arm: --experiment and --match are for one that does not"
            )
        return str(declared["arm"]), {}
    if experiment_file is None:
        raise Refused(
            "the experiment decides the arm: give its --experiment and a --match for every match"
        )
    made = start_run.read(experiment_file, "--experiment")
    results = [start_run.read(path, "--match") for path in matches]
    arm = experiment.chosen_arm(made, results)
    hashes = {
        "declaration_hash": sha256_hex(jcs(made)),
        "match_sha256": sorted(sha256_hex(path.read_bytes()) for path in matches),
    }
    return arm, {"arm": arm, "experiment": hashes}


def _hash(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def real_teams(declared: Mapping[str, Any], file: Path | None) -> dict[str, Any]:
    """What a run on real teams has more in its config: which snapshots, and each one's share of the seats."""
    if declared["teams"] == GENERATED:
        if file is not None:
            raise Refused("--real-teams is for a declaration whose teams has a real_permille")
        return {}
    if file is None:
        raise Refused("the run plays with real teams: give --real-teams FILE")
    named = start_run.read(file, "--real-teams")
    own, public = named.get("own"), named.get("public")
    if (
        set(named) != {"format", "own", "public"}
        or named["format"] != REAL_TEAMS_FORMAT
        or not isinstance(own, dict)
        or not isinstance(public, dict)
        or set(own) != {"snapshot_hash", "pool_commitment", "training_teams"}
        or set(public) - {"source_weights"} != {"snapshot_hash"}
        or not all(map(_hash, (own["snapshot_hash"], own["pool_commitment"])))
        or not _hash(public["snapshot_hash"])
        or type(own["training_teams"]) is not int
        or own["training_teams"] < 1
    ):
        raise Refused(
            f"--real-teams is no {REAL_TEAMS_FORMAT} file that names both the owner's snapshot and a public one"
        )
    share = min(OWN_PERMILLE, own["training_teams"] * OWN_TEAM_PPM // PERMILLE)
    rest = declared["teams"]["real_permille"] - share
    if share < 1 or rest < 1:
        raise Refused("real_permille has no room for both the owner's teams and public ones")
    return {
        "lineage_id": "private-main",
        "private_pool": {
            "data_class": "private",
            "snapshot_hash": own["snapshot_hash"],
            "pool_commitment": own["pool_commitment"],
            "share_permille": share,
        },
        "public_teams": {"path": PUBLIC_TEAMS, **public, "share_permille": rest},
    }


def start_from(declared: Mapping[str, Any], file: Path | None) -> dict[str, Any]:
    """What a run that starts from a stored round has more in its config: the block that names every hash of it."""
    named = declared.get(START)
    if named is None:
        if file is not None:
            raise Refused("--start-point is for a declaration with a start")
        return {}
    if named["run_key"] == declared["run_key"]:
        raise Refused("run_key is the earlier run's: the new run needs its own")
    if file is None:
        raise Refused("the run starts from a stored round: give --start-point FILE")
    block = start_run.read(file, "--start-point").get("start_from")
    if not isinstance(block, dict) or any(block.get(name) != named[name] for name in START_KEYS):
        raise Refused("--start-point is not of the run, the round and the optimiser declared")
    return {"start_from": block}


def run_config(root: Path, declared: Mapping[str, Any]) -> dict[str, Any]:
    """The run as the sheet experiment would play it, under its own name; the source hashes are placeholders still."""
    arm = declared["arm"]
    if arm not in experiment.ARMS:
        raise Refused(f"arm is one of {', '.join(experiment.ARMS)}")
    if not 0 <= declared["open_only_generations"] < declared["generations"]:
        raise Refused("open_only_generations is below generations")
    template = start_run.read(root / declared["template"], "the template")
    template["ppo"] |= learning_rate_pilot.rate(root, declared["learning_rate"])
    if LAMBDA in declared:
        template["ppo"][LAMBDA] = declared[LAMBDA]
    if MINIBATCH in declared:
        template["ppo"]["minibatch_size"] = declared["minibatch_size"]
    config = experiment.run_config(
        template,
        arm,
        "a",
        declared["seed"],
        games=declared["games"],
        engines=trial.engines(root, declared["ledger"]),
        open_only=declared["open_only_generations"],
    )
    key = declared["run_key"]
    config["seeds"]["run_key"] = key
    config["team_dataset"]["path"] = f".tmp/inputs/{key}/dataset"
    if not declared["experiment_arm"]:
        del config["experiment_arm"]
    rows = config["model"]["encoder"]["options"]["candidate_features"]["feature_set"]
    if rows != declared["feature_sets"][arm]:
        raise Refused("the declared feature set is not the experiment's")
    if config["ppo"]["minibatch_size"] != declared["minibatch_size"]:
        raise Refused("the declared minibatch is not the template's")
    if config["generation"]["excluded_abilities"] != declared["excluded_abilities"]:
        raise Refused("the declared abilities left out are not the template's")
    sheets = config.get("sheet_regimes", {"closed_share_ppm": declared["closed_share_ppm"]})
    if sheets["closed_share_ppm"] != declared["closed_share_ppm"]:
        raise Refused("the declared closed share is not the template's")
    return config


def write(
    root: Path,
    file: Path,
    *,
    experiment_file: Path | None = None,
    matches: Sequence[Path] = (),
    real_teams_file: Path | None = None,
    start_point_file: Path | None = None,
    node: str = "node",
    run: Callable[..., str] | None = None,
) -> Path:
    """Write the run config, its limits and the record of both hashes; where the config is."""
    out = root / FILES
    declared = read(file)
    if names := start_run.still_open(declared):
        raise Refused(f"still open: {', '.join(names)}")
    if out.exists():
        raise Refused(
            f"{FILES} exists already: move it away first, a run may have used what is in it"
        )
    wanted = {name: declared[name] for name in VERSIONS}
    if (found := experiment.versions(root, declared["format_id"])) != wanted:
        raise Refused(f"the run is declared with {wanted}, this checkout has {found}")
    pilot = start_run.read(root / learning_rate_pilot.DECLARATION, "the pilot's declaration")
    key = declared["run_key"]
    try:
        arm, chosen = by_experiment(declared, experiment_file, matches)
        real = real_teams(declared, real_teams_file)
        start = start_from(declared, start_point_file)
        config = run_config(root, declared | {"arm": arm}) | real | start
        limits = experiment.limits(
            key,
            declared["seconds_per_generation"],
            declared["generations"],
            pilot["stops"]["alarms_in_a_row"],
        ) | strength_limits(root, declared)
        if real:
            # No bucket takes such a run, so nothing ever confirms a generation: it goes home by the owner's own command.
            limits |= {"real_teams": True, "max_unpushed_generations": declared["generations"] + 1}
    except REFUSALS as exc:
        raise Refused(str(exc)) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(prefix=f"{out.name}.", dir=out.parent))
    try:
        path = made / f"{key}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        trial.fill_sources(root, path, node, run or native_profile.shell)
        try:
            made_hash = read_run_config(json.loads(path.read_text(encoding="utf-8"))).hash
        except RunConfigError as exc:
            raise Refused(f"the declaration gives not a valid run config: {exc}") from None
        record = {
            "declaration_hash": sha256_hex(jcs(declared)),
            "run_config_hash": made_hash,
            "limits_hash": sha256_hex(jcs(limits)),
            **chosen,
        }
        for name, value in (("limits", limits), ("record", record)):
            text = json.dumps(value, indent=1) + "\n"
            (made / f"{name}-{key}.json").write_text(text, encoding="utf-8")
        made.rename(out)
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return out / f"{key}.json"


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.production_run", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    told = commands.add_parser("open", help="what is not decided yet, and what it waits for")
    make = commands.add_parser("write", help="the run config and the watchdog's limits")
    for command in (told, make):
        command.add_argument("declaration", type=Path)
    make.add_argument(
        "--experiment",
        type=Path,
        help="the sheet experiment's declaration, when it decides the arm",
    )
    make.add_argument(
        "--match", type=Path, action="append", default=[], help="a result of each of its matches"
    )
    make.add_argument(
        "--real-teams", type=Path, help="the snapshots of a run with real teams, by their hashes"
    )
    make.add_argument(
        "--start-point",
        type=Path,
        help="what `python -m areneon_ml.loop start-point` printed, for a run with a start",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "write":
            asked_of = {
                "experiment_file": args.experiment,
                "matches": args.match,
                "real_teams_file": args.real_teams,
                "start_point_file": args.start_point,
            }
            print(write(root, args.declaration, **asked_of))
            return 0
        declared = read(args.declaration)
    except (Refused, start_run.Refused) as exc:
        print(f"production-run: refused: {exc}", file=sys.stderr)
        return 1
    asked = {one["name"]: one for one in declared["open"]}
    names = start_run.still_open(declared)
    for name in names:
        one = asked.get(name, {"waits_for": "owner", "question": "The declaration does not say."})
        print(f"{name} (waits for the {one['waits_for']}): {one['question']}")
    if not names:
        print("nothing is open")
    return 1 if names else 0


if __name__ == "__main__":
    raise SystemExit(main())
