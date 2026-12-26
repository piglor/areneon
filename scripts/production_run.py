"""The production run's config, from a declaration in which nothing is open any more.

  .venv/bin/python -m scripts.production_run open config/production/FILE.json
  .venv/bin/python -m scripts.production_run write config/production/FILE.json

A declaration (`config/production/`) says what of the production run is decided. What is not decided yet is `null` there or
stands under `open`, with what it waits for: the sheet experiment (E1), the engine pin, a trial on the machine, or the owner.
`open` prints that list; its exit code is 1 while there is one.

`write` makes the run config and the watchdog's limits in `.tmp/production/`, and refuses while anything is open. Everything
the declaration does not name is as in the sheet experiment (`scripts/sheet_experiment.py`): the network, the encoder's
inputs, the opponents, and a collapse check after every generation. It writes over nothing.

A decision is filled in in the declaration until the first game. After that the file stays as it is: a new version is a new file with another
`run_key`.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_ml.learner.config import RunConfigError, read_run_config

from scripts import learning_rate_pilot, native_profile, run_host, start_run, trial
from scripts import sheet_experiment as experiment

ROOT = Path(__file__).resolve().parent.parent
FOLDER = start_run.PRODUCTION
FORMAT = start_run.PRODUCTION_FORMAT
FILES = ".tmp/production"
VERSIONS = ("encoder_format", "engine_data")
KEYS = {
    *("format", "format_id", "run_key", "template", "learning_rate", "minibatch_size"),
    *("feature_sets", "closed_share_ppm", *VERSIONS, "arm", "ledger", "experiment_arm", "games"),
    *("generations", "open_only_generations", "seed", "seconds_per_generation", "open"),
}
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


def read(path: Path) -> dict[str, Any]:
    declared = start_run.read(path, "the declaration")
    if declared.get("format") != FORMAT or set(declared) != KEYS:
        raise Refused(f"the file is not a {FORMAT} declaration with all its fields")
    return declared


def run_config(root: Path, declared: Mapping[str, Any]) -> dict[str, Any]:
    """The run as the sheet experiment would play it, under its own name; the source hashes are placeholders still."""
    arm = declared["arm"]
    if arm not in experiment.ARMS:
        raise Refused(f"arm is one of {', '.join(experiment.ARMS)}")
    if not 0 <= declared["open_only_generations"] < declared["generations"]:
        raise Refused("open_only_generations is below generations")
    template = start_run.read(root / declared["template"], "the template")
    template["ppo"] |= learning_rate_pilot.rate(root, declared["learning_rate"])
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
    sheets = config.get("sheet_regimes", {"closed_share_ppm": declared["closed_share_ppm"]})
    if sheets["closed_share_ppm"] != declared["closed_share_ppm"]:
        raise Refused("the declared closed share is not the template's")
    return config


def write(
    root: Path,
    file: Path,
    out: Path,
    *,
    node: str = "node",
    run: Callable[..., str] | None = None,
) -> Path:
    """Write the run config and its limits; where the config is."""
    declared = read(file)
    if names := start_run.still_open(declared):
        raise Refused(f"still open: {', '.join(names)}")
    if out.exists():
        raise Refused("--out exists already: a config that a run may have used is not replaced")
    wanted = {name: declared[name] for name in VERSIONS}
    if (found := experiment.versions(root, declared["format_id"])) != wanted:
        raise Refused(f"the run is declared with {wanted}, this checkout has {found}")
    pilot = start_run.read(root / learning_rate_pilot.DECLARATION, "the pilot's declaration")
    key = declared["run_key"]
    try:
        config = run_config(root, declared)
        limits = experiment.limits(
            key,
            declared["seconds_per_generation"],
            declared["generations"],
            pilot["stops"]["alarms_in_a_row"],
        )
    except REFUSALS as exc:
        raise Refused(str(exc)) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(prefix=f"{out.name}.", dir=out.parent))
    try:
        path = made / f"{key}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        trial.fill_sources(root, path, node, run or native_profile.shell)
        try:
            read_run_config(json.loads(path.read_text(encoding="utf-8")))
        except RunConfigError as exc:
            raise Refused(f"the declaration gives not a valid run config: {exc}") from None
        text = json.dumps(limits, indent=1) + "\n"
        (made / f"limits-{key}.json").write_text(text, encoding="utf-8")
        made.rename(out)
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return out / f"{key}.json"


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.production_run", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    told = commands.add_parser("open", help="what is not decided yet, and what it waits for")
    make = commands.add_parser("write", help="the run config and the watchdog's limits")
    make.add_argument("--out", type=Path, default=Path(FILES))
    for command in (told, make):
        command.add_argument("declaration", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "write":
            print(write(root, args.declaration, root / args.out))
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
