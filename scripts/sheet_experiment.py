"""The four run configs of the sheet experiment: does a policy that reads the opponent's sheet play closed games better?

  .venv/bin/python -m scripts.sheet_experiment --ledger HEX12 --games 2304 --generations 40 --seeds A B

Two arms with two seeds each, all from fresh networks on the public synthetic training teams. The sheet arm reads the
opponent's sheet, plays open sheets only at first and then half its games closed. The control arm has no sheet input and
plays closed games only. Everything else is the same in both. `--games` counts the baselines' games too. A seed N gives
the initial weights N (Preview) and N + 1 (Battle) and the learner's shuffles N + 2.

It writes, under `.tmp/sheet-experiment/`, one file for each run and `declaration.json`: the config hashes, the engine and
the evaluation teams of each pair of runs, to be recorded before the first game. It needs a checkout at the commit the
runs play at, with its TypeScript packages and Showdown built, and Node in `PATH`. It writes over nothing: another choice
needs another `--out`. Exit code 1: refused.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_ml.learner.config import read_run_config
from areneon_ml.model.encoder import ENCODER_FORMAT

from scripts import native_profile, run_host, start_run, trial

ROOT = Path(__file__).resolve().parent.parent
FILES = ".tmp/sheet-experiment"
TEAMS = "config/evaluation/sheet-policy-teams.json"
DECLARATION = "declaration.json"
#: Each arm, and the trial's run with the same inputs.
ARMS = {"sheet": trial.SHEET, "control": trial.CONTROL}
SEEDS = ("a", "b")
SEEDED = ("init_preview", "init_battle", "learner")
#: The sheet arm's first generations, in which it learns to use a sheet that is true.
OPEN_ONLY = 10
#: What the experiment is declared with: the encoder's format and the version of the engine-data table.
VERSIONS = {"encoder_format": 3, "engine_data": 2}


class Refused(Exception):
    """What keeps the configs from being written; the message states the rule."""


def versions(root: Path, format_id: str) -> dict[str, int]:
    """What this checkout would play with."""
    number = start_run.engine_data(root, format_id).stem.removeprefix("engine-data").lstrip("-")
    return {"encoder_format": ENCODER_FORMAT, "engine_data": int(number or 1)}


def run_key(arm: str, seed: str) -> str:
    return f"sheet-experiment-{arm}-{seed}"


def run_config(
    template: Mapping[str, Any],
    arm: str,
    seed: str,
    number: int,
    *,
    games: int,
    engines: list[dict[str, Any]],
) -> dict[str, Any]:
    """One run; the source hashes are placeholders still."""
    config = trial.run_config(template, ARMS[arm], games, engines, rows=True)
    key = run_key(arm, seed)
    config["seeds"] = {"run_key": key} | {name: number + i for i, name in enumerate(SEEDED)}
    config["team_dataset"]["path"] = f".tmp/inputs/{key}/dataset"
    if "sheet_regimes" in config:
        config["sheet_regimes"]["open_only_generations"] = OPEN_ONLY
    return config


def write(
    root: Path,
    out: Path,
    *,
    ledger: str,
    games: int,
    generations: int,
    seeds: Sequence[int],
    node: str = "node",
    run: Callable[..., str] = native_profile.shell,
) -> dict[str, Any]:
    """Write the four configs; the declaration."""
    template = json.loads((root / trial.TEMPLATE).read_text(encoding="utf-8"))
    teams = json.loads((root / TEAMS).read_text(encoding="utf-8"))
    if generations <= OPEN_ONLY:
        raise Refused(f"--generations is above the {OPEN_ONLY} that play open sheets only")
    if abs(seeds[0] - seeds[1]) < len(SEEDED):
        raise Refused(f"the two seeds are at least {len(SEEDED)} apart: each gives that many")
    if (found := versions(root, template["format_id"])) != VERSIONS:
        raise Refused(f"the experiment is declared with {VERSIONS}, this checkout has {found}")
    if teams["training"]["dataset_hash"] != native_profile.DATASET_HASH:
        raise Refused("the evaluation teams were kept apart from another training dataset")
    if out.exists():
        raise Refused("--out exists already: a config that a run may have used is not replaced")
    engines = trial.engines(root, ledger)
    numbers = dict(zip(SEEDS, seeds, strict=True))
    configs = {
        run_key(arm, seed): run_config(template, arm, seed, number, games=games, engines=engines)
        for seed, number in numbers.items()
        for arm in ARMS
    }
    out.mkdir(parents=True)
    hashes = {}
    for key, config in configs.items():
        path = out / f"{key}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        trial.fill_sources(root, path, node, run)
        hashes[key] = read_run_config(json.loads(path.read_text(encoding="utf-8"))).hash
    declaration = {
        "run_config_hashes": hashes,
        "games": games,
        "generations": generations,
        **found,
        "training_dataset_hash": native_profile.DATASET_HASH,
        "backends": engines,
        "matches": [
            {
                "sheet": run_key("sheet", seed),
                "control": run_key("control", seed),
                "generation": generations,
                "dataset_id": one["dataset_id"],
                "dataset_hash": one["dataset_hash"],
            }
            for seed, one in zip(SEEDS, teams["sets"], strict=True)
        ],
    }
    (out / DECLARATION).write_text(json.dumps(declaration, indent=1) + "\n", encoding="utf-8")
    return declaration


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.sheet_experiment", allow_abbrev=False)
    parser.add_argument("--ledger", required=True, help="12 digits of the battle ledger's hash")
    parser.add_argument("--games", type=int, required=True, help="of a generation, baselines too")
    parser.add_argument("--generations", type=int, required=True, help="of every run")
    parser.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("A", "B"))
    parser.add_argument("--out", type=Path, default=Path(FILES))
    args = parser.parse_args(argv)
    try:
        declaration = write(
            root,
            root / args.out,
            ledger=args.ledger,
            games=args.games,
            generations=args.generations,
            seeds=args.seeds,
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
