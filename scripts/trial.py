"""The files and the answer of the trial before a paid experiment (docs/rented-run.md, "The trial").

  .venv/bin/python -m scripts.trial prepare --learning-rate steady
  .venv/bin/python -m scripts.trial start trial-sheet
  .venv/bin/python -m scripts.trial result

`prepare` runs on a machine `scripts/setup-run-host.sh` has set up. It downloads the public synthetic training teams and
writes, under `.tmp/trial/`, a run config and a limits file for each of two short runs: `trial-sheet` reads the
opponent's sheet and plays open and closed games from its first generation on, `trial-control` plays closed games only.
Nothing but `.tmp/` is written, and no credential is read.

`start` becomes the watchdog of one of the two runs, through `scripts/start_run.py`, with the trial's fixed settings.

`result` reads what the two runs recorded of their second generation and says what the experiment would cost in each size,
with one seed (a run of either kind) and what a second seed adds.
With `--money`, the most it may cost, it also says for each size whether one seed fits, and whether two do. Exit code 0: the costs are there, and
with `--money` at least one size fits; 1: none fits, or a run has no second generation; 2: a wrong command.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import read_backend_admission_lines_hashed

from scripts import learning_rate_pilot, native_profile, run_host, start_run

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = "config/training/colab-speed-test-inputs.json"
FILES = ".tmp/trial"
SHEET, CONTROL = "trial-sheet", "trial-control"
#: The damage rows each run reads. The sheet's set is the control's, but for open games.
ROWS = {SHEET: "probe-damage-sheet/1", CONTROL: "probe-damage/4"}
PLACEHOLDER = "0" * 64
#: The first generation also carries the start, so the second is the one that is timed.
TIMED = 2
#: The most moves one Pokemon can show: four of a disguised one, four of the one it looks like, and Struggle.
MAX_MOVES = 9
#: The settings file of the native engine, and the learner's micro-batch on a card with 24 GB or more.
NATIVE_PLAY, MICRO_BATCH = "colab-l4-v3", 256
#: USD an hour of the machine the trial is planned for, read on 2026-12-23.
PRICE = 0.53
#: The sizes that are open: games of a generation, generations of each run.
SIZES = ((768, 40), (2304, 40), (768, 120))


class Refused(Exception):
    """What keeps the trial from being prepared or judged; the message states the rule."""


def scaled(template: Mapping[str, Any], games: int) -> dict[str, Any]:
    """The template's generation at another size, with the same share for every opponent."""
    generation: dict[str, Any] = json.loads(json.dumps(template["generation"]))
    parts = [generation, *generation["baseline_games"]]
    total = sum(part["games"] for part in parts)
    # Every team pair is played from both seats, so each part is an even number.
    step = 2 * total // math.gcd(*(part["games"] for part in parts))
    if games < 1 or games % step:
        raise Refused(f"--games is a multiple of {step}")
    for part in parts:
        part["games"] = part["games"] * games // total
    return generation


def backends(root: Path, rows: bool) -> list[dict[str, Any]]:
    """The `generation.backends` of a run on the installed native engine."""
    installed = json.loads((root / run_host.STATE / run_host.INSTALLED).read_text(encoding="utf-8"))
    native = installed["native"]
    if native is None:
        raise Refused("this machine was set up without the native engine")
    return engines(root, native["ledger_hash"][:12], rows=rows)


def engines(root: Path, admission12: str, *, rows: bool = True) -> list[dict[str, Any]]:
    """The `generation.backends` of a run on a committed battle ledger, and on its probe ledger for the damage rows."""
    form = native_profile.ledger_form(root, admission12)
    with form.open(encoding="utf-8") as lines:
        header = json.loads(lines.readline())["header"]
    engine = {name: header["backend"][name] for name in ("backend_format", "backend_commit")}
    found = [
        {
            "kind": "battle-native",
            **engine,
            "admission_hash": header["admission_hash"],
            "routing_format": 2,
            "tier": header["tier"],
        }
    ]
    if rows:
        path = run_host.check_probe_ledger(root, form, header)
        ledger, digest = read_backend_admission_lines_hashed(
            path.read_text(encoding="utf-8"), header["showdown_commit"]
        )
        probe = {name: ledger["backend"][name] for name in engine}
        found.append({"kind": "probe-native", **probe, "admission_hash": digest})
    return found


def run_config(
    template: Mapping[str, Any],
    run_key: str,
    games: int,
    engines: list[dict[str, Any]],
    *,
    rows: bool,
) -> dict[str, Any]:
    """One of the two runs; the source hashes are placeholders still."""
    config: dict[str, Any] = json.loads(json.dumps(template))
    config["seeds"]["run_key"] = run_key
    config["generation"] = scaled(template, games) | {"backends": engines}
    dataset = f"{FILES}/train-md-v1"
    config["team_dataset"] = {"path": dataset, "dataset_hash": native_profile.DATASET_HASH}
    config["model"]["encoder"]["max_moves"] = MAX_MOVES
    options = config["model"]["encoder"]["options"]
    if run_key == CONTROL:
        del options["opponent_sheet"], config["sheet_regimes"]
    else:
        # Closed games from the first generation on: the real runs play them later, and they cost more.
        config["sheet_regimes"]["open_only_generations"] = 0
    if rows:
        options["candidate_features"] = {
            "feature_set": ROWS[run_key],
            "feature_set_hash": PLACEHOLDER,
        }
    return config


def limits(run_key: str, hours: int) -> dict[str, Any]:
    """The trial's own limits: the hours count, and what needs a long run or a bucket is off."""
    return {
        "format": "run-limits/1",
        "run_key": run_key,
        "max_hours": hours,
        "max_generations": TIMED,
        "calibration_generation": TIMED,
        "calibration_seconds": hours * 3600,
        "calibration_permille": 1000,
        "clip_ppm": 1_000_000,
        "kl_ppm": 1_000_000,
        "forfeit_ppm": 20_000,
        "collapse_generations": [TIMED],
        "disk_used_permille": 900,
        "max_unpushed_generations": TIMED + 1,
        "plateau_every": TIMED + 1,
        "plateau_games": 2,
        "plateau_score_ppm": 1,
        "plateau_results": 1,
    }


def with_sources(root: Path, path: Path, run: Callable[..., str]) -> None:
    """Fill in the hashes that move with the checkout's code."""
    installed = json.loads((root / run_host.STATE / run_host.INSTALLED).read_text(encoding="utf-8"))
    fill_sources(root, path, f"{installed['node_bin']}/node", run)


def fill_sources(root: Path, path: Path, node: str, run: Callable[..., str]) -> None:
    script = "packages/team-dataset/scripts/run-config-sources.ts"
    path.write_text(run([node, script, "--config", str(path)], cwd=str(root)), encoding="utf-8")


def prepare(
    root: Path,
    games: int,
    hours: int,
    *,
    learning_rate: str,
    rows: bool = True,
    fetch: Callable[[Path, str], Path] = native_profile.fetch_dataset,
    run: Callable[..., str] = native_profile.shell,
) -> list[Path]:
    template = json.loads((root / TEMPLATE).read_text(encoding="utf-8"))
    template["ppo"] |= learning_rate_pilot.rate(root, learning_rate)
    found = backends(root, rows)
    configs = {key: run_config(template, key, games, found, rows=rows) for key in ROWS}
    out = root / FILES
    fetch(out, "piglor/areneon")
    for key, config in configs.items():
        path = out / f"{key}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with_sources(root, path, run)
        (out / f"limits-{key}.json").write_text(json.dumps(limits(key, hours), indent=1) + "\n")
    return [out / f"{key}.json" for key in configs]


def start_words(key: str, micro_batch: int = MICRO_BATCH) -> list[str]:
    """`scripts.start_run`'s options for one of the two runs, from the checkout."""
    options = {
        "--config": f"{FILES}/{key}.json",
        "--native-play": NATIVE_PLAY,
        "--limits": f"{FILES}/limits-{key}.json",
        "--run-dir": f".tmp/runs/{key}",
        "--generations": str(TIMED),
        "--learner-micro-batch": str(micro_batch),
    }
    return [word for pair in options.items() for word in pair] + ["--profile"]


def second_generation(run_dir: Path) -> dict[str, Any]:
    name = f"g{TIMED:06d}.json"
    try:
        metrics = json.loads((run_dir / "metrics" / name).read_text(encoding="utf-8"))
        native = json.loads((run_dir / "native" / name).read_text(encoding="utf-8"))
        plan = json.loads((run_dir / "run-config.json").read_text(encoding="utf-8"))["generation"]
    except (OSError, ValueError):
        raise Refused(f"{run_dir.name} has no record of its second generation") from None
    return {
        "seconds": sum(metrics["phase_ms"].values()) // 1000,
        "phase_seconds": {k: v // 1000 for k, v in metrics["phase_ms"].items()},
        # As planned: the metrics count only the games that were learned from.
        "games": sum(part["games"] for part in (plan, *plan["baseline_games"])),
        "routed_games": native["routed_games"],
    }


def learned_at(root: Path, runs: Path) -> str:
    """The name of the learning rate both runs learned at."""
    variants = json.loads((root / learning_rate_pilot.DECLARATION).read_text(encoding="utf-8"))[
        "variants"
    ]
    settings = {setting for variant in variants.values() for setting in variant}
    found = set()
    for key in ROWS:
        ppo = json.loads((runs / key / "run-config.json").read_text(encoding="utf-8"))["ppo"]
        used = {setting: ppo[setting] for setting in settings if setting in ppo}
        found |= {name for name, variant in variants.items() if variant == used} or {None}
    if len(found) != 1 or None in found:
        raise Refused("the two runs did not learn at one of the pilot's learning rates")
    return str(found.pop())


def size(text: str) -> tuple[int, int]:
    """`768x120`: games of a generation, and generations of each run."""
    try:
        games, generations = (int(part) for part in text.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("GAMESxGENERATIONS, as 768x120") from None
    if min(games, generations) < 1:
        raise argparse.ArgumentTypeError("whole numbers above 0")
    return games, generations


def result(
    root: Path,
    runs: Path,
    *,
    price: float,
    sizes: Sequence[tuple[int, int]],
    extra_hours: float,
    money: float | None = None,
) -> dict[str, Any]:
    """What the experiment would cost in each size, at the speed the trial had on this machine."""
    timed = {key: second_generation(runs / key) for key in ROWS}
    rate = learned_at(root, runs)
    found: list[dict[str, Any]] = []
    for games, generations in sizes:
        seconds = sum(run["seconds"] * games / run["games"] for run in timed.values())
        hours = generations * seconds / 3600  # one seed: a run of either kind
        cost = (hours + extra_hours) * price
        found.append(
            {
                "size": f"{games}x{generations}",
                # The trial played another number of games: its time in proportion, a guess.
                "estimated": any(run["games"] != games for run in timed.values()),
                "hours_of_the_runs": round(hours, 1),
                "cost": round(cost, 2),
                "second_seed_adds": round(hours * price, 2),
            }
            | (
                {}
                if money is None
                else {
                    "verdict": "go" if cost <= money else "stop",
                    "verdict_with_two_seeds": "go" if cost + hours * price <= money else "stop",
                }
            )
        )
    limit = {} if money is None else {"money": money}
    return {
        "learning_rate": rate,
        "runs": timed,
        "price": price,
        "hours_on_top": extra_hours,
        **limit,
        "sizes": found,
    }


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("a whole number above 0")
    return value


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("a number above 0")
    return value


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.trial", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("prepare", help="write the two runs' files")
    first.add_argument("--games", type=_count, default=run_host.TRIAL_GAMES, help="of a generation")
    first.add_argument("--hours", type=_count, default=1, help="the most one run may take")
    first.add_argument(
        "--learning-rate", required=True, help="the winner of the learning-rate pilot, by its name"
    )
    first.add_argument("--without-damage-rows", action="store_true")
    begin = commands.add_parser("start", help="become the watchdog of one of the two runs")
    begin.add_argument("run", choices=tuple(ROWS))
    begin.add_argument("--learner-micro-batch", type=_count, default=MICRO_BATCH)
    last = commands.add_parser("result", help="what the experiment would cost")
    last.add_argument("--price", type=_positive, default=PRICE, help="of the machine, an hour")
    last.add_argument("--money", type=_positive, help="the most it may cost; without it no verdict")
    last.add_argument(
        "--size", type=size, action="append", help="GAMESxGENERATIONS in place of the three"
    )
    last.add_argument("--extra-hours", type=_positive, default=12, help="set-up, matches, campaign")
    last.add_argument("--runs", type=Path, default=Path(".tmp/runs"))
    args = parser.parse_args(argv)
    if args.command == "start":
        os.chdir(root)
        return start_run.main(start_words(args.run, args.learner_micro_batch), root=root)
    try:
        if args.command == "prepare":
            paths = prepare(
                root,
                args.games,
                args.hours,
                learning_rate=args.learning_rate,
                rows=not args.without_damage_rows,
            )
            for path in paths:
                print(path.relative_to(root))
            return 0
        found = result(
            root,
            root / args.runs,
            price=args.price,
            money=args.money,
            sizes=args.size or SIZES,
            extra_hours=args.extra_hours,
        )
    except (Refused, run_host.Refused, native_profile.Refused) as exc:
        print(f"trial: refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(found, indent=1))
    verdicts = [one.get("verdict", "go") for one in found["sizes"]]
    return 0 if "go" in verdicts else 1


if __name__ == "__main__":
    raise SystemExit(main())
