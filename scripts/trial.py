"""The files and the answer of the trial before a paid experiment (docs/rented-run.md, "The trial").

  .venv/bin/python -m scripts.trial prepare --learning-rate steady
  .venv/bin/python -m scripts.trial memory
  .venv/bin/python -m scripts.trial start trial-sheet
  .venv/bin/python -m scripts.trial result

`prepare` runs on a machine `scripts/setup-run-host.sh` has set up. It downloads the public synthetic training teams and
writes, under `.tmp/trial/`, a run config and a limits file for each of four short runs: `trial-sheet` reads the
opponent's sheet and plays open and closed games from its first generation on, `trial-control` plays closed games only,
and `trial-sheet-small` and `trial-control-small` are the same two with fewer games. A part of a generation's time does
not depend on the number of games, so one size alone would make a smaller one look too cheap.
Nothing but `.tmp/` is written, and no credential is read.

`memory` plays and trains one generation of a run to throw away, with `scripts/learner_memory_check.py`, and says whether the
learner has room beside the inference service with those settings. Exit code 0: it has; 1: it has not, or there is no answer.

`start` becomes the watchdog of one of the runs, through `scripts/start_run.py`, with the settings that `prepare` kept.

`result` reads what the runs recorded of their second generation and says what the experiment would cost in each size,
with one seed (a run of either kind) and what a second seed adds. The first five generations of a run have the full audit and are
slower. A run that went on to generation 7 also has the later speed: the slower of generations 6 and 7. In its own size every
generation after the fifth is then counted with that. Without it all count as the second. The experiment's speed stop is always set from the second.
With `--money`, the most it may cost, it also says for each size whether one seed fits, and whether two do. Exit code 0: the costs are there, and
with `--money` at least one size fits; 1: none fits, or a run has no second generation; 2: a wrong command.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import read_backend_admission_lines_hashed
from areneon_ml.loop.audit_schedule import FULL_GENERATIONS

from scripts import (
    learning_rate_pilot,
    native_profile,
    run_budget,
    run_host,
    run_status,
    start_run,
    start_settings,
)

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = "config/training/colab-speed-test-inputs.json"
FILES = ".tmp/trial"
SHEET, CONTROL = "trial-sheet", "trial-control"
#: The damage rows each run reads. The sheet's set is the control's, but for open games.
ROWS = {SHEET: "probe-damage-sheet/1", CONTROL: "probe-damage/4"}
#: The runs of either kind, the large one first, and the games of a generation in each.
KINDS = {kind: (kind, f"{kind}-small") for kind in ROWS}
RUNS = tuple(kind_runs[size] for size in (0, 1) for kind_runs in KINDS.values())
GAMES = (run_host.TRIAL_GAMES, 768)
PLACEHOLDER = "0" * 64
#: The first generation also carries the start, so the second is the one that is timed.
TIMED = 2
#: The first two generations with a sampled audit, as all later ones of a run have it.
LATER = (FULL_GENERATIONS + 1, FULL_GENERATIONS + 2)
#: The most moves one Pokemon can show: four of a disguised one, four of the one it looks like, and Struggle.
MAX_MOVES = 9
#: Where `prepare` keeps the settings its runs start with; the experiment is then declared with them.
SETTINGS = "start-settings.json"
#: The memory rule of docs/training-run.md: what the inference service holds at its fullest, and what has to stay free, in MiB.
SERVICE_MIB, LEAST_LEFT_MIB = 10_288, 2048
#: `SIZES` of scripts/learner_memory_check.py, which cannot be read here: it needs torch.
MEASURED_PARTS = (64, 128, 256)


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
    """One of the runs; the source hashes are placeholders still."""
    kind = next(kind for kind, keys in KINDS.items() if run_key in keys)
    config: dict[str, Any] = json.loads(json.dumps(template))
    config["seeds"]["run_key"] = run_key
    config["generation"] = scaled(template, games) | {"backends": engines}
    dataset = f"{FILES}/train-md-v1"
    config["team_dataset"] = {"path": dataset, "dataset_hash": native_profile.DATASET_HASH}
    config["model"]["encoder"]["max_moves"] = MAX_MOVES
    options = config["model"]["encoder"]["options"]
    if kind == CONTROL:
        del options["opponent_sheet"], config["sheet_regimes"]
    else:
        # Closed games from the first generation on: the real runs play them later, and they cost more.
        config["sheet_regimes"]["open_only_generations"] = 0
    if rows:
        options["candidate_features"] = {
            "feature_set": ROWS[kind],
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
        # As in the real runs: the check of the generation before runs beside the timed one's play.
        "collapse_generations": list(range(1, TIMED + 1)),
        "collapse_alarms_in_a_row": 2,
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
    games: Sequence[int],
    hours: int,
    *,
    learning_rate: str,
    rows: bool = True,
    settings: str | Path = start_settings.L4,
    fetch: Callable[[Path, str], Path] = native_profile.fetch_dataset,
    run: Callable[..., str] = native_profile.shell,
) -> list[Path]:
    template = json.loads((root / TEMPLATE).read_text(encoding="utf-8"))
    template["ppo"] |= learning_rate_pilot.rate(root, learning_rate)
    kept = {start_settings.FIELD: start_settings.on_record(root, settings)}
    found = backends(root, rows)
    if not games[0] > games[1]:
        raise Refused("--games is the larger size, then the smaller")
    sized = {keys[i]: count for i, count in enumerate(games) for keys in KINDS.values()}
    # The small runs get half the hours: they have at most the time of the large ones.
    longest = {keys[i]: math.ceil(hours / (i + 1)) for i in (0, 1) for keys in KINDS.values()}
    configs = {
        key: run_config(template, key, count, found, rows=rows) for key, count in sized.items()
    }
    out = root / FILES
    fetch(out, "piglor/areneon")
    (out / SETTINGS).write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
    for key, config in configs.items():
        path = out / f"{key}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with_sources(root, path, run)
        (out / f"limits-{key}.json").write_text(
            json.dumps(limits(key, longest[key]), indent=1) + "\n"
        )
    return [out / f"{key}.json" for key in configs]


def settings_of(root: Path) -> dict[str, Any]:
    """What `prepare` kept for the starts of the trial's runs."""
    path = root / FILES / SETTINGS
    if not path.is_file():
        raise Refused(f"{FILES}/{SETTINGS} is not there: `scripts.trial prepare` makes it")
    kept = json.loads(path.read_text(encoding="utf-8"))
    return start_settings.check(kept.get(start_settings.FIELD), f"{FILES}/{SETTINGS}")


def start_words(key: str, settings: Mapping[str, Any]) -> list[str]:
    """`scripts.start_run`'s options for one of the runs, from the checkout."""
    options = {
        "--config": f"{FILES}/{key}.json",
        "--limits": f"{FILES}/limits-{key}.json",
        "--run-dir": f".tmp/runs/{key}",
        "--generations": str(TIMED),
    }
    fixed = [word for pair in options.items() for word in pair]
    return [*fixed, "--profile", *start_settings.words(settings)]


def started_file(root: Path, key: str) -> Path:
    """The settings a run of the trial was started with."""
    return root / FILES / f"started-{key}.json"


def same_settings(root: Path, key: str, settings: Mapping[str, Any]) -> None:
    """The times of a run are those of the settings it played with."""
    path = started_file(root, key)
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != settings:
        raise Refused(
            f"{key} was played with other settings than the prepared ones ({FILES}/{SETTINGS}): move .tmp/runs/{key}* away and play it again"
        )


def note_start(root: Path, key: str, settings: Mapping[str, Any]) -> None:
    """Write down what a run starts with; one that has begun goes on with the same."""
    if (root / ".tmp/runs" / key).exists():
        same_settings(root, key, settings)
    else:
        started_file(root, key).write_text(json.dumps(settings) + "\n", encoding="utf-8")


def part_size(root: Path, settings: Mapping[str, Any]) -> int:
    """The decisions the learner takes at once with these settings; the whole minibatch when they do not say."""
    profile = settings.get("--learner-profile")
    if profile is not None:
        return int(json.loads((root / profile).read_text(encoding="utf-8"))["micro_batch"])
    return int(settings.get("--learner-micro-batch", 256))


def memory(root: Path, settings: Mapping[str, Any]) -> tuple[bool, str]:
    """Whether the learner has room beside the inference service, measured with the start of a small run; and why."""
    if (size := part_size(root, settings)) not in MEASURED_PARTS:
        raise Refused("the memory check measures parts of 64, 128 or 256 decisions only")
    away, out = f"{FILES}/memory-check", root / FILES / "memory.json"
    shutil.rmtree(
        root / away, ignore_errors=True
    )  # with a generation in it the run would train nothing
    out.unlink(missing_ok=True)

    def check(argv: Sequence[str], env: Mapping[str, str]) -> int:
        """The start's command line without the watchdog and its limits, as a run of the memory check."""
        words = list(argv[1 + len(start_run.WATCHDOG) :])
        at = words.index("--limits")
        del words[at : at + 2]
        for option, value in (("--run-dir", away), ("--generations", "1")):
            words[words.index(option) + 1] = value
        line = [argv[0], "scripts/learner_memory_check.py", str(out), "run", *words]
        return subprocess.run(line, env=dict(env), cwd=root, check=False).returncode

    code = start_run.main(start_words(KINDS[SHEET][1], settings), root=root, start=check)
    shutil.rmtree(root / away, ignore_errors=True)
    if code != 0 or not out.is_file():
        raise Refused("the memory check did not end: its last lines say why")
    found = next(
        one for one in json.loads(out.read_text(encoding="utf-8")) if one["micro_batch"] == size
    )
    if not found["fits"]:
        return False, f"parts of {size} did not fit beside the inference service"
    left = found["total_mib"] - found["allocated_mib"] - max(found["others_mib"], SERVICE_MIB)
    return (
        left >= LEAST_LEFT_MIB,
        f"parts of {size}: {left} MiB are left at the fullest, {LEAST_LEFT_MIB} are needed",
    )


def later_seconds(run_dir: Path) -> int | None:
    """The slower of the two generations after those with the full audit; None for a run without both."""
    found: list[int] = []
    for generation in LATER:
        path = run_dir / "metrics" / f"g{generation:06d}.json"
        if not path.is_file():
            return None
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics.get("tensor_audit", {}).get("mode") != "sampled":
            return None
        found.append(sum(metrics["phase_ms"].values()) // 1000)
    return max(found)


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
        "routed_games": native["native"]["routed_games"],
        "later_seconds": later_seconds(run_dir),
    }


def learned_at(root: Path, runs: Path) -> str:
    """The name of the learning rate all runs learned at."""
    variants = json.loads((root / learning_rate_pilot.DECLARATION).read_text(encoding="utf-8"))[
        "variants"
    ]
    settings = {setting for variant in variants.values() for setting in variant}
    found = set()
    for key in RUNS:
        ppo = json.loads((runs / key / "run-config.json").read_text(encoding="utf-8"))["ppo"]
        used = {setting: ppo[setting] for setting in settings if setting in ppo}
        found |= {name for name, variant in variants.items() if variant == used} or {None}
    if len(found) != 1 or None in found:
        raise Refused("the runs did not all learn at one of the pilot's learning rates")
    return str(found.pop())


def generation_seconds(runs: Mapping[str, Any], kind: str, games: int) -> float:
    """A generation of this kind and size: measured, or on the line through the two measured sizes."""
    (few, short), (many, long) = sorted(
        (int(runs[key]["games"]), int(runs[key]["seconds"])) for key in KINDS[kind]
    )
    if few == many or few < 1 or min(short, long) < 1:
        raise Refused("the two sizes of the trial have no times to compare")
    found = short + max(0, long - short) * (games - few) / (many - few)
    # Below the smaller size never less than its share: a line may fall too fast there.
    return max(found, short * games / few) if games < few else found


def run_seconds(runs: Mapping[str, Any], kind: str, games: int, generations: int) -> float:
    """A whole run of this kind and size, without its start."""
    second = generation_seconds(runs, kind, games)
    timed = runs[KINDS[kind][0]]
    later = timed.get("later_seconds")
    if later is None or games != timed["games"]:
        return generations * second
    first = min(generations, FULL_GENERATIONS)
    return first * second + (generations - first) * int(later)


def size(text: str) -> tuple[int, int]:
    """`768x120`: games of a generation, and generations of each run."""
    try:
        games, generations = (int(part) for part in text.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("GAMESxGENERATIONS, as 768x120") from None
    if min(games, generations) < 1:
        raise argparse.ArgumentTypeError("whole numbers above 0")
    return games, generations


def cost(
    runs: Mapping[str, Any],
    games: int,
    generations: int,
    *,
    seeds: int,
    on_top: float,
    price: float,
    machine: Mapping[str, Any] | None,
) -> tuple[float, float]:
    """The hours and the USD of the whole experiment: a run of either kind for each seed, the hours on top, and what the
    trial's own machine has used, at the price of that one."""
    seed = sum(run_seconds(runs, kind, games, generations) for kind in KINDS)
    hours = seeds * seed / 3600 + on_top
    if machine is None:
        return hours, hours * price
    used = float(machine["hours"])
    return hours + used, hours * price + used * float(machine["price"])


def result(
    root: Path,
    runs: Path,
    *,
    price: float,
    trial_price: float,
    sizes: Sequence[tuple[int, int]],
    extra_hours: float,
    seeds: int,
    money: float,
    limits: run_budget.Budget,
) -> dict[str, Any]:
    """What the experiment would cost in each size, at the speed the trial had on this machine."""
    settings = settings_of(root)
    timed = {key: second_generation(runs / key) for key in RUNS}
    for key in RUNS:
        same_settings(root, key, settings)
    rate = learned_at(root, runs)
    here = run_status.machine(root, run_status.boot_time())
    machine: dict[str, Any] | None = None
    if here is not None:
        hours = round((time.time() - here.since) / 3600, 2)
        machine = {"id": here.id, "hours": hours, "price": trial_price}
    given: dict[str, Any] = {"seeds": seeds, "on_top": extra_hours, "price": price}
    found: list[dict[str, Any]] = []
    for games, generations in sizes:
        hours, usd = cost(timed, games, generations, **given, machine=machine)
        found.append(
            {
                "size": f"{games}x{generations}",
                # The trial did not play this number of games: calculated from the two it played.
                "estimated": all(run["games"] != games for run in timed.values()),
                "hours": round(hours, 1),
                "cost": round(usd, 2),
                "verdict": "go" if usd <= money and hours <= limits.hours else "stop",
            }
        )
    return {
        "learning_rate": rate,
        start_settings.FIELD: settings,
        "runs": timed,
        "price": price,
        "hours_on_top": extra_hours,
        "seeds": seeds,
        # By which limits it was judged. They are private, and this result is not.
        "limits_hash": limits.hash,
        # Whether another sum was given in place of the one in the limits.
        "own_money": money != limits.ask_above_usd,
        # Its hours count towards the experiment's, and are in the figures below.
        "machine": machine,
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
    first = commands.add_parser("prepare", help="write the runs' files")
    first.add_argument(
        "--games",
        type=_count,
        nargs=2,
        default=GAMES,
        metavar=("LARGE", "SMALL"),
        help="of a generation, in the large runs and in the small ones",
    )
    first.add_argument(
        "--hours",
        type=_count,
        default=2,
        help="the most a large run may take; a small one gets half",
    )
    first.add_argument(
        "--learning-rate", required=True, help="the winner of the learning-rate pilot, by its name"
    )
    first.add_argument("--without-damage-rows", action="store_true")
    first.add_argument(
        "--start-settings",
        default=start_settings.L4,
        help="the file with the settings the runs start with, from the checkout",
    )
    commands.add_parser("memory", help="whether the learner has room beside the inference service")
    begin = commands.add_parser("start", help="become the watchdog of one of the runs")
    begin.add_argument("run", choices=RUNS)
    last = commands.add_parser("result", help="what the experiment would cost")
    last.add_argument("--price", type=run_status.price, default="", help=run_status.PRICE_HELP)
    last.add_argument(
        "--trial-price",
        type=run_status.price,
        help="of this machine, when --price is that of another one the experiment will use",
    )
    last.add_argument(
        "--money",
        type=_positive,
        help="the most it may cost; without it the sum above which the owner is asked again",
    )
    last.add_argument(
        "--seeds", type=_count, help="of the experiment; without it those of its budget"
    )
    last.add_argument(
        "--size", type=size, action="append", help="GAMESxGENERATIONS in place of the declared size"
    )
    last.add_argument(
        "--extra-hours",
        type=_positive,
        default=12,
        help="set-up, matches, campaign; the trial's own hours are added",
    )
    last.add_argument("--runs", type=Path, default=Path(".tmp/runs"))
    args = parser.parse_args(argv)
    try:
        if args.command == "start":
            settings = settings_of(root)
            note_start(root, args.run, settings)
            os.chdir(root)
            return start_run.main(start_words(args.run, settings), root=root)
        if args.command == "memory":
            settings = settings_of(root)
            os.chdir(root)
            room, why = memory(root, settings)
            print(f"trial: {'enough room' if room else 'NOT ENOUGH ROOM'}: {why}")
            return 0 if room else 1
        if args.command == "prepare":
            paths = prepare(
                root,
                args.games,
                args.hours,
                learning_rate=args.learning_rate,
                rows=not args.without_damage_rows,
                settings=args.start_settings,
            )
            for path in paths:
                print(path.relative_to(root))
            return 0
        budget = run_budget.read_budget(root)
        found = result(
            root,
            root / args.runs,
            price=args.price,
            trial_price=args.trial_price or args.price,
            money=args.money or budget.ask_above_usd,
            limits=budget,
            seeds=args.seeds or budget.seeds,
            sizes=args.size or [(budget.games, budget.generations)],
            extra_hours=args.extra_hours,
        )
    except (
        Refused,
        run_budget.OverBudget,
        run_host.Refused,
        native_profile.Refused,
        start_settings.Wrong,
    ) as exc:
        print(f"trial: refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(found, indent=1))
    verdicts = [one["verdict"] for one in found["sizes"]]
    return 0 if "go" in verdicts else 1


if __name__ == "__main__":
    raise SystemExit(main())
