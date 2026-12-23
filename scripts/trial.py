"""The files and the answer of the trial before a paid experiment (docs/rented-run.md, "The trial").

  .venv/bin/python -m scripts.trial prepare --games 2304
  .venv/bin/python -m scripts.trial result --price 0.53 --money 40 --generations 40

`prepare` runs on a machine `scripts/setup-run-host.sh` has set up. It downloads the public synthetic training teams and
writes, under `.tmp/trial/`, a run config and a limits file for each of two short runs: `trial-sheet` reads the
opponent's sheet and plays open and closed games from its first generation on, `trial-control` plays closed games only.
Nothing but `.tmp/` is written, and no credential is read.

`result` reads what the two runs recorded of their second generation and says what the experiment would cost, and
whether that fits the money. Exit code 0: it fits; 1: it does not, or a run has no second generation; 2: a wrong command.
"""

# ruff: noqa: E501, PLR0913  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import read_backend_admission_lines_hashed

from scripts import native_profile, run_host

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = "config/training/colab-speed-test-inputs.json"
FILES = ".tmp/trial"
SHEET, CONTROL = "trial-sheet", "trial-control"
#: The damage rows each run reads. The sheet's set is the control's, but for open games.
ROWS = {SHEET: "probe-damage-sheet/1", CONTROL: "probe-damage/4"}
PLACEHOLDER = "0" * 64
#: The first generation also carries the start, so the second is the one that is timed.
TIMED = 2
RUNS_PER_ARM = 2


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
    form = native_profile.ledger_form(root, native["ledger_hash"][:12])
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
    script = "packages/team-dataset/scripts/run-config-sources.ts"
    node = f"{installed['node_bin']}/node"
    path.write_text(run([node, script, "--config", str(path)], cwd=str(root)), encoding="utf-8")


def prepare(
    root: Path,
    games: int,
    hours: int,
    *,
    rows: bool = True,
    fetch: Callable[[Path, str], Path] = native_profile.fetch_dataset,
    run: Callable[..., str] = native_profile.shell,
) -> list[Path]:
    template = json.loads((root / TEMPLATE).read_text(encoding="utf-8"))
    engines = backends(root, rows)
    configs = {key: run_config(template, key, games, engines, rows=rows) for key in ROWS}
    out = root / FILES
    fetch(out, "piglor/areneon")
    for key, config in configs.items():
        path = out / f"{key}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with_sources(root, path, run)
        (out / f"limits-{key}.json").write_text(json.dumps(limits(key, hours), indent=1) + "\n")
    return [out / f"{key}.json" for key in configs]


def second_generation(run_dir: Path) -> dict[str, Any]:
    name = f"g{TIMED:06d}.json"
    try:
        metrics = json.loads((run_dir / "metrics" / name).read_text(encoding="utf-8"))
        native = json.loads((run_dir / "native" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused(f"{run_dir.name} has no record of its second generation") from None
    return {
        "seconds": sum(metrics["phase_ms"].values()) // 1000,
        "phase_seconds": {k: v // 1000 for k, v in metrics["phase_ms"].items()},
        "games": metrics["counts"]["games"],
        "routed_games": native["routed_games"],
    }


def result(
    runs: Path, *, price: float, money: float, generations: int, extra_hours: float
) -> dict[str, Any]:
    """What the experiment would cost at the speed the trial had on this machine."""
    timed = {key: second_generation(runs / key) for key in ROWS}
    seconds = sum(run["seconds"] for run in timed.values())
    hours = RUNS_PER_ARM * generations * seconds / 3600
    cost = (hours + extra_hours) * price
    return {
        "runs": timed,
        "hours_of_the_runs": round(hours, 1),
        "hours_on_top": extra_hours,
        "cost": round(cost, 2),
        "money": money,
        "verdict": "go" if cost <= money else "stop",
    }


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("a number above 0")
    return value


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.trial", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("prepare", help="write the two runs' files")
    first.add_argument("--games", type=int, required=True, help="of one generation, all kinds")
    first.add_argument("--hours", type=int, default=1, help="the most one run may take")
    first.add_argument("--without-damage-rows", action="store_true")
    last = commands.add_parser("result", help="what the experiment would cost")
    last.add_argument("--price", type=_positive, required=True, help="of the machine, an hour")
    last.add_argument("--money", type=_positive, required=True, help="the most it may cost")
    last.add_argument("--generations", type=int, required=True, help="of each of the four runs")
    last.add_argument("--extra-hours", type=_positive, default=12, help="set-up, matches, campaign")
    last.add_argument("--runs", type=Path, default=Path(".tmp/runs"))
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            for path in prepare(root, args.games, args.hours, rows=not args.without_damage_rows):
                print(path.relative_to(root))
            return 0
        found = result(
            root / args.runs,
            price=args.price,
            money=args.money,
            generations=args.generations,
            extra_hours=args.extra_hours,
        )
    except (Refused, run_host.Refused, native_profile.Refused) as exc:
        print(f"trial: refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(found, indent=1))
    return 0 if found["verdict"] == "go" else 1


if __name__ == "__main__":
    raise SystemExit(main())
