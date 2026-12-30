"""Compare the two battle engines on the teams of a run on the owner's teams, before its first game.

  .venv/bin/python -m scripts.compare_engines --config private-data/runs/RUN/CONFIG.json [--battles 10000] [--processes 12]

On a machine `scripts/setup-run-host.sh` has set up, with the owner's start permit there or in their own terminal. It plays the
battles on Showdown and on the native engine, prints numbers and no team, and writes `engine-comparison.json` beside the
config. The run starts only with that record: of the same config, training teams, ledger and commit, at least 10,000 battles,
none of them different. Exit code 0: no difference; 1: at least one, so do not start the run; 2: nothing can be said.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from areneon_ml.loop import layout
from areneon_ml.private import engine_comparison
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import is_private_run
from areneon_ml.private.start_permit import assert_owner_start, teams_sha256

from scripts import run_host, start_run

ROOT = Path(__file__).resolve().parent.parent
#: One file, in the package that no other code names (as `private_run.SCRIPT_GLOB`).
SCRIPT_GLOB = "packages/*/scripts/private-compare-engines.ts"


def commit_of(root: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def script_of(root: Path) -> Path:
    found = list(root.glob(SCRIPT_GLOB))
    if len(found) != 1:
        raise start_run.Refused("this checkout does not hold the comparison's script once")
    return found[0]


def compare(root: Path, config: Path, battles: int, processes: int) -> tuple[int, dict[str, Any]]:
    """Play the battles and keep what they gave: the exit code, and the record."""
    host = start_run.read(root / run_host.STATE / run_host.INSTALLED, "the record of the setup")
    if host.get("native") is None:
        raise start_run.Refused("this machine was set up without the native engine")
    raw = start_run.read(config, "the run config")
    ledger = str(host["native"]["ledger_hash"])
    module = root / run_host.MODULE
    env = {
        **os.environ,
        "ARENEON_NINJASK_PYTHON": str(root / ".venv/bin/python"),
        "ARENEON_NINJASK_DATA": str(module / "data"),
        "ARENEON_NINJASK_PYTHONPATH": str(module / "python"),
    }
    done = subprocess.run(
        [
            f"{host['node_bin']}/node", str(script_of(root)), "--config", str(config),
            "--ledger", str(root / run_host.LEDGER), "--battles", str(battles),
            "--processes", str(processes),
        ],
        cwd=root, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    if done.returncode not in {0, 1}:
        # The script's own last line: a fixed sentence, which names no team.
        ours = [line for line in done.stderr.splitlines() if line.startswith("compare-engines: ")]
        raise start_run.Refused(ours[-1] if ours else "the comparison did not end by itself")
    of = engine_comparison.facts(raw, teams_sha256(raw, config.parent), commit_of(root), ledger)
    made = engine_comparison.record(of, json.loads(done.stdout))
    layout.write_atomic(
        config.parent / engine_comparison.FILE, (json.dumps(made, sort_keys=True) + "\n").encode()
    )
    return done.returncode, made


def main(
    argv: Sequence[str] | None = None, *, root: Path = ROOT, session: OwnerSession | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.compare_engines", allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="in the run's directory")
    parser.add_argument("--battles", type=int, default=engine_comparison.BATTLES)
    parser.add_argument("--processes", type=int, default=max(1, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    config = args.config.resolve()
    try:
        raw = start_run.read(config, "the run config")
        if not is_private_run(raw):
            raise start_run.Refused("the run config names none of the owner's teams")
        assert_owner_start(raw, config.parent, session)
        os.umask(0o077)
        code, made = compare(root, config, args.battles, args.processes)
    except (start_run.Refused, OwnerSessionError, PrivateRootError) as exc:
        print(f"compare-engines: {str(exc).removeprefix('compare-engines: ')}", file=sys.stderr)
        return 2
    names = ("battles", "steps", "differing_battles", "teams_compared", "teams_not_admitted")
    print(json.dumps({name: made[name] for name in names}))
    return code


if __name__ == "__main__":
    sys.exit(main())
