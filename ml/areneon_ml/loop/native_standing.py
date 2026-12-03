"""``python -m areneon_ml.loop.native_standing``: the standing a native play call is handed.

The generation loop builds the standing file (the ledger in force, the routing, the run's event
log and the committed generations' native entities) for each native generation and hands it to
``play-generation.ts --native-state``. The throughput harness runs that script directly to
measure the play phase alone (ADR-028, #1539), so this module builds the same file from the same
code (``load_backend_ledger`` and ``standing_state``), once, before the arm starts.

``--threads`` and ``--writers`` (optional) add the engine's thread count and the number of record
writers to the file, as the play script reads them; absent, the script's own defaults apply. Prints
one JSON line ``{"state": <path>}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from areneon_contracts.contracts import jcs

from areneon_ml.learner.config import RunConfigError, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.backend_ledger import load_backend_ledger, routing_of
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_run import NativeRun, NativeStandingError, standing_state


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="native_standing", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="the run's TrainingRunConfig")
    parser.add_argument("--engine-data", type=Path, required=True)
    parser.add_argument("--backend-ledger", type=Path, required=True, help="the root ledger")
    parser.add_argument("--run-dir", type=Path, required=True, help="read only")
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--state-out", type=Path, required=True)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--writers", type=int)
    args = parser.parse_args(argv)
    for name in ("threads", "writers"):
        value = getattr(args, name)
        if value is not None and value < 1:
            print(f"native-standing: --{name} must be at least 1", file=sys.stderr)
            return 2
    if args.generation < 1:
        print("native-standing: --generation must be at least 1", file=sys.stderr)
        return 2
    try:
        config = read_run_config(json.loads(args.config.read_text(encoding="utf-8")))
        engine_data = json.loads(args.engine_data.read_text(encoding="utf-8"))
        routing = routing_of(config)
        pin = engine_data.get("showdown_commit")
        if routing is None:
            raise LoopError("the run config declares no native battle backend")
        if not isinstance(pin, str):
            raise LoopError(
                "--engine-data names no showdown_commit: the ledger's pin cannot be checked"
            )
        native = NativeRun(load_backend_ledger(config, args.backend_ledger, pin), routing)
        standing = standing_state(native, args.run_dir, args.generation - 1)
    except (OSError, ValueError, RunConfigError, LoopError, NativeStandingError) as exc:
        print(f"native-standing: {exc}", file=sys.stderr)
        return 2
    if args.threads is not None:
        standing["threads"] = args.threads
    if args.writers is not None:
        standing["writers"] = args.writers
    layout.write_atomic(args.state_out, jcs(standing) + b"\n")
    print(json.dumps({"state": str(args.state_out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
