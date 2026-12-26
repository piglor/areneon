"""``python -m areneon_ml.loop.native_standing``: the standing a native play call is handed.

The generation loop builds the standing file (the ledger in force, the routing, the run's event
log and the committed generations' native entities) for each native generation and hands it to
``play-generation.ts --native-state``. The throughput harness runs that script directly to
measure the play phase alone (ADR-028, #1539), so this module builds the same file from the same
code (``load_backend_ledger`` and ``standing_state``), once, before the arm starts.

``--serve`` keeps the process for the whole run: it reads the root ledger, checks it and hashes it
once, then answers one request line per generation on stdin (``{"generation", "state_out",
"threads"?, "writers"?}``) with one line (``{"state": path}`` or ``{"error": sentence}``); only the
parts that change per generation are built again, as the generation loop does. A killed process
holds nothing: its replacement reads and checks the root again.

``--threads`` and ``--writers`` (optional) add the engine's thread count and the number of record
writers to the file, as the play script reads them; absent, the script's own defaults apply. Prints
one JSON line ``{"state": <path>}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from areneon_ml.learner.config import RunConfigError, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.backend_ledger import declared_admission_hash, load_backend_ledger, routing_of
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_run import (
    NativeRun,
    NativeStandingError,
    StandingEncoder,
    standing_state,
)
from areneon_ml.phase_log import phase, started

#: What a build can be refused with: a rule sentence for the caller, never a crash of the server.
REFUSALS = (OSError, ValueError, RunConfigError, LoopError, NativeStandingError)
PHASE_PROCESS = "standing"  # the process name of its start-up phase marks (phase_log)
REQUEST_REFUSALS = (
    KeyError,
    TypeError,
    OSError,
    ValueError,
    RunConfigError,
    LoopError,
    NativeStandingError,
)


class RootCache:
    """The root ledger of a run, read, canonically checked and hashed once.

    A run holds one root ledger. The key is the ledger file's content digest, the engine pin and
    the admission hash the run's config declares (never a modification time), so a changed
    ledger, pin or declared hash is read and checked in full again and refused with the loader's
    own ``LoopError`` when it does not hold: nothing is reused silently. A process that is
    restarted holds nothing and checks the root again.
    """

    def __init__(self) -> None:
        self._key: tuple[str, str, str | None] | None = None
        self._ledger: dict[str, Any] | None = None

    def load(self, config: Any, path: Path, pin: str) -> dict[str, Any]:
        text = path.read_bytes().decode("utf-8")
        key = (
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            pin,
            declared_admission_hash(config),
        )
        if self._ledger is not None and key == self._key:
            return self._ledger
        self._key, self._ledger = None, None
        with phase(PHASE_PROCESS, "root_ledger"):
            ledger = load_backend_ledger(config, path, pin, text)
        self._key, self._ledger = key, ledger
        return ledger


class StandingBuilder:
    """The standing files of one run: the run-level parts are held (the root ledger and its
    canonical bytes), the per-generation parts (events, committed history, ledger delta, last
    committed) are built at each call."""

    def __init__(
        self, config: Any, pin: str, ledger_path: Path, run_dir: Path, cache: RootCache
    ) -> None:
        routing = routing_of(config)
        if routing is None:
            raise LoopError("the run config declares no native battle backend")
        self._config, self._pin, self._ledger_path = config, pin, ledger_path
        self._routing, self._run_dir, self._cache = routing, run_dir, cache
        self._encoder = StandingEncoder()

    @classmethod
    def open(
        cls, config_path: Path, engine_data_path: Path, ledger_path: Path, run_dir: Path
    ) -> StandingBuilder:
        config = read_run_config(json.loads(config_path.read_text(encoding="utf-8")))
        engine_data = json.loads(engine_data_path.read_text(encoding="utf-8"))
        if routing_of(config) is None:
            raise LoopError("the run config declares no native battle backend")
        pin = engine_data.get("showdown_commit")
        if not isinstance(pin, str):
            raise LoopError(
                "--engine-data names no showdown_commit: the ledger's pin cannot be checked"
            )
        return cls(config, pin, ledger_path, run_dir, RootCache())

    def build(
        self, generation: int, state_out: Path, *, threads: int | None, writers: int | None
    ) -> None:
        """Write the standing for ``generation``; the run's last committed one is the one before."""
        ledger = self._cache.load(self._config, self._ledger_path, self._pin)
        with phase(PHASE_PROCESS, "build"):
            standing = standing_state(
                NativeRun(ledger, self._routing), self._run_dir, generation - 1
            )
            if threads is not None:
                standing["threads"] = threads
            if writers is not None:
                standing["writers"] = writers
            layout.write_atomic(state_out, self._encoder.encode(standing))


def _positive(name: str, value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"--{name} must be at least 1")
    return value


def serve(builder: StandingBuilder, requests: TextIO, replies: TextIO) -> None:
    """One request line in (``generation``, ``state_out``, optional ``threads`` and ``writers``),
    one reply line out (``{"state": path}`` or ``{"error": sentence}``), until the input ends."""
    for line in requests:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            generation = request["generation"]
            if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
                raise ValueError("--generation must be at least 1")
            threads = _positive("threads", request.get("threads"))
            writers = _positive("writers", request.get("writers"))
            state_out = Path(request["state_out"])
            builder.build(generation, state_out, threads=threads, writers=writers)
            reply: dict[str, str] = {"state": str(state_out)}
        except REQUEST_REFUSALS as exc:
            reply = {"error": f"native-standing: {exc}"}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


def _argument_problem(args: argparse.Namespace) -> str | None:
    if args.generation is None or args.state_out is None:
        return "--generation and --state-out are required"
    for name in ("threads", "writers"):
        value = getattr(args, name)
        if value is not None and value < 1:
            return f"--{name} must be at least 1"
    if args.generation < 1:
        return "--generation must be at least 1"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="native_standing", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="the run's TrainingRunConfig")
    parser.add_argument("--engine-data", type=Path, required=True)
    parser.add_argument("--backend-ledger", type=Path, required=True, help="the root ledger")
    parser.add_argument("--run-dir", type=Path, required=True, help="read only")
    parser.add_argument("--generation", type=int)
    parser.add_argument("--state-out", type=Path)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--writers", type=int)
    parser.add_argument(
        "--serve", action="store_true", help="answer request lines on stdin for the whole run"
    )
    args = parser.parse_args(argv)
    started(PHASE_PROCESS)
    try:
        builder = StandingBuilder.open(
            args.config, args.engine_data, args.backend_ledger, args.run_dir
        )
    except REFUSALS as exc:
        print(f"native-standing: {exc}", file=sys.stderr)
        return 2
    if args.serve:
        serve(builder, sys.stdin, sys.stdout)
        return 0
    problem = _argument_problem(args)
    if problem is not None:
        print(f"native-standing: {problem}", file=sys.stderr)
        return 2
    try:
        builder.build(args.generation, args.state_out, threads=args.threads, writers=args.writers)
    except REFUSALS as exc:
        print(f"native-standing: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"state": str(args.state_out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
