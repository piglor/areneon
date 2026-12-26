"""The collapse check made by hand, when the watchdog could not make it (``collapse_unchecked``).

    .venv/bin/python -m areneon_ml.inspector.collapse_check --run-dir RUN --generation N

It makes the check of :mod:`areneon_ml.inspector.checkpoint_health` with the watchdog's thresholds
and sample, and writes its figures with the SHA-256 of both checkpoints beside the run, in
``<run>.watch/collapse-check-g<n>.json``. After an alarm it checks the generation before as well,
because the rule counts alarms in a row. ``scripts/start_run.py --accept-stop`` holds that file to
the run and to the rule (:func:`problem`) and keeps it in the accepted stop's record.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.inspector.checkpoint_health import (
    EXIT_ERROR,
    EXIT_OK,
    ROLES,
    HealthError,
    Report,
    Thresholds,
    check_run,
)
from areneon_ml.loop import layout
from areneon_ml.loop.collapse_rule import collapsed

FORMAT = "collapse-check/1"
#: What cannot be read, or is not what it has to be.
BROKEN = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)
Check = Callable[[Path, int], Report]


def output_file(run_dir: Path, generation: int) -> Path:
    name = f"collapse-check-{layout.generation_name(generation)}.json"
    return run_dir.with_name(f"{run_dir.name}.watch") / name


def command(run_dir: Path, generation: int) -> str:
    """The whole command of the check, to paste into any shell of this machine."""
    words = [".venv/bin/python", "-m", "areneon_ml.inspector.collapse_check"]
    words += ["--run-dir", str(run_dir.resolve()), "--generation", str(generation)]
    return f"cd {shlex.quote(str(REPO))} && {shlex.join(words)}"


def _run_key(run_dir: Path) -> str:
    return str(layout.read_json(run_dir / layout.CONFIG)["seeds"]["run_key"])


def _named(run_dir: Path, generation: int) -> dict[str, str]:
    """The checkpoints the generation's manifest names, by role."""
    folder = layout.generation_dir(run_dir, generation)
    found = layout.read_json(folder / layout.MANIFEST)["checkpoints"]
    return {role: str(found[role]) for role in ROLES}


def _row(run_dir: Path, generation: int, check: Check) -> dict[str, Any]:
    named = _named(run_dir, generation)
    for role, ident in named.items():
        if layout.sha256_file(run_dir / "checkpoints" / f"{ident}.safetensors") != ident:
            raise HealthError(
                f"generation {generation}: the {role} checkpoint is not the one its manifest names"
            )
    report = check(run_dir, generation).as_dict()
    return {"generation": generation, "checkpoints": named, "report": report}


def _alarms(row: Mapping[str, Any]) -> list[str]:
    roles = row["report"]["roles"]
    return [f"{role}: {alarm['check']}" for role in ROLES for alarm in roles[role]["alarms"]]


def make(
    run_dir: Path, generation: int, alarms_in_a_row: int, check: Check = check_run
) -> dict[str, Any]:
    """The check of ``generation``, and of those before it as far as its alarms may count."""
    rows = [_row(run_dir, generation, check)]
    while _alarms(rows[0]) and len(rows) < alarms_in_a_row and rows[0]["generation"] > 1:
        rows.insert(0, _row(run_dir, rows[0]["generation"] - 1, check))
    return {
        "format": FORMAT,
        "run_key": _run_key(run_dir),
        "thresholds": asdict(Thresholds()),
        "generations": rows,
    }


def problem(made: Any, run_dir: Path, generation: int, rule: Mapping[str, Any]) -> str | None:
    """Why this output does not allow the stop at ``generation`` to be accepted, or None.

    ``rule`` is the declaration's: ``alarms_in_a_row``, ``last_generation`` and ``thresholds``.
    """
    try:
        return _problem(made, run_dir, generation, rule)
    except BROKEN as exc:
        return f"the check's output or the run cannot be read ({type(exc).__name__})"


def _problem(  # noqa: PLR0911
    made: Any, run_dir: Path, generation: int, rule: Mapping[str, Any]
) -> str | None:
    if made["format"] != FORMAT:
        return "the file is not an output of the check"
    if made["run_key"] != _run_key(run_dir):
        return "the output is of another run"
    if made["thresholds"] != rule["thresholds"]:
        return "the output was made with other thresholds"
    rows = made["generations"]
    numbers = [row["generation"] for row in rows]
    if numbers != list(range(generation - len(rows) + 1, generation + 1)) or not rows:
        return f"the output does not end at generation {generation}"
    for row in rows:
        g = row["generation"]
        if row["checkpoints"] != _named(run_dir, g):
            return f"the output looked at another checkpoint than generation {g}'s"
        if row["report"]["generation"] != g:
            return f"the output has under generation {g} the figures of another generation"
        if set(row["report"]["roles"]) != set(ROLES):
            return "the output does not have both networks"
    first, in_a_row = numbers[0], rule["alarms_in_a_row"]
    if _alarms(rows[0]) and len(rows) < in_a_row and first > 1:
        missing = f"the output does not look at generation {first - 1}"
        return f"generation {first} has an alarm, and {missing}"
    alarms = [{"generation": row["generation"], "alarms": _alarms(row)} for row in rows]
    return collapsed(alarms, in_a_row, rule["last_generation"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m areneon_ml.inspector.collapse_check")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True, help="the generation of the stop")
    parser.add_argument("--alarms-in-a-row", type=int, default=2, help="as in the limits file")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()

    def shown(run: Path, generation: int) -> Report:
        report = check_run(run, generation)
        print(report.text())
        return report

    try:
        made = make(run_dir, args.generation, args.alarms_in_a_row, shown)
        path = output_file(run_dir, args.generation)
        path.parent.mkdir(exist_ok=True)
        layout.write_atomic(path, json.dumps(made, sort_keys=True).encode())
    except (HealthError, RuntimeError, *BROKEN) as exc:
        why = str(exc) if isinstance(exc, HealthError) else type(exc).__name__
        print(f"error: the check cannot be made: {why}", file=sys.stderr)
        return EXIT_ERROR
    print(f"written: {path}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
