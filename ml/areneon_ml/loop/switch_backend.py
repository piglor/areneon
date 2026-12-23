"""Move a run between the native engine and Showdown (ADR-031 sections 3 and 4, erratum E31.2).

``python -m areneon_ml.loop switch-backend --run-dir R --to showdown|native [--journal N]`` writes
one ``mode`` event to the run's backend event log, under the run lock, so never beside a driver.
The next generation is played in that mode, and so is every later one, a resume included.

To Showdown anybody may switch: ``operator_off``, or ``owner_decision`` with the owner's journal
note. Back to native is the owner's decision and names the note. The note's number says where to
look; it does not prove who ran the command.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import line_hash

from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import (
    append_aborted,
    cut_torn_line,
    read_run_log,
    reconcile_run,
)
from areneon_ml.loop.native_run import recover_aborted
from areneon_ml.loop.own_model_check import mode_event, open_causes, recorded_pass, settle


class SwitchError(ValueError):
    """The switch is refused and not written."""


def _mode_event(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((event for event in reversed(events) if event["kind"] == "mode"), None)


def _check_native(events: list[dict[str, Any]], journal: int | None, passed: bool) -> None:
    causes = {event["cause"] for event in events}
    if journal is None:
        raise SwitchError(
            "the way back to native is the owner's decision: give --journal, the number of the "
            "journal note that holds it. The number says where to look; it does not prove who gave "
            "the command"
        )
    if "check_difference" in causes:
        raise SwitchError(
            "the check with this run's own model found a difference: the run stays on Showdown"
        )
    # Whatever came after it (a canary halt, the operator's own switch) does not lift it.
    if "check_overdue" in open_causes(events) and not passed:
        raise SwitchError(
            "the check with this run's own model is overdue and no pass is recorded: the run "
            "stays on Showdown until it passes (record-check)"
        )


def switch_backend(
    run_dir: Path, to: str, journal: int | None, *, now: Callable[[], float] = time.time
) -> dict[str, Any]:
    """Write the switch; what the command prints. A refusal is a ``SwitchError``."""
    config = run_dir / layout.CONFIG
    if not config.is_file():  # before the lock, which would make the directory
        raise SwitchError("--run-dir holds no run")
    raw = layout.read_json(config)
    read_run_config(raw)
    if not raw["generation"].get("backends"):
        raise SwitchError("the run declares no native backend: it plays on Showdown only")
    with layout.run_lock(run_dir):
        newest = layout.latest_complete(run_dir)
        committed = 0 if newest is None else newest.generation
        # What a crash kept out of the log comes first, as at a resume.
        cut_torn_line(run_dir)
        settle(run_dir)
        recover_aborted(run_dir)
        directories = [layout.generation_dir(run_dir, g) for g in range(1, committed + 1)]
        reconcile_run(run_dir, [path for path in directories if path.is_dir()])
        events = read_run_log(run_dir)
        before = _mode_event(events)
        mode = "native" if before is None else before["backend_mode"]
        if mode == to:
            raise SwitchError(f"the run already plays in mode {to}")
        if to == "native":
            _check_native(events, journal, recorded_pass(run_dir) is not None)
        cause = "operator_off" if journal is None else "owner_decision"
        event = mode_event(events, committed, to, cause, now())
        if journal is not None:
            event["journal"] = journal
        append_aborted(run_dir, [event])
        return {"backend_mode": to, "from_generation": committed + 1, "head": line_hash(event)}
