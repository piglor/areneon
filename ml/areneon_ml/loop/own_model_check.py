"""The check of a run's native engine with the run's own model (ADR-031 erratum E31.2, Check 2):
its declaration, its recorded result and its deadline.

A lineage that starts from a fresh network may start on the native engine before a model of its own
has played the comparison. So one of its own checkpoints has to play it later, by a deadline:

* ``declare-check`` writes which generation plays which battles, on which checkout and dataset,
  before the campaign starts. Every declared range has to be accounted for: by its result, or by
  ``drop-check`` with a word and the journal note that says what happened (adoption asks);
* ``record-check`` reads the campaign's ``NativeCheckResult`` and records a pass or a difference.
  A result counts only for the run's own engine commit, Showdown pin, starting ledger, model and
  declared battles; a missing, broken or short one counts as none;
* after a difference the driver also revokes what was active in the differing steps and marks the
  earlier generations that played it, when it next starts (it has the ledger and the history);
* the driver, before each generation after the deadline, moves play to Showdown when no pass is
  recorded (``check_overdue`` in the run's event log). Training goes on.

The numbers are the reviewed rule record's (``native_check_rule``). The state is
``<run>/native/own-model-check.json``, outside every hash; the event log holds the hash of
it after every change, and what it led to.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import fresh_seed
from areneon_contracts.backend_event import GENESIS, line_hash
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import (
    native_check_result_text,
    read_native_check_result_text,
)

from areneon_ml.checkpoint.record import read_record
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import (
    append_aborted,
    cut_torn_line,
    read_run_log,
    whole_lines,
)
from areneon_ml.loop.native_check_rule import load_native_check_rule
from areneon_ml.loop.native_run import SUMMARY_DIR
from areneon_ml.private.private_run import is_private_run
from areneon_ml.private.start_permit import assert_owner_start

STATE = "own-model-check.json"
#: The recorded result as the campaign wrote it.
RESULT = "own-model-check-result.json"
#: The state while a change of it is being logged.
_NEXT = ".own-model-check-next.json"
FORMAT = "own-model-check/1"
_PPM = 1_000_000


class OwnModelCheckError(ValueError):
    """A declaration or a result is refused; nothing of it was recorded."""


# -- which runs, and what they recorded ----------------------------------------------------------


def needs_check(config: RunConfig) -> bool:
    """A lineage from a fresh network that plays natively, and no experiment arm: an arm has its
    own rule (one difference ends native play)."""
    return (
        bool(config.raw["generation"].get("backends"))
        and config.raw.get("experiment_arm") is not True
        and config.warm_start is None
    )


def _read(run_dir: Path) -> dict[str, Any]:
    """The state, held to the hash the event log names: it is outside every other hash."""
    path = run_dir / SUMMARY_DIR / STATE
    logged = _logged_state(run_dir)
    if not path.exists() and logged is None:
        return {"format": FORMAT, "declared": [], "result": None}
    try:
        state: Any = layout.read_json(path)
        found = sha256_hex(jcs(state))
    except (OSError, ValueError) as error:
        raise OwnModelCheckError(f"native/{STATE} is missing or cannot be read") from error
    if found != logged:
        raise OwnModelCheckError(
            f"native/{STATE} is not the state the event log names: it was changed by hand, or a "
            "change was interrupted (the run's next start settles that one)"
        )
    if (
        not isinstance(state, dict)
        or set(state) != {"format", "declared", "result"}
        or state["format"] != FORMAT
    ):
        raise OwnModelCheckError(f"native/{STATE} is not an {FORMAT} record")
    return state


def _write(run_dir: Path, state: dict[str, Any], cause: str, now: float) -> None:
    """Change the state and log its hash (an event of kind ``check``). Needs the run lock.

    The new state is laid beside the old one, logged and then put in place: a crash in between is
    told from an edited file, and ``settle`` finishes or drops it."""
    directory = run_dir / SUMMARY_DIR
    directory.mkdir(exist_ok=True)
    layout.write_atomic(directory / _NEXT, jcs(state) + b"\n")
    newest = layout.latest_complete(run_dir)
    committed = 0 if newest is None else newest.generation
    events = read_run_log(run_dir)
    body = {"kind": "check", "cause": cause, "state_hash": sha256_hex(jcs(state))}
    append_aborted(run_dir, [_next_event(events, committed, now, body)])
    settle(run_dir)


def _logged_state(run_dir: Path) -> str | None:
    """The hash of the state after the last event that changed it."""
    hashes = [e["state_hash"] for e in whole_lines(run_dir)[0] if e["kind"] == "check"]
    return hashes[-1] if hashes else None


def settle(run_dir: Path) -> None:
    """Finish a change of the state that a crash interrupted: the one that was logged is put in
    place, one that was not is dropped. Needs the run lock."""
    following = run_dir / SUMMARY_DIR / _NEXT
    if not following.exists():
        return
    state = layout.read_json(following)
    if sha256_hex(jcs(state)) == _logged_state(run_dir):
        following.replace(following.with_name(STATE))
        layout.sync_dir(following.parent)
    else:
        following.unlink()


def recorded_pass(run_dir: Path) -> dict[str, Any] | None:
    """What a checkpoint's simulator record says of the run's pass (``own_model_check``)."""
    result = _read(run_dir)["result"]
    return None if result is None or result["found"] != "pass" else result["pass"]


def recorded_difference(run_dir: Path) -> str | None:
    """The hash of the recorded result that found a difference."""
    result = _read(run_dir)["result"]
    return None if result is None or result["found"] != "difference" else result["result_hash"]


def unrevoked_difference(run_dir: Path) -> Path | None:
    """The result whose difference the run's ledger does not know yet, for the driver."""
    result = _read(run_dir)["result"]
    if result is None or result["found"] != "difference":
        return None
    logged = {(event["kind"], event["cause"]) for event in read_run_log(run_dir)}
    if ("ledger", "check_difference") in logged:
        return None
    path = run_dir / SUMMARY_DIR / RESULT
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise OwnModelCheckError(f"native/{RESULT} cannot be read: {error}") from error
    if sha256_hex(jcs(read_native_check_result_text(text))) != result["result_hash"]:
        raise OwnModelCheckError(f"native/{RESULT} is not the recorded result")
    return path


# -- the event log -------------------------------------------------------------------------------


def open_causes(events: list[dict[str, Any]]) -> set[str]:
    """The causes logged since the run last went back to native: what still holds."""
    since: set[str] = set()
    for event in reversed(events):
        if event["kind"] == "mode" and event["backend_mode"] == "native":
            break
        since.add(event["cause"])
    return since


def _next_event(
    events: list[dict[str, Any]], committed: int, now: float, body: dict[str, Any]
) -> dict[str, Any]:
    """The next line of the log. It belongs to what is finished, so the next generation still
    starts at attempt 1."""
    last = events[-1] if events else None
    place = (committed, 1)
    if last is not None:
        place = max(place, (last["generation"], last["attempt"]))
    return {
        "schema_version": 1,
        "seq": len(events),
        "prev": GENESIS if last is None else line_hash(last),
        "at": max(int(now), 0 if last is None else last["at"]),
        "generation": place[0],
        "attempt": place[1],
        **body,
    }


def mode_event(
    events: list[dict[str, Any]], committed: int, to: str, cause: str, now: float
) -> dict[str, Any]:
    """A switch of the run's play, as the next line of the log."""
    body = {"kind": "mode", "cause": cause, "backend_mode": to}
    return _next_event(events, committed, now, body)


def hold_to_check(
    run_dir: Path, config: RunConfig, committed: int, *, now: Callable[[], float] = time.time
) -> str | None:
    """Before the generation after ``committed``: log what the check demands and the log does not
    say yet, and return its cause. Needs the run lock.

    ``check_difference``: a difference was recorded and a crash kept its event out of the log.
    ``check_overdue``: the deadline has passed without a pass. It is logged for a run that is on
    Showdown for another reason as well: the way back then needs a pass."""
    if not needs_check(config):
        return None
    result = _read(run_dir)["result"]
    events = read_run_log(run_dir)
    if ("mode", "check_difference") in {(event["kind"], event["cause"]) for event in events}:
        return None
    if result is not None and result["found"] == "difference":
        cause = "check_difference"
    elif (
        result is None
        and committed >= load_native_check_rule()["check_2"]["deadline_generation"]
        and "check_overdue" not in open_causes(events)
    ):
        cause = "check_overdue"
    else:
        return None
    append_aborted(run_dir, [mode_event(events, committed, "showdown", cause, now())])
    return cause


def _begin(run_dir: Path) -> None:
    """What a crash left, before anything reads the log or the state. Needs the run lock."""
    cut_torn_line(run_dir)
    settle(run_dir)


# -- the declaration -----------------------------------------------------------------------------


def _run_config(run_dir: Path) -> RunConfig:
    path = run_dir / layout.CONFIG
    if not path.is_file():  # before the lock, which would make the directory
        raise OwnModelCheckError("--run-dir holds no run")
    config = read_run_config(layout.read_json(path))
    if not needs_check(config):
        raise OwnModelCheckError(
            "this run needs no check with its own model: only a lineage from a fresh network that "
            "plays natively, and is no experiment arm, does"
        )
    return config


#: Why a declared range has no result.
DROPPED = ("crashed", "stopped", "never-started")


def _last_played(entry: dict[str, Any]) -> int:
    """The highest battle anybody may have looked at: a campaign may have added some."""
    outcome = entry["outcome"] or {}
    return max(int(entry["last_index"]), int(outcome.get("last_index", 0)))


def declare_check(  # noqa: PLR0913 (what is declared, each by name)
    run_dir: Path,
    generation: int,
    battles: tuple[int, int],
    *,
    campaign_commit: str,
    team_dataset_hash: str,
    now: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Write which model plays which battles (first and last, both included), before it plays
    them; what the command prints."""
    config = _run_config(run_dir)
    first, last = battles
    for value, digits, what in (
        (campaign_commit, 40, "--campaign-commit is a full commit"),
        (team_dataset_hash, 64, "--team-dataset-hash is a SHA-256"),
    ):
        if len(value) != digits or value.strip("0123456789abcdef"):
            raise OwnModelCheckError(f"{what}: {digits} lowercase hex digits")
    rule = load_native_check_rule()
    backend = config.raw["generation"]["backends"][0]
    with layout.run_lock(run_dir):
        _begin(run_dir)
        state = _read(run_dir)
        if state["result"] is not None:
            raise OwnModelCheckError(f"a {state['result']['found']} is recorded already")
        if generation < rule["check_2"]["min_generation"]:
            raise OwnModelCheckError(
                f"the model is of generation {rule['check_2']['min_generation']} or later"
            )
        if not layout.generation_dir(run_dir, generation).is_dir():
            raise OwnModelCheckError(f"generation {generation} is not committed")
        allowed = rule["battle_ranges"]["check_2"]
        if not allowed["first"] <= first <= last <= allowed["last"]:
            raise OwnModelCheckError(
                f"the battles lie in {allowed['first']} to {allowed['last']}, which no other "
                "campaign plays"
            )
        # A range that was declared may have been looked at: another try plays other battles.
        used = max((_last_played(entry) for entry in state["declared"]), default=first - 1)
        if first <= used:
            raise OwnModelCheckError(f"battles up to {used} were declared before: start above them")
        entry = {
            "generation": generation,
            "first_index": first,
            "last_index": last,
            "rule_hash": sha256_hex(jcs(rule)),
            "campaign_commit": campaign_commit,
            "campaign_seed": fresh_seed(backend["backend_commit"], backend["backend_format"]),
            "team_dataset_hash": team_dataset_hash,
            "outcome": None,
        }
        state["declared"].append(entry)
        _write(run_dir, state, "declared", now())
        return entry


def drop_check(  # noqa: PLR0913 (what the journal note is asked for, each by name)
    run_dir: Path,
    first: int,
    why: str,
    journal: int,
    last_played: int | None = None,
    *,
    now: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Say why a declared range has no result and how far it was played (added battles too);
    what the command prints. Nobody can check either: the journal note is the operator's word."""
    _run_config(run_dir)
    if (last_played is None) != (why == "never-started"):
        raise OwnModelCheckError(
            "--last-index says how far the range was played: needed unless it never started"
        )
    allowed = load_native_check_rule()["battle_ranges"]["check_2"]["last"]
    with layout.run_lock(run_dir):
        _begin(run_dir)
        state = _read(run_dir)
        entry = next((e for e in state["declared"] if e["first_index"] == first), None)
        if entry is None:
            raise OwnModelCheckError(f"no declared range starts at battle {first}")
        if entry["outcome"] is not None:
            raise OwnModelCheckError(f"the range from battle {first} is accounted for already")
        if last_played is not None and not first <= last_played <= allowed:
            raise OwnModelCheckError(f"--last-index lies in {first} to {allowed}")
        played = {} if last_played is None else {"last_index": last_played}
        entry["outcome"] = {"found": "dropped", "why": why, "journal": journal, **played}
        _write(run_dir, state, "dropped", now())
        return dict(entry)


def open_declaration(run_dir: Path, generation: int) -> dict[str, Any]:
    """The newest range declared for this generation that nobody has accounted for. Only reads, so
    it also works beside the driver."""
    _run_config(run_dir)
    for entry in reversed(_read(run_dir)["declared"]):
        if entry["generation"] == generation and entry["outcome"] is None:
            return dict(entry)
    raise OwnModelCheckError(f"no open declaration names generation {generation}: declare-check")


def unaccounted(run_dir: Path) -> list[str]:
    """The declared ranges of which nobody has said what became of them."""
    return [
        f"{entry['first_index']} to {entry['last_index']}"
        for entry in _read(run_dir)["declared"]
        if entry["outcome"] is None
    ]


# -- the result ----------------------------------------------------------------------------------


def _mismatches(run_dir: Path, config: RunConfig, result: dict[str, Any]) -> list[str]:
    """What of the result is not this run's (its engine, pin, ledger and model)."""
    # Here: the progress evaluation it reads the pair with imports the driver.
    from areneon_ml.loop.pair_identity import (  # noqa: PLC0415
        PairIdentityError,
        pair_identity,
    )

    backend = config.raw["generation"]["backends"][0]
    generation = result["checkpoint"]["generation"]
    try:
        # A long run has deleted the generation's games by the time its check is recorded.
        identity = pair_identity(
            run_dir,
            generation,
            None,
            allow_pruned=True,
            allow_private=config.data_class == "private",
        )
    except (PairIdentityError, OSError) as error:
        raise OwnModelCheckError(f"generation {generation} cannot be read: {error}") from error
    record = read_record(
        layout.read_json(layout.generation_dir(run_dir, generation) / "records" / "battle.json")
    )
    own = {
        "engine": {
            **{key: backend[key] for key in ("backend_commit", "backend_format")},
            "admission_hash": backend["admission_hash"],
            "showdown_commit": record.manifest["showdown_commit"],
        },
        "checkpoint": {
            **identity["checkpoints"],
            **{
                key: identity.get(key)
                for key in ("policy_id", "run_config_hash", "encoder_version", "sheet_hash")
            },
        },
    }
    return [
        f"{part}.{key}"
        for part, facts in own.items()
        for key, value in facts.items()
        if result[part].get(key) != value
    ]


def shortfalls(result: dict[str, Any], rule: dict[str, Any]) -> list[str]:
    """Why a result without a difference is no pass: each floor and limit of the rule it misses."""
    check = rule["check_2"]
    steps = result["closed"]["steps"] + result["open"]["steps"]
    added = result["corpus"]["extra_steps"]
    out = []
    if steps < check["min_steps"]:
        out.append(f"{steps} compared steps, fewer than {check['min_steps']}")
    out += [
        f"{entry['steps']} steps of class {entry['id']}, fewer than {check['min_class_steps']}"
        for entry in result["classes"]
        if entry["steps"] < check["min_class_steps"]
    ]
    if added > check["max_extra_steps"]:
        out.append(f"{added} steps were added, more than {check['max_extra_steps']}")
    blocks = result["sheet_blocks"]
    if "sheet_hash" in result["checkpoint"]:
        if blocks["read"] == 0:
            out.append("the model reads the opponent sheet and read none")
        elif blocks["refused"] * _PPM > rule["max_refused_block_ppm"] * blocks["read"]:
            out.append(f"{blocks['refused']} of {blocks['read']} sheet blocks were refused")
    return out


def _declaration_of(
    state: dict[str, Any], result: dict[str, Any], rule: dict[str, Any]
) -> dict[str, Any]:
    corpus = result["corpus"]
    asked = {
        "generation": result["checkpoint"]["generation"],
        "first_index": corpus["first_index"],
        "last_index": corpus["declared_last_index"],
        **{
            key: corpus[key]
            for key in ("rule_hash", "campaign_commit", "campaign_seed", "team_dataset_hash")
        },
    }
    entry: dict[str, Any] | None = next(
        (
            entry
            for entry in state["declared"]
            if all(entry[key] == value for key, value in asked.items())
        ),
        None,
    )
    if entry is None:
        raise OwnModelCheckError(
            "no declaration of this run names this model, these battles, this rule and this "
            "campaign's commit, seed and dataset"
        )
    if corpus["last_index"] > rule["battle_ranges"]["check_2"]["last"]:
        raise OwnModelCheckError("the added battles leave the range of this check")
    return entry


def _pass_of(result: dict[str, Any], result_hash: str) -> dict[str, Any]:
    engine, checkpoint = result["engine"], result["checkpoint"]
    return {
        "result_hash": result_hash,
        **{key: engine[key] for key in ("backend_commit", "showdown_commit", "admission_hash")},
        **{key: checkpoint[key] for key in ("generation", "preview", "battle")},
        **{key: result["closed"][key] + result["open"][key] for key in ("battles", "steps")},
    }


def record_check(
    run_dir: Path, path: Path, *, now: Callable[[], float] = time.time
) -> dict[str, Any]:
    """Record a result file; what the command prints. A refusal is an ``OwnModelCheckError`` or
    the contract's ``NativeCheckResultError``, and counts as no result."""
    config = _run_config(run_dir)
    if is_private_run(config.raw):
        assert_owner_start(config.raw, run_dir.absolute())
    rule = load_native_check_rule()
    result = read_native_check_result_text(path.read_text(encoding="utf-8"))
    result_hash = sha256_hex(jcs(result))
    with layout.run_lock(run_dir):
        _begin(run_dir)
        state = _read(run_dir)
        wrong = _mismatches(run_dir, config, result)
        if wrong:
            raise OwnModelCheckError(f"the result is not of this run: {', '.join(wrong)}")
        entry = _declaration_of(state, result, rule)
        # A difference counts however short the campaign was.
        differs = result["differing_battles"] > rule["check_2"]["max_differences"]
        missed = [] if differs else shortfalls(result, rule)
        outcome = {"result_hash": result_hash, "last_index": result["corpus"]["last_index"]}
        if missed:
            # Not a result, but what became of the range: it ran, and it found no difference.
            if entry["outcome"] is None or entry["outcome"]["found"] in {"dropped", "short"}:
                entry["outcome"] = {"found": "short", **outcome}
                _write(run_dir, state, "recorded", now())
            raise OwnModelCheckError(f"no pass: {'; '.join(missed)}")
        before = state["result"]
        if before is not None and before["result_hash"] != result_hash:
            if before["found"] == "difference":
                raise OwnModelCheckError("a difference is recorded, and no later result lifts it")
            if not differs:
                raise OwnModelCheckError("another pass is recorded already")
        found = "difference" if differs else "pass"
        if found == "pass" and (entry["outcome"] or {}).get("found") == "dropped":
            raise OwnModelCheckError("this range was dropped: another try plays other battles")
        entry["outcome"] = {"found": found, **outcome}
        state["result"] = {
            "found": found,
            "result_hash": result_hash,
            **({} if differs else {"pass": _pass_of(result, result_hash)}),
        }
        directory = run_dir / SUMMARY_DIR
        directory.mkdir(exist_ok=True)
        layout.write_atomic(directory / RESULT, native_check_result_text(result).encode("utf-8"))
        # The state first: after a crash in between, this command or the driver logs the event.
        _write(run_dir, state, "recorded", now())
        newest = layout.latest_complete(run_dir)
        assert newest is not None  # the model's generation is committed
        hold_to_check(run_dir, config, newest.generation, now=now)
        return {
            "found": found,
            "result_hash": result_hash,
            # An overdue run needs the owner's switch as well (``switch-backend``).
            "overdue": "check_overdue" in open_causes(read_run_log(run_dir)),
        }
