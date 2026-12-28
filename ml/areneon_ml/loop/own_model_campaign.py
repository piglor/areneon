"""``python -m areneon_ml.loop.own_model_campaign``: the battles of the check of a run's native
engine with the run's own model, and their result file (``docs/training-run.md``).

``declare-check`` said which generation plays which battles. This command plays exactly those, each
on Showdown and on the native engine, adds battles when too few steps were compared (up to the
rule's limit), and writes ``result.json``. ``record-check`` reads that file into the run.

It only reads the run directory, so it may play beside the training. Everything is written to
``<run-dir>.check-<first battle>/``. It can be stopped and started again with the same command:
whole battles are kept. A difference between the engines does not end it: a result has to account
for every declared battle, and all differences are revoked together.

Exit status: 0 the result is a pass, 1 it is none (a difference, or too few steps), 2 the request is
wrong, 3 not finished: the same command goes on. After 0 and 1 the result has to be recorded.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from areneon_contracts.backend_admission import fresh_seed
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import (
    NativeCheckResultError,
    read_native_check_result_text,
)

from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.loop import layout
from areneon_ml.loop.native_check_rule import NativeCheckRuleError, load_native_check_rule
from areneon_ml.loop.own_model_check import (
    OwnModelCheckError,
    open_declaration,
    shortfalls,
)
from areneon_ml.loop.pair_campaign import (
    LOGS,
    POLL_SECONDS,
    STATE,
    STEPS_MARGIN,
    CampaignError,
    Commands,
    Host,
    Job,
    Pair,
    Player,
    Shards,
    cut_torn_lines,
    ended_by_signals,
    hours,
    installed_node,
    locked,
    native_facts,
    positive,
    processes_of,
    refuse_changed_rule,
    wait_for_left,
)
from areneon_ml.loop.pair_identity import PairIdentityError, pair_identity
from areneon_ml.loop.run_limits import is_secret
from areneon_ml.private.owner_session import OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError, assert_private_root
from areneon_ml.private.private_run import is_private_run
from areneon_ml.private.start_permit import assert_owner_start

FORMAT = "own-model-campaign/1"
RESULT = "result.json"
#: Exit codes, as ``pair_campaign``'s.
DONE, FAILED, WRONG, UNFINISHED = 0, 1, 2, 3


def checkout_commit(root: Path = REPO) -> str:
    """The commit this checkout is at; one with changed files is refused."""

    def git(*words: str) -> str:
        done = subprocess.run(
            ["git", *words], cwd=root, capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            raise CampaignError("this is no git checkout, so its commit is not known")
        return done.stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise CampaignError("the checkout has changed files: the battles would be of no commit")
    return git("rev-parse", "HEAD")


def run_facts(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The engine the run started with and its team dataset."""
    config = layout.read_json(run_dir / layout.CONFIG)
    return config["generation"]["backends"][0], config["team_dataset"]


def on_real_teams(run_dir: Path) -> bool:
    """Whether the run's networks learned on real teams. Then its owner has allowed this command
    (for their own teams), and everything it writes is for them only, beside the run."""
    config = layout.read_json(run_dir / layout.CONFIG)
    if is_private_run(config):
        assert_owner_start(config, run_dir)
    elif config.get("public_teams") is None:
        return False
    assert_private_root(run_dir)
    os.umask(0o077)
    return True


def battles_to_add(
    played: Mapping[int, Mapping[str, Any]], last: int, rule: Mapping[str, Any]
) -> int:
    """How many battles the result still needs above those ``played``; 0 when it has enough steps,
    or when the rule allows no more. ``last`` is the last declared battle."""
    check = rule["check_2"]
    steps = sum(b["steps"] for b in played.values())
    if steps == 0 or any(b["differs"] for b in played.values()):
        return 0  # a difference counts however few steps there are
    added = sum(b["steps"] for i, b in played.items() if i > last)
    seen: collections.Counter[str] = collections.Counter()
    for battle in played.values():
        seen.update(battle["classes"])
    missing = float(check["min_steps"] - steps)
    for name in rule["classes"]:
        lacks = check["min_class_steps"] - seen[name]
        if lacks > 0:  # by its share so far; one that was never seen takes all that is allowed
            missing = max(missing, lacks * steps / seen[name] if seen[name] else math.inf)
    if missing <= 0:
        return 0
    mean = steps / len(played)
    # The limit is on steps, and only battles can be asked for: the margin keeps below it.
    room = math.floor((check["max_extra_steps"] - added) / STEPS_MARGIN / mean)
    wanted = room if math.isinf(missing) else math.ceil(missing * STEPS_MARGIN / mean)
    free = int(rule["battle_ranges"]["check_2"]["last"]) - max(played)
    return max(0, int(min(wanted, room, free)))


def class_names(
    path: Path = REPO / "config/differential/battle-interaction-classes.v1.json",
) -> list[str]:
    return [entry["id"] for entry in json.loads(path.read_text(encoding="utf-8"))["classes"]]


def check_job(commands: Commands, facts: Mapping[str, Any], first: int, end: int) -> Job:
    """The command that judges nothing and counts everything: the result of battles ``first`` to
    ``end - 1``."""
    shards = sorted((commands.out / "shards").glob("shard-*.jsonl"))
    played = list(commands.battles("shards", 0, first, end).command)
    at = played.index("shard")
    played[at] = "check"
    for option, value in (
        ("--shard", None),
        ("--refusals", None),  # the result asks the engine itself
        ("--out", str(commands.out / LOGS / RESULT)),
    ):
        place = played.index(option)
        played[place : place + 2] = [] if value is None else [option, value]
    more = (
        "--shards", ",".join(map(str, shards)), "--declared-last", str(facts["last_index"]),
        "--campaign-commit", facts["campaign_commit"], "--admission-hash", facts["admission_hash"],
    )  # fmt: skip
    return Job("check", (*played, *more))


def open_state(out: Path, settings: Mapping[str, Any], end: int) -> dict[str, Any]:
    """The state an earlier start left, or a new one. ``end`` is the first battle not declared."""
    if not (out / STATE).exists():
        if any(out.glob("shards/*.jsonl")):
            raise CampaignError(f"{STATE} is missing beside battles of this check")
        return {"format": FORMAT, "settings": dict(settings), "used_ms": 0, "end": end}
    state = layout.read_json(out / STATE)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise CampaignError(f"{STATE} is not that of such a check")
    if state["settings"] != settings:
        raise CampaignError(
            "this check was started with other settings, another commit or native module"
        )
    return state


def play(
    player: Player, commands: Commands, declared: Mapping[str, Any], rule: Mapping[str, Any]
) -> None:
    """The declared battles, then more while the rule asks for them and allows them."""
    state, first = player.state, declared["first_index"]
    player.play([commands.refusals()])
    while True:
        every = [commands.battles("shards", k, first, state["end"]) for k in range(commands.shards)]
        player.play(every)
        played = player.shards.of(player.out / "shards")
        steps = sum(b["steps"] for b in played.values())
        player.say(f"{len(played)} battles, {steps} compared steps.")
        more = battles_to_add(played, declared["last_index"], rule)
        if more == 0:
            return
        player.say(f"Too few steps for the rule: {more} battles are added.")
        state["end"] += more
        player.save()


def verdict(file: Path, rule: dict[str, Any], say: Callable[[str], None]) -> int:
    """What the result says under the rule; ``record-check`` decides again when it records it."""
    result = read_native_check_result_text(file.read_text(encoding="utf-8"))
    differs = result["differing_battles"] > rule["check_2"]["max_differences"]
    missed = [] if differs else shortfalls(result, rule)
    if differs:
        say(f"THE ENGINES DIFFER in {result['differing_battles']} battles.")
    for why in missed:
        say(f"NO PASS: {why}")
    if not (differs or missed):
        say("PASS: no difference, and enough steps.")
    say(f"Stop the driver and record it: record-check --result {file}")
    return FAILED if differs or missed else DONE


def run(
    args: argparse.Namespace, say: Callable[[str], None], poll: float, *, any_rule: bool
) -> int:
    if any(value and is_secret(name) for name, value in os.environ.items()):
        raise CampaignError("a credential is set in the environment; this command needs none")
    if not any_rule:
        refuse_changed_rule()
    run_dir = args.run_dir.resolve()
    real = on_real_teams(run_dir)
    record = load_native_check_rule()
    declared = open_declaration(run_dir, args.generation)
    backend, dataset = run_facts(run_dir)
    node = args.node or installed_node()
    native = native_facts(node)
    here = {
        "rule_hash": sha256_hex(jcs(record)),
        "campaign_commit": checkout_commit(),
        "campaign_seed": fresh_seed(native["fork_commit"], backend["backend_format"]),
        "team_dataset_hash": dataset["dataset_hash"],
    }
    wrong = [name for name, value in here.items() if declared[name] != value]
    if wrong or native["fork_commit"] != backend["backend_commit"]:
        raise CampaignError(
            "what was declared is not what this checkout plays: " + ", ".join(wrong or ["engine"])
        )
    identity = pair_identity(
        *(run_dir, args.generation, None, args.engine_data), allow_pruned=True, allow_private=real
    )
    first, last = declared["first_index"], declared["last_index"]
    out: Path = run_dir.with_name(f"{run_dir.name}.check-{first}")
    (out / LOGS).mkdir(parents=True, exist_ok=True)
    with locked(out):
        wait_for_left(out)
        before = layout.read_json(out / STATE) if (out / STATE).exists() else None
        processes = processes_of(before, args.processes)
        settings = {
            "policy_id": identity["policy_id"],
            "native_sha256": native["native_sha256"],
            "processes": processes,
            "last_index": last,
            **here,
        }
        state = open_state(out, settings, last + 1)
        host = Host(
            node,
            args.python.absolute(),
            native,
            args.engine_data.resolve(),
            (REPO / dataset["path"]).resolve(),
        )
        pair = Pair(run_dir, args.generation, None, identity, real_teams=real)
        commands = Commands(pair, host, out, processes)
        shards = Shards(lambda index: say(f"THE ENGINES DIFFER in battle {index}. It plays on."))
        player = Player(out, processes, state, say, args.max_hours, poll, shards)
        facts = declared | {"admission_hash": backend["admission_hash"]}
        rule = record | {"classes": class_names()}
        if not (out / RESULT).exists():
            player.save()
            try:
                with ended_by_signals():
                    play(player, commands, declared, rule)
                    cut_torn_lines(out)
                    player.play([check_job(commands, facts, first, state["end"])])
            except CampaignError as error:
                if error.state is None:
                    raise
                say(f"own_model_campaign: {error}")
                say("NOT FINISHED: the same command goes on from here.")
                return UNFINISHED
            (out / LOGS / RESULT).replace(out / RESULT)
        return verdict(out / RESULT, record, say)


def main(
    argv: Sequence[str] | None = None, *, poll: float = POLL_SECONDS, any_rule: bool = False
) -> int:
    """``any_rule`` is for tests alone and no option: it takes a rule that is not committed."""
    parser = argparse.ArgumentParser(prog="python -m areneon_ml.loop.own_model_campaign")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True, help="the declared one")
    parser.add_argument(
        "--engine-data", type=Path, required=True, help="the table the run was trained with"
    )
    parser.add_argument("--max-hours", type=hours, help="stop when this much is used, in all")
    parser.add_argument(
        "--processes", type=positive, help="battles at once (default: half the processors)"
    )
    parser.add_argument("--node", help="default: the one the run-host setup installed")
    parser.add_argument("--python", type=Path, default=REPO / ".venv/bin/python")
    args = parser.parse_args(argv)

    def say(text: str) -> None:
        print(text, flush=True)

    try:
        return run(args, say, poll, any_rule=any_rule)
    except (
        CampaignError,
        NativeCheckResultError,
        NativeCheckRuleError,
        OwnerSessionError,
        OwnModelCheckError,
        PairIdentityError,
        PrivateRootError,
        layout.RunDirError,
        OSError,
    ) as error:
        say(f"own_model_campaign: {error}")
        return WRONG


if __name__ == "__main__":
    sys.exit(main())
