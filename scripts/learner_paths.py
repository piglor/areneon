"""Two questions about the learner on one GPU (standard library only).

`notebooks/learner-paths.ipynb` clones the repository at a pinned commit and imports this module before anything of the
project is installed. It uses `scripts/speed_test.py` for the pins, the install, the training loop and its figures, and adds the
steps and the rules of `config/experiments/learner-paths-one-gpu.json`, which are fixed before any run:

* the learner that shares its parts against today's, on the games of one played generation (`scripts/learner_path_check.py`);
* the training loop with and without the early loader, in alternating order.

Synthetic data only; the networks are deleted at the end.
"""

# ruff: noqa: E501  (prose comments and rule messages read better unwrapped)
from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scripts import native_profile as base
from scripts import speed_test as st
from scripts import two_units as tu

Refused = base.Refused

FORMAT = "learner-paths-result/1"
DECLARATION = "config/experiments/learner-paths-one-gpu.json"
CHECK = "scripts/learner_path_check.py"
#: Every directory made here is named `.tmp/speed-test-<PREFIX>...` (the speed test's stages are used).
PREFIX = "learner-paths-"
#: A smoke's runs have this share of the games.
SMOKE_SHARE = 4
#: And a small early loader: the loop refuses to play when what it keeps free for its parts does not fit the memory, and
#: a CI runner has 16 GB.
SMOKE_EARLY_LOAD = {"early_load_workers": 1, "early_load_mb": 512}
#: The loop's own setting for the learner's store (`speed_test.checkpoint_step`).
RESIDENT_MB = 4096
#: How long the check may go on after its own time limit, to finish what runs and to print its answer.
ANSWER_SECONDS = 120
YES, NO, OPEN = "yes", "no", "not decided"
#: How often the check times each side's fastest setting on all games.
FINALS = 2


def declaration(root: Path) -> dict[str, Any]:
    return st.read_json(root / DECLARATION)


def smoke(declared: Mapping[str, Any]) -> dict[str, Any]:
    """The same steps with a quarter of the games, for a check of the whole notebook."""
    out: dict[str, Any] = json.loads(json.dumps(declared))
    out["games"] //= SMOKE_SHARE
    out.update(SMOKE_EARLY_LOAD)
    for step in out["steps"].values():
        step["expected_minutes"] = 1
    return out


def early_options(declared: Mapping[str, Any]) -> tuple[str, ...]:
    """The loop's options for the early loader; without a declared memory limit the loop's own one holds."""
    options: tuple[str, ...] = ("--early-load-workers", str(declared["early_load_workers"]))
    if "early_load_mb" in declared:
        options += ("--early-load-mb", str(declared["early_load_mb"]))
    return options


def limited(step: base.Step, seconds: float) -> base.Step:
    """The step under a time limit of its own: what still runs then is stopped, and the failure says so."""
    return replace(step, argv=("timeout", "--kill-after=30", str(max(1, int(seconds))), *step.argv))


def check_step(root: Path, stage: st.Stage, sizes: Sequence[int], seconds: float) -> base.Step:
    """The comparison of both learners on the second generation of a finished run; it changes nothing in the run. What
    would take longer than `seconds` it leaves out and names."""
    loop = st.checkpoint_step(stage)
    argv = [loop.argv[0], CHECK, "--run-dir", str(stage.ctx.run_dir)]
    argv += ["--engine-data", str(base.engine_data(root)), "--generation", "2"]
    argv += ["--micro-batches", ",".join(map(str, sizes)), "--seconds", str(int(seconds))]
    argv += ["--load-processes", str(max(1, (os.cpu_count() or 1) // 2))]
    if stage.held:  # there is a GPU, and the loop's learner has a store on it
        argv += ["--resident-mb", str(RESIDENT_MB)]
    env = {**loop.env, "PYTHONPATH": f"{root}:{root / 'ml'}"}
    return base.Step("today's learner against shared parts", tuple(argv), str(root), env)


def last_json(log: Path) -> dict[str, Any]:
    """The answer a program printed as one line of JSON, after whatever else it said."""
    lines = [line for line in log.read_text(errors="replace").splitlines() if line.startswith("{")]
    if not lines:
        raise Refused(f"{log.name} holds no answer")
    found: dict[str, Any] = json.loads(lines[-1])
    return found


# ---- the steps of a session ----


@dataclass
class Session:
    root: Path
    declared: Mapping[str, Any]
    store: st.Store
    installed: st.Installed | None = None
    config: Mapping[str, Any] | None = None
    deadline: float = math.inf
    cpu: bool = False
    small: bool = False
    clock: Callable[[], float] = time.monotonic

    def stage(self, name: str) -> st.Stage:
        if self.installed is None or self.config is None:
            raise Refused("nothing is installed yet")
        unit = {"games": self.declared["games"], "run_key": self.declared["run_key"]}
        config = tu.with_games(self.config, unit, cpu=self.cpu)  # every run plays the same games
        plan = st.read_json(self.root / st.PLAN)
        return st.make_stage(
            self.root, f"{PREFIX}{name}", config, plan, self.installed, cpu=self.cpu
        )

    def _left(self) -> float:
        return self.deadline - self.clock()

    def loop(self, name: str) -> dict[str, Any]:
        """Two generations of the training loop, with or without the early loader."""
        stage = self.stage(name)
        run = st.logged(stage.ctx.run_dir.parent / st.TRAINING_LOG)
        extra: tuple[str, ...] = ()
        if self.declared["steps"][name]["early_load"]:
            extra = early_options(self.declared)

        def with_extra(step: base.Step) -> str:
            return run(self._limited(replace(step, argv=(*step.argv, *extra))))

        return st.train(stage, with_extra)

    def _limited(self, step: base.Step) -> base.Step:
        return step if math.isinf(self.deadline) else limited(step, self._left())

    def paths(self, _name: str) -> dict[str, Any]:
        """Both learners on the games of the first run. The check prints its answer also when an error or the time limit
        ends it; that answer then counts, with the reason beside it."""
        stage = self.stage("plain-1")
        log = stage.ctx.run_dir.parent / "paths" / st.TRAINING_LOG
        log.unlink(missing_ok=True)  # an earlier try's answer is not this one's
        rule = self.declared["steps"]["paths"]
        sizes = self.declared["shared_parts"]["sizes"]
        seconds = max(1.0, min(60 * rule["most_minutes"], self._left() - ANSWER_SECONDS))
        step = limited(check_step(self.root, stage, sizes, seconds), seconds + ANSWER_SECONDS)
        try:
            st.logged(log)(step)
        except st.CommandFailed as error:
            try:
                return {**last_json(log), "stopped": str(error)}
            except (Refused, ValueError):
                raise error from None
        return last_json(log)

    def _expected_seconds(self, name: str) -> float:
        """The declared time of a step, stretched by how much longer than declared the steps before it took here."""
        steps = self.declared["steps"]
        ratios = [
            done["step_seconds"] / (60 * steps[other]["expected_minutes"])
            for other in self.declared["order"]
            if (done := self.store.load(other)) is not None
        ]
        return float(60 * steps[name]["expected_minutes"] * max([1.0, *ratios]))

    def _refusal(self, name: str) -> str | None:
        if name == "paths" and self.store.load("plain-1") is None:
            return "left out: the run whose games it needs has no result"
        if self._expected_seconds(name) > self._left():
            return "left out: it would pass the time limit"
        return None

    def run(self, name: str) -> None:
        """Plays a step and saves it; one that fails is saved with its reason, and the next one still runs."""
        if self.store.load(name) is not None:
            print(f"{name}: already finished")
            return
        void = self._refusal(name)
        if void is not None:
            if self.store.load(f"void-{name}") is None:  # else it says what went wrong before
                self.store.save(f"void-{name}", {"void": void})
            print(f"{name}: {void}")
            return
        print(f"{name}: about {math.ceil(self._expected_seconds(name) / 60)} minutes", flush=True)
        started = self.clock()
        try:
            done = (self.paths if name == "paths" else self.loop)(name)
        except (st.CommandFailed, OSError, LookupError, ValueError, Refused) as error:
            cut = self._left() <= 0
            why = "cut off at the time limit" if cut else f"{type(error).__name__}: {error}"
            facts = {"void": st.shortened(why), "last_output": getattr(error, "last", "")}
            self.store.save(f"void-{name}", facts)
            print(f"{name}: NO RESULT, {facts['void']}", flush=True)
            return
        finally:
            st.stop_leftovers(self.root)  # nothing of a step may stay on the card for the next one
        (self.store.directory / f"void-{name}.json").unlink(missing_ok=True)
        self.store.save(name, {**done, "step_seconds": round(self.clock() - started, 1)})
        print(f"{name}: finished after {(self.clock() - started) / 60:.0f} minutes", flush=True)

    def run_all(self) -> None:
        for name in self.declared["order"]:
            self.run(name)

    @property
    def finished(self) -> bool:
        return all(self.store.load(name) is not None for name in self.declared["order"])


# ---- the reading ----


def _settings(ran: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    """The lasting (last) update's times of each path and micro-batch, with the most memory allocated and reserved."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for update in ran:
        if not update.get("seconds"):
            continue  # it ran out of memory: the block says so
        found = out.setdefault((update["path"], update["micro_batch"]), {"seconds": []})
        found["seconds"].append(update["seconds"][-1])
        for key in ("allocated_mib", "reserved_mib"):
            if key in update:
                found[key] = max(found.get(key, 0), update[key])
    return out


def _named(setting: tuple[str, int], found: Mapping[str, Any]) -> dict[str, Any]:
    return {"path": setting[0], "micro_batch": setting[1], **found}


def read_paths(declared: Mapping[str, Any], check: Mapping[str, Any]) -> dict[str, Any]:
    """The first question's answer with each condition: true, false, or None when it was not measured."""
    rule = declared["shared_parts"]
    settings = _settings(check.get("finals", {}).get("ran", []))
    shared = {key: found for key, found in settings.items() if key[0] == "shared"}
    today = {key: found for key, found in settings.items() if key[0] != "shared"}
    holds: dict[str, bool | None] = dict.fromkeys(("faster", "repeats", "memory", "agrees"))
    out: dict[str, Any] = {"answer": OPEN, "holds": holds}
    if shared and today:
        ours = min(shared, key=lambda key: statistics.fmean(shared[key]["seconds"]))
        theirs = min(today, key=lambda key: statistics.fmean(today[key]["seconds"]))
        out["shared"], out["today"] = _named(ours, shared[ours]), _named(theirs, today[theirs])
        slowest = max(shared[ours]["seconds"])
        fastest = min(second for found in today.values() for second in found["seconds"])
        out["time_permille"] = round(1000 * slowest / fastest)
        if len(shared[ours]["seconds"]) == len(today[theirs]["seconds"]) == FINALS:
            holds["faster"] = slowest * 1000 <= rule["faster_permille"] * fastest
        if "reserved_mib" in shared[ours] and "reserved_mib" in today[theirs]:
            holds["memory"] = shared[ours]["reserved_mib"] <= today[theirs]["reserved_mib"]
    repeat = check.get("repeat", {})
    if "step" in repeat and "update_shared" in repeat and "not_repeatable" in check:
        same = repeat["step"] is True and repeat["update_shared"] is True
        holds["repeats"] = same and not check["not_repeatable"]
    near = {
        name: found["shared"]["gradient_apart"]
        <= rule["gradient_times"] * found["other_micro_batch"]["gradient_apart"]
        for name, found in check.get("agreement", {}).items()
    }
    if False in near.values():
        holds["agrees"] = False
    elif {"widest", "narrowest"} <= near.keys():
        holds["agrees"] = True
    # today's learner may have a faster setting than the ones there was time for
    untried = [name for name in check.get("left_out", []) if "shared" not in name]
    if untried:
        out["not_tried_for_today"] = untried
    if False in holds.values():
        out["answer"] = NO
    elif None not in holds.values() and not untried:
        out["answer"] = YES
    return out


def read_early(
    declared: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The second question's answer, from the second generation of each run."""
    rule = declared["early_load"]
    seen = {
        name: {
            key: run["generations"][-1]["seconds"].get(key)
            for key in ("play", "load", "train", "wall")
        }
        for name, run in runs.items()
    }
    pairs = [
        (plain, early) for plain, early in declared["pairs"] if plain in seen and early in seen
    ]
    out: dict[str, Any] = {"answer": OPEN, "seconds": seen, "pairs": len(pairs)}
    # how many Episodes the option had ready, of all: one that took nothing is the same run as without it
    ready: dict[str, list[int] | None] = {}
    for _, early in pairs:
        took = runs[early]["generations"][-1].get("early_load")
        ready[early] = None if took is None else [took["used"], took["episodes"]]
    out["ready"] = ready
    if not pairs:
        return out

    def both(name: str) -> float:
        return float(seen[name]["play"] + seen[name]["load"])

    def mean(names: Sequence[str], key: str) -> float:
        return statistics.fmean(seen[name][key] for name in names)

    plains, earlies = [plain for plain, _ in pairs], [early for _, early in pairs]
    out["load_saved_seconds"] = round(mean(plains, "load") - mean(earlies, "load"), 1)
    play = 1000 * mean(earlies, "play") / mean(plains, "play")
    out["play_permille"] = round(play)
    if len(pairs) < len(declared["pairs"]):
        return out
    spreads = [
        1000 * max(seen[n]["play"] for n in kind) / min(seen[n]["play"] for n in kind)
        for kind in (plains, earlies)
    ]
    out["same_kind_permille"] = round(max(spreads))
    if max(spreads) > rule["same_kind_permille"]:
        return out
    if any(
        took is None or took[0] * 1000 < rule["ready_permille"] * took[1] or not took[1]
        for took in ready.values()
    ):
        return out
    shorter = all(both(early) < both(plain) for plain, early in pairs)
    out["answer"] = YES if shorter and play <= rule["play_permille"] else NO
    return out


def block(session: Session) -> dict[str, Any]:
    """Everything the notebook prints, from what the results directory holds. The rules come first."""
    declared, order = session.declared, session.declared["order"]
    steps = {name: done for name in order if (done := session.store.load(name)) is not None}
    without = {
        name: done
        for name in order
        if name not in steps and (done := session.store.load(f"void-{name}")) is not None
    }
    questions = {
        name: {"question": declared[name]["question"], "rule": declared[name]["rule"]}
        for name in ("shared_parts", "early_load")
    }
    if "paths" in steps:
        questions["shared_parts"] |= read_paths(declared, steps["paths"])
    else:
        questions["shared_parts"] |= {"answer": OPEN}
    loops = {name: done for name, done in steps.items() if name != "paths"}
    questions["early_load"] |= read_early(declared, loops)
    return {
        "format": FORMAT,
        "smoke": session.small,
        "finished": session.finished,
        "questions": questions,
        "games": declared["games"],
        "note": "Fewer games than a real generation, so that everything fits into one session. The two learners are compared on the same games.",
        "steps": steps,
        "without_result": without,
    }


def headline(result: Mapping[str, Any]) -> str:
    """The two answers in plain lines."""
    shared, early = (result["questions"][name] for name in ("shared_parts", "early_load"))
    lines = [f"1. {shared['question']} {shared['answer'].upper()}."]
    if "time_permille" in shared:
        lines.append(
            f"   Its slowest lasting update took {shared['time_permille'] / 10:.0f}% of the time of today's fastest one."
        )
    lines += [
        f"   {name}: {'not measured' if held is None else 'holds' if held else 'DOES NOT HOLD'}"
        for name, held in shared.get("holds", {}).items()
    ]
    if "not_tried_for_today" in shared:
        lines.append(
            f"   Today's learner was not tried in every setting, for want of time: {', '.join(shared['not_tried_for_today'])}."
        )
    lines.append(f"2. {early['question']} {early['answer'].upper()}.")
    if "play_permille" in early:
        lines.append(
            f"   {early['load_saved_seconds']} seconds of load saved for each generation of this size; play took "
            f"{early['play_permille'] / 10:.0f}% of its time without it ({early['pairs']} pair(s))."
        )
        lines += [
            f"   {name}: {'no record of what was ready early' if took is None else f'{took[0]} of {took[1]} Episodes were ready early'}."
            for name, took in early["ready"].items()
        ]
    if result["smoke"]:
        lines.append("THIS WAS A SMOKE: its few games say nothing about either.")
    return "\n".join(lines)


def clean(root: Path) -> list[str]:
    """Deletes the networks, the games and everything else the steps made."""
    return base.delete_weights(sorted((root / ".tmp").glob(f"speed-test-{PREFIX}*")))
