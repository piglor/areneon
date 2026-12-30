"""The watchdog: each stop fires at its generation and not before, and a good run is left alone."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.inspector import collapse_check
from areneon_ml.inspector.checkpoint_health import Alarm, HealthError, Report, RoleReport
from areneon_ml.loop import layout, prune, refused_games, watchdog
from areneon_ml.loop.left_behind import Started
from areneon_ml.loop.metrics import metrics_path
from areneon_ml.loop.plateau import Plateau
from areneon_ml.loop.prune import Pruner
from areneon_ml.loop.run_limits import INSTALLED

from tests.ml.inspector.test_checkpoint_health import write_run
from tests.ml.loop.test_run_limits import CONFIG, limits, write

GOOD = {"battle": {"clip_fraction": 0.1, "approx_kl": 0.01}, "preview": {"clip_fraction": 0.9}}


def alarmed(*found: str) -> Report:
    """A fresh run's report with these alarms, each as ``role: check``."""
    named = [Alarm(role, check, "collapsed") for role, check in (a.split(": ") for a in found)]
    return Report(1, 0, False, (RoleReport("both", 2, 0.1, None, 0.1, None, None, tuple(named)),))


def report_of(*, alarm: bool = False, warm: bool = False) -> Report:
    alarms = (Alarm("preview", "state_spread", "collapsed"),) if alarm else ()
    role = RoleReport("preview", 2, 0.1, None, 0.1, None, None, alarms)
    return Report(1, 0, warm, (role,))


def commit(  # noqa: PLR0913
    run: Path,
    generation: int,
    *,
    report: dict[str, Any] | None = None,
    forfeits: int = 0,
    seconds: int = 100,
    metrics: bool = True,
) -> None:
    folder = layout.generation_dir(run, generation)
    write(folder / "train-report.json", report or GOOD)
    write(folder / "generation.json", {"forfeits": forfeits, "games": [{}] * 100})
    write(folder / layout.MANIFEST, {"files": {}})
    if metrics:
        phases = {"play": seconds * 900, "train": seconds * 100}
        write(metrics_path(run, generation), {"phase_ms": phases})


def judge(tmp: Path, check: Callable[[Path, int], Report] | None = None, **change: object) -> Any:
    found = check or (lambda run, generation: report_of())
    return watchdog.Judge(tmp / "run", limits(tmp, **change), found)


def over(**battle: float) -> dict[str, Any]:
    return {"battle": GOOD["battle"] | battle}


def test_a_run_under_every_limit_is_never_stopped(tmp_path: Path) -> None:
    found = judge(tmp_path)
    assert found.judge() is None
    for g in range(1, 6):
        commit(tmp_path / "run", g, forfeits=2, seconds=130)
        assert found.judge() is None
        assert found.done == g


@pytest.mark.parametrize("name", ["clip_fraction", "approx_kl"])
def test_a_large_update_stops_only_after_three_in_a_row(tmp_path: Path, name: str) -> None:
    found, run = judge(tmp_path), tmp_path / "run"
    for g, report in enumerate([over(**{name: 0.4})] * 2 + [GOOD] + [over(**{name: 0.4})] * 2, 1):
        commit(run, g, report=report)
        assert found.judge() is None
    commit(run, 6, report=over(**{name: 0.4}))
    assert found.judge() == watchdog.Stop(name, 6)


def test_a_loss_that_is_not_a_number_stops_at_once(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1, report=over(policy_loss=float("nan")))
    assert judge(tmp_path).judge() == watchdog.Stop("non_finite_loss", 1)


def test_more_forfeits_than_the_limit_stop_the_run(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1, forfeits=3)
    assert judge(tmp_path).judge() == watchdog.Stop("forfeits", 1)


def test_only_the_declared_generation_is_held_to_the_predicted_time(tmp_path: Path) -> None:
    found, run = judge(tmp_path), tmp_path / "run"
    commit(run, 1, seconds=500)
    assert found.judge() is None
    commit(run, 2, seconds=131)
    assert found.judge() == watchdog.Stop("calibration", 2)


def test_a_generation_waits_for_its_metrics_and_lost_ones_are_made_up_for_by_the_next(
    tmp_path: Path,
) -> None:
    found, run = judge(tmp_path), tmp_path / "run"
    commit(run, 1)
    commit(run, 2, metrics=False)
    assert found.judge() is None
    assert found.done == 1
    commit(run, 3, seconds=131)
    assert found.judge() == watchdog.Stop("calibration", 3)
    assert (found.missed, found.calibrated) == (1, True)
    assert any("no metrics" in note for note in found.notes)


def test_a_calibration_that_cannot_be_made_twice_stops_the_run(tmp_path: Path) -> None:
    found, run = judge(tmp_path), tmp_path / "run"
    for g in (1, 2, 3):
        commit(run, g, metrics=False)
    commit(run, 4)
    assert found.judge() == watchdog.Stop("calibration_unchecked", 3)


@pytest.mark.parametrize("name", ["train-report.json", "generation.json"])
@pytest.mark.parametrize("text", [None, "{", "[]", "{}", '{"battle": 3, "forfeits": "x"}'])
def test_a_generation_whose_files_cannot_be_read_is_a_stop(
    tmp_path: Path, name: str, text: str | None
) -> None:
    run = tmp_path / "run"
    commit(run, 1)
    path = layout.generation_dir(run, 1) / name
    path.unlink() if text is None else path.write_text(text)
    found = judge(tmp_path)
    assert found.judge() == watchdog.Stop("unreadable_generation", 1)
    assert found.done == 1  # a start after the record was moved away does not meet it again


def test_a_collapsed_fresh_run_stops_at_generation_one(tmp_path: Path) -> None:
    seen: list[int] = []

    def check(run: Path, generation: int) -> Report:
        seen.append(generation)
        return report_of(alarm=True)

    found = judge(tmp_path, check)
    commit(tmp_path / "run", 1)
    assert found.judge() == watchdog.Stop("collapse", 1)
    assert found.judge() is None
    commit(tmp_path / "run", 2)
    found.judge()
    assert seen == [1]


FLAT, VALUE, BATTLE = "preview: state_spread", "preview: value_sd", "battle: value_sd"
#: The learning-rate pilot's rule, for a run whose last checked generation is the fourth.
TWICE = {"collapse_generations": [1, 2, 3, 4], "collapse_alarms_in_a_row": 2}


@pytest.mark.parametrize(
    ("said", "stopped"),
    [
        ([[FLAT], [], [], []], None),  # one alarm at generation 1 only: the run goes on
        ([[FLAT], [FLAT]], 2),
        ([[FLAT], [VALUE]], 2),  # any of the same network's alarms
        ([[BATTLE], [BATTLE]], 2),  # both networks are looked at
        ([[FLAT], [BATTLE], [FLAT], []], None),  # not the same network
        ([[FLAT], [], [FLAT], []], None),  # not in a row
        ([[], [], [], [FLAT]], 4),  # at the last one, one is enough
        ([[], [], [], [BATTLE]], 4),
        ([["battle: non_finite"]], 1),
    ],
)
@pytest.mark.parametrize("restarted", [False, True])
def test_two_alarms_in_a_row_or_one_at_the_end_stop_the_run(
    tmp_path: Path, said: list[list[str]], stopped: int | None, restarted: bool
) -> None:
    def check(run: Path, generation: int) -> Report:
        return alarmed(*said[generation - 1])

    found = judge(tmp_path, check, **TWICE)
    for generation in range(1, len(said) + 1):
        if restarted:  # a new watchdog knows no more than which generation was judged
            found = replace(judge(tmp_path, check, **TWICE), done=generation - 1)
        commit(tmp_path / "run", generation)
        stop = found.judge()
        want = watchdog.Stop("collapse", generation) if generation == stopped else None
        assert stop == want, generation
        reported = any(f"generation {generation}: " in note for note in found.notes)
        assert reported is bool(said[generation - 1])


def test_the_generations_to_check_may_stand_in_any_order(tmp_path: Path) -> None:
    found = judge(tmp_path, lambda run, g: alarmed(FLAT), collapse_generations=[3, 1])
    commit(tmp_path / "run", 1)
    assert found.judge() == watchdog.Stop("collapse", 1)


def test_an_alarm_whose_generation_before_cannot_be_checked_any_more_is_a_stop(
    tmp_path: Path,
) -> None:
    def check(run: Path, generation: int) -> Report:
        if generation == 1:
            raise HealthError("its stream was pruned")
        return alarmed(FLAT)

    found = replace(judge(tmp_path, check, **TWICE), done=1)
    commit(tmp_path / "run", 1)
    commit(tmp_path / "run", 2)
    assert found.judge() == watchdog.Stop("collapse_unchecked", 2)


@pytest.mark.parametrize("collapsed", [True, False])
def test_the_real_check_stops_a_collapsed_network_and_passes_its_healthy_twin(
    tmp_path: Path, collapsed: bool
) -> None:
    run = write_run(tmp_path, collapsed=collapsed)
    commit(run, 1)
    found = watchdog.Judge(run, limits(tmp_path))
    assert found.judge() == (watchdog.Stop("collapse", 1) if collapsed else None)
    assert any("ALARM preview" in note for note in found.notes) is collapsed


def test_a_warm_started_run_is_only_noted(tmp_path: Path) -> None:
    found = judge(tmp_path, lambda run, generation: report_of(alarm=True, warm=True))
    commit(tmp_path / "run", 1)
    assert found.judge() is None
    assert any("WARNING preview" in note for note in found.notes)


@pytest.mark.parametrize("error", [HealthError("no stream"), RuntimeError("torch"), KeyError("x")])
def test_a_check_that_cannot_be_made_stops_the_run(tmp_path: Path, error: Exception) -> None:
    def check(run: Path, generation: int) -> Report:
        raise error

    commit(tmp_path / "run", 1)
    assert judge(tmp_path, check).judge() == watchdog.Stop("collapse_unchecked", 1)


# ---- watching a child ----


class FakeChild:
    pid = 4242

    def __init__(self, ends_after: int | None = None, stubborn: bool = False) -> None:
        self.polls, self.ends_after, self.stubborn = 0, ends_after, stubborn
        self.code: int | None = None
        self.signals: list[int] = []

    def poll(self) -> int | None:
        self.polls += 1
        if self.ends_after is not None and self.polls > self.ends_after:
            self.code = 0
        return self.code

    def wait(self, timeout: float | None = None) -> int:
        if self.code is None:
            raise subprocess.TimeoutExpired("x", timeout or 0)
        return self.code

    def kill(self, pid: int, sig: int) -> None:
        assert pid == self.pid
        self.signals.append(sig)
        if self.code is not None:
            raise ProcessLookupError  # nothing of the group is left
        if sig == signal.SIGKILL or not self.stubborn:
            self.code = -sig


def watch(tmp: Path, child: FakeChild, **options: Any) -> tuple[watchdog.Watch, list[str]]:
    (tmp / "run.watch").mkdir(exist_ok=True)
    said: list[str] = []
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    judged = judge(tmp, **options.pop("limits", {}))
    folder = tmp / "run.watch"
    found = watchdog.Watch(
        judged,
        child,
        Plateau(judged.run_dir, judged.limits, folder, ["false"], [], {}, kill=child.kill),
        Started("boot", child.pid, 1, "mark"),
        clock=lambda: now[0],
        sleep=sleep,
        kill=child.kill,
        say=said.append,
        **({"disk": lambda path: 500} | options),
    )
    return found, said


def stop_record(tmp: Path) -> dict[str, Any]:
    return dict(json.loads((tmp / "run.watch" / watchdog.STOP).read_text()))


def test_a_run_that_ends_by_itself_keeps_its_exit_code(tmp_path: Path) -> None:
    child = FakeChild(ends_after=3)
    commit(tmp_path / "run", 1)
    found, said = watch(tmp_path, child)
    assert found.run() == 0
    assert child.signals == [signal.SIGKILL]  # whatever it left in its group
    assert not (tmp_path / "run.watch" / watchdog.STOP).exists()
    state = json.loads((tmp_path / "run.watch" / watchdog.WATCH).read_text())
    assert (state["judged_generation"], state["used_seconds"]) == (1, 45)
    assert abs(state["heartbeat_unix"] - time.time()) < 60
    assert state["pid"] == os.getpid()
    assert said[0].startswith("watchdog: generation 1 judged")


def test_the_hours_of_every_start_count_together(tmp_path: Path) -> None:
    child = FakeChild()
    found, _ = watch(tmp_path, child, used=9.5 * 3600)
    assert found.run() == watchdog.EXIT_STOPPED
    assert child.signals == [signal.SIGTERM, signal.SIGKILL, signal.SIGKILL]
    record = stop_record(tmp_path)
    assert (record["cause"], record["used_seconds"]) == ("max_hours", 36_000)
    assert set(record) == {
        "cause",
        "committed_generations",
        "format",
        "generation",
        "limits_hash",
        "used_seconds",
    }


def test_a_stop_is_on_disk_before_the_run_is_ended_or_its_generation_counts_as_judged(
    tmp_path: Path,
) -> None:
    commit(tmp_path / "run", 1, forfeits=50)
    seen: list[tuple[str, bool]] = []
    child = FakeChild()
    found, _ = watch(tmp_path, child)
    folder = tmp_path / "run.watch"

    def kill(pid: int, sig: int) -> None:
        seen.append(("kill", (folder / watchdog.STOP).exists()))
        child.kill(pid, sig)

    found.kill = kill
    save = found._save

    def saving(code: int | None = None) -> None:
        if found.judge.done == 1:
            seen.append(("save", (folder / watchdog.STOP).exists()))
        save(code)

    found._save = saving  # type: ignore[method-assign]
    assert found.run() == watchdog.EXIT_STOPPED
    assert seen[:2] == [("save", True), ("kill", True)]
    assert all(there for _, there in seen)


def test_a_full_disk_stops_and_a_child_that_ignores_sigterm_is_killed(tmp_path: Path) -> None:
    child = FakeChild(stubborn=True)
    found, _ = watch(tmp_path, child, disk=lambda path: 900)
    assert found.run() == watchdog.EXIT_STOPPED
    assert child.signals == [signal.SIGTERM, signal.SIGKILL, signal.SIGKILL]
    assert stop_record(tmp_path)["cause"] == "disk"


def push_state(tmp: Path, confirmed: int, run_key: str = "a-run") -> None:
    layout.write_json(tmp / "run" / layout.CONFIG, {"seeds": {"run_key": "a-run"}})
    entries = []
    for g in range(confirmed + 1):
        manifest = layout.generation_dir(tmp / "run", g) / layout.MANIFEST
        write(manifest, {"files": {}, "generation": g})
        entries.append({"index_hash": "a", "manifest_sha256": layout.sha256_file(manifest)})
    state = {
        "format": "run-push/1",
        "run_key": run_key,
        "confirmed_generation": confirmed,
        "generations": entries,
    }
    write(tmp / "run.push" / "state.json", state)


def test_a_run_whose_results_are_not_leaving_the_machine_is_stopped(tmp_path: Path) -> None:
    run = tmp_path / "run"
    commit(run, 1)
    commit(run, 2)
    found, _ = watch(tmp_path, FakeChild(ends_after=0))
    assert found.run() == 0  # generations 0 to 2 wait: as many as the limit
    commit(run, 3)
    push_state(tmp_path, 0)
    found, _ = watch(tmp_path, FakeChild(ends_after=0))
    assert found.run() == 0
    commit(run, 4)
    found, _ = watch(tmp_path, FakeChild())
    assert found.run() == watchdog.EXIT_STOPPED
    assert (stop_record(tmp_path)["cause"], stop_record(tmp_path)["generation"]) == ("backlog", 4)


def test_the_run_of_a_machine_that_was_replaced_is_stopped(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1)
    beat = tmp_path / "run.push/heartbeat.json"
    write(beat, {"heartbeat_unix": time.time(), "failing": "unavailable"})
    found, _ = watch(tmp_path, FakeChild(ends_after=0))
    assert found.run() == 0
    write(beat, {"heartbeat_unix": time.time() - 3600, "failing": "superseded"})
    found, said = watch(tmp_path, FakeChild())
    assert found.run() == watchdog.EXIT_STOPPED
    assert stop_record(tmp_path)["cause"] == "superseded"
    assert any("another machine went on with this run" in line for line in said)
    assert not any("NO PUSH" in line for line in said)


def test_a_run_that_has_gone_flat_is_stopped(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1)
    child = FakeChild()
    found, said = watch(tmp_path, child, limits={"plateau_every": 1, "plateau_results": 1})
    ended = FakeChild(ends_after=0)
    found.plateau.playing, found.plateau.kill = (1, ended), ended.kill
    found.plateau._score = lambda generation: 510_000  # type: ignore[method-assign]
    assert found.run() == watchdog.EXIT_STOPPED
    assert stop_record(tmp_path)["cause"] == "plateau"
    assert "watchdog: generation 1: scores 51.0% against generation 0" in said
    state = json.loads((tmp_path / "run.watch" / watchdog.WATCH).read_text())
    assert state["plateau"] == {"done": 1, "missed": 0, "results": [[1, 510_000]]}


def test_a_plateau_stop_too_is_on_disk_before_anything_is_ended_or_saved(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1)
    child, ended = FakeChild(), FakeChild(ends_after=0)
    found, _ = watch(tmp_path, child, limits={"plateau_every": 1, "plateau_results": 1})
    found.plateau.playing, found.plateau.kill = (1, ended), ended.kill
    found.plateau._score = lambda generation: 510_000  # type: ignore[method-assign]
    folder, seen = tmp_path / "run.watch", []

    def kill(pid: int, sig: int) -> None:
        seen.append((folder / watchdog.STOP).exists())
        child.kill(pid, sig)

    save = found._save

    def saving(code: int | None = None) -> None:
        if found.plateau.results:
            seen.append((folder / watchdog.STOP).exists())
        save(code)

    found.kill, found._save = kill, saving  # type: ignore[method-assign]
    assert found.run() == watchdog.EXIT_STOPPED
    assert len(seen) > 1
    assert all(seen)


def test_a_stop_says_loudly_when_no_push_takes_it_off_the_machine(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1, forfeits=50)
    beat = tmp_path / "run.push" / "heartbeat.json"
    now = time.time()
    for value, why in (
        (None, "it is not running"),
        ([], "its heartbeat cannot be read"),
        ({"heartbeat_unix": now - 3600, "failing": None}, "it has been silent for 60 minutes"),
        ({"heartbeat_unix": now, "failing": "denied"}, "it fails: denied"),
        ({"heartbeat_unix": now, "failing": None}, None),
    ):
        if value is not None:
            write(beat, value)
        found, said = watch(tmp_path, FakeChild())
        assert found.run() == watchdog.EXIT_STOPPED
        state = json.loads((tmp_path / "run.watch" / watchdog.WATCH).read_text())
        assert state["push_silent"] == why
        loud = f"watchdog: NO PUSH IS TAKING THIS STOP OFF THE MACHINE: {why}"
        assert (loud in said) == (why is not None)
        assert ("release" in said[-2]) == (why is not None)
        assert said[-1] == f"watchdog: {watchdog.RENT}"
        accept = "watchdog: to accept this stop and go on, once its cause is dealt with: "
        assert any(line.startswith(accept) for line in said)


def test_a_push_state_that_cannot_be_read_confirms_nothing(tmp_path: Path) -> None:
    write(tmp_path / "run.push" / "state.json", [])
    assert watchdog.unpushed_generations(tmp_path / "run", 4) == 5


def test_the_last_generation_of_a_finished_run_is_judged_too(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1, forfeits=50)
    write(tmp_path / "run.push/heartbeat.json", {"heartbeat_unix": time.time(), "failing": None})
    found, said = watch(tmp_path, FakeChild(ends_after=0))
    assert found.run() == watchdog.EXIT_STOPPED
    assert said[-4:-2] == [
        "watchdog: stopping the run at generation 1: forfeits",
        "watchdog: the run ended after forfeits",
    ]


def test_a_stop_says_the_command_that_accepts_it(tmp_path: Path) -> None:
    run = tmp_path / "run"
    given = {watchdog.GO_ON: "start --accept-stop {stop}"}
    assert watchdog.go_on_words(given, run, 1) == "start --accept-stop 2"
    assert f"--accept-stop 1 --run-dir {run}" in watchdog.go_on_words({}, run, 0)
    for cause, wanted in (("disk", True), ("max_hours", False)):
        said: list[str] = []
        watchdog.say_stopped(run, watchdog.Stop(cause, 1), "the command", said.append)
        assert any("the command" in line for line in said) == wanted
        assert not any("collapse_check" in line for line in said)
    said = []
    watchdog.say_stopped(run, watchdog.Stop("collapse_unchecked", 7), "the command", said.append)
    words = collapse_check.command(run, 7)
    assert said[1] == f"watchdog: make the check by hand first: {words}"
    assert "the command" in said[2]


def test_the_watchdog_says_once_when_the_budget_is_nearly_used_and_once_when_it_is(
    tmp_path: Path,
) -> None:
    words = {"since_unix": 0, "before_hours": 10, "hours": 20, "warn_permille": 900}
    found, said = watch(tmp_path, FakeChild(), budget=words)
    for hours, count in ((7.9, 0), (8.1, 1), (9, 1), (10.1, 2), (15, 2)):
        found.tell_budget(hours * 3600)
        assert len(said) == count
    assert "WARNING: BUDGET: 90% used. " in said[0]
    assert "THE BUDGET IS USED UP" in said[1]
    assert all("nothing here ends the rental" in line for line in said)


def test_a_run_with_a_budget_reports_it_in_the_log(host: Path) -> None:
    budget = {"since_unix": 0, "before_hours": 0, "hours": 1, "warn_permille": 900}
    environ = {"PATH": os.environ["PATH"], watchdog.BUDGET: json.dumps(budget)}
    assert start(host, "--forfeit-at", "0", environ=environ) == 0
    assert watched(host)[0].count("THE BUDGET IS USED UP") == 1


def test_the_disk_share_is_read(tmp_path: Path) -> None:
    assert 0 <= watchdog.disk_used_permille(tmp_path) <= 1000


# ---- the command, with a real child ----

LOOP = """
import json, os, signal, subprocess, sys, time
from pathlib import Path

words = [word for word in sys.argv[2:] if word != "--allow-pruned"]
args = dict(zip(words[::2], words[1::2]))
run = Path(args["--run-dir"])
if sys.argv[1] == "progress":
    (run / "match.json").write_text(json.dumps(os.getpid()))
    time.sleep(300)


def clean_up(*_):
    if (run.parent / "slow").exists():
        time.sleep(3)
    (run / "cleaned").touch()
    sys.exit(143)


signal.signal(signal.SIGTERM, clean_up)
if (run.parent / "stubborn").exists():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("the run speaks", flush=True)
assert "--allow-slow-native" not in words
helper = subprocess.Popen(["sleep", "300"], env={})  # as a play worker: without the mark
detached = subprocess.Popen(["sleep", "300"], start_new_session=True)  # as a service
run.mkdir(exist_ok=True)
(run / "pids.json").write_text(json.dumps([os.getpid(), helper.pid, detached.pid]))
faults = run.parent / "faults.json"
code, commits = None, 0
if faults.exists() and (left := json.loads(faults.read_text())):
    (code, commits), *left = left
    faults.write_text(json.dumps(left))
while (run.parent / "waits").exists():
    time.sleep(0.05)
for g in range(1, int(args["--generations"]) + 1):
    if code is not None and commits == 0:
        print("areneon_ml.loop: a helper hangs", file=sys.stderr, flush=True)
        if code < 0:
            os.kill(os.getpid(), -code)
        sys.exit(code)
    folder = run / "generations" / f"g{g:06d}"
    if folder.exists():
        continue
    folder.mkdir(parents=True)
    commits -= 1
    (folder / "train-report.json").write_text(json.dumps({"battle": {}}))
    lost = 9 if args["--forfeit-at"] == str(g) else 0
    (folder / "generation.json").write_text(json.dumps({"forfeits": lost, "games": [{}] * 10}))
    (folder / "manifest.json").write_text(json.dumps({"files": {}}))
    (run / "metrics").mkdir(exist_ok=True)
    (run / "metrics" / f"g{g:06d}.json").write_text(json.dumps({"phase_ms": {"play": 1}}))
if args["--forfeit-at"] != "0":
    while not (run / "go").exists():
        time.sleep(0.05)
"""


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git checkout with a finished setup (no native engine), a config and limits."""
    monkeypatch.setattr(watchdog, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(watchdog, "RETRY_SECONDS", 0.0)
    write(tmp_path / "data/manifest.json", {"data_class": "synthetic"})
    write(tmp_path / "config.json", CONFIG | {"generation": {}})
    limits(tmp_path, collapse_generations=[9], max_unpushed_generations=9)
    (tmp_path / "loop.py").write_text(textwrap.dedent(LOOP))
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (["init", "-q"], ["add", "loop.py"], [*ident, "commit", "-qm", "x"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()
    write(tmp_path / INSTALLED, {"commit": head, "native": None})
    return tmp_path


def start(host: Path, *extra: str, environ: dict[str, str] | None = None) -> int:
    options = {"limits": "limits.json", "run-dir": "run", "config": "config.json"}
    paths = [word for name, path in options.items() for word in (f"--{name}", str(host / path))]
    return watchdog.main(
        [*paths, "--generations", "3", *extra],
        repo=host,
        environ={"PATH": os.environ["PATH"]} if environ is None else environ,
        command=(sys.executable, str(host / "loop.py")),
    )


def test_the_command_runs_the_loop_to_its_end(host: Path) -> None:
    assert start(host, "--forfeit-at", "0") == 0
    lines = (host / "run.watch" / watchdog.LOG).read_text().splitlines()
    assert lines[-1].endswith(watchdog.RENT)
    assert (host / "run/generations/g000003").is_dir()


def faults(host: Path, *found: tuple[int, int]) -> None:
    """How the next starts end: the exit code, and the generations each commits before."""
    write(host / "faults.json", [list(one) for one in found])


def watched(host: Path) -> tuple[str, dict[str, Any]]:
    folder = host / "run.watch"
    state = json.loads((folder / watchdog.WATCH).read_text())
    return (folder / watchdog.LOG).read_text(), state


@pytest.mark.parametrize("code", [4, 5, 1, -signal.SIGKILL])
def test_a_run_that_fails_in_passing_goes_on_by_itself(host: Path, code: int) -> None:
    faults(host, (code, 1), (code, 0))
    assert start(host, "--forfeit-at", "0") == 0
    log, state = watched(host)
    ended = 128 - code if code < 0 else code
    said = f": exit code {ended}: areneon_ml.loop: a helper hangs"
    assert f"watchdog: THE RUN FAILED in generation 2, after a new generation{said}" in log
    assert f"watchdog: THE RUN FAILED in generation 2, try 1 of 3{said}" in log
    assert not (host / "run.watch/stop.json").exists()
    assert (state["exit_code"], state["tries"]) == (0, {"committed": 3, "count": 0, "stops": 0})
    assert state["last_fault"]["generation"] == 2


def test_a_run_that_makes_no_progress_in_three_starts_is_stopped(host: Path) -> None:
    faults(host, *[(4, 0)] * 9)
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert len(json.loads((host / "faults.json").read_text())) == 6
    record = json.loads((host / "run.watch/stop.json").read_text())
    assert (record["cause"], record["committed_generations"]) == ("no_progress", 0)
    assert watched(host)[1]["stops"] == 1
    # Its owner accepts it, and it has three new tries.
    (host / "run.watch/stop.json").rename(host / "run.watch/accepted-stop-1.json")
    faults(host, (4, 0), (4, 0))
    assert start(host, "--forfeit-at", "0") == 0


MARKS = """
import os, sys
from pathlib import Path

args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
root = Path(args["--run-dir"]).parent
with (root / "starts").open("a") as handle:
    handle.write("x")
if (root / "contradicts").exists():
    Path(os.environ["ARENEON_CONTRADICTION_MARK"]).write_text("x")
    sys.exit(int((root / "contradicts").read_text()))
"""


def replace_loop(host: Path, text: str) -> None:
    (host / "loop.py").write_text(text)
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *ident, "commit", "-qam", "loop"], cwd=host, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=host, check=True, capture_output=True, text=True
    ).stdout.strip()
    write(host / INSTALLED, {"commit": head, "native": None})


@pytest.mark.parametrize("code", [4, 5, 0])
def test_a_contradiction_ends_the_run_however_the_play_ends_until_it_is_accepted(
    host: Path, capsys: pytest.CaptureFixture[str], code: int
) -> None:
    """The real sheet threads make the mark in `test_watchdog_sheet_rebuild.py`."""
    replace_loop(host, MARKS)
    (host / "contradicts").write_text(str(code))
    assert start(host) == watchdog.EXIT_STOPPED
    folder = host / "run.watch"
    assert (host / "starts").read_text() == "x", "it is not tried again"
    assert watched_stop(host) == ("trap_contradiction", 0)
    assert watched(host)[1]["stops"] == 1
    assert not (folder / watchdog.CONTRADICTION).exists(), "the record stands for it"
    assert refused_for(host, capsys) == ["run_stopped"]
    (folder / watchdog.STOP).rename(folder / "accepted-stop-1.json")
    (host / "contradicts").unlink()
    assert start(host) == 0
    assert (host / "starts").read_text() == "xx"


def test_a_contradiction_its_watchdog_did_not_live_to_see_stops_the_next_start(host: Path) -> None:
    faults(host, (4, 0))
    with pytest.raises(RuntimeError):
        died(host)
    (host / "run.watch" / watchdog.CONTRADICTION).touch()
    pids = (host / "run/pids.json").read_bytes()
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert (host / "run/pids.json").read_bytes() == pids, "nothing was started"
    assert watched_stop(host) == ("trap_contradiction", 0)
    (host / "run.watch/stop.json").rename(host / "run.watch/accepted-stop-1.json")
    assert start(host, "--forfeit-at", "0") == 0


def watched_stop(host: Path) -> tuple[str, int]:
    record = json.loads((host / "run.watch/stop.json").read_text())
    return record["cause"], record["generation"]


def test_a_finished_run_can_be_asked_for_again_and_again(host: Path) -> None:
    assert start(host, "--forfeit-at", "0") == 0
    kept = [host / "run.watch" / name for name in (watchdog.WATCH, watchdog.RUN_LOG)]
    before = [path.read_bytes() for path in kept]
    assert [start(host, "--forfeit-at", "0") for _ in range(5)] == [0] * 5
    assert [path.read_bytes() for path in kept] == before  # nothing was started
    said = (host / "run.watch" / watchdog.LOG).read_text().splitlines()[-1]
    assert "finished before: nothing is started" in said
    assert start(host, "--forfeit-at", "0", "--generations", "4") == 0  # more: it goes on
    assert (host / "run/generations/g000004").is_dir()


def test_every_new_generation_gives_new_tries(host: Path) -> None:
    faults(host, (4, 0), (4, 0), (4, 1), (4, 0), (4, 0), (4, 1), (4, 0), (4, 0))
    assert start(host, "--forfeit-at", "0") == 0


def test_a_start_that_commits_and_then_fails_leaves_three_tries(host: Path) -> None:
    faults(host, (4, 1), *[(4, 0)] * 9)
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert len(json.loads((host / "faults.json").read_text())) == 6  # it and three more
    record = json.loads((host / "run.watch/stop.json").read_text())
    assert (record["cause"], record["committed_generations"]) == ("no_progress", 1)


def test_the_tries_are_counted_over_the_starts_of_a_supervisor(host: Path) -> None:
    for _ in range(2):
        faults(host, (4, 0))
        with pytest.raises(RuntimeError):  # the watchdog dies with the first fault
            died(host)
    faults(host, (4, 0), (4, 0))
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((host / "run.watch/stop.json").read_text())["cause"] == "no_progress"
    assert len(json.loads((host / "faults.json").read_text())) == 1


def test_a_run_whose_watchdogs_all_died_without_progress_is_not_started_a_fourth_time(
    host: Path,
) -> None:
    faults(host, (4, 0))
    with pytest.raises(RuntimeError):
        died(host)
    path = host / "run.watch" / watchdog.WATCH
    state = json.loads(path.read_text())
    write(path, state | {"tries": state["tries"] | {"count": 3}})
    faults(host, (4, 0))
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((host / "faults.json").read_text()) == [[4, 0]]  # nothing was started
    assert "3 starts without a new generation" in watched(host)[0]


def died(host: Path) -> None:
    def refuse(seconds: float) -> None:
        raise RuntimeError("the watchdog died")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(watchdog, "_pause", refuse)
        start(host, "--forfeit-at", "0")


@pytest.mark.parametrize(("code", "cause"), [(3, "run_refused"), (2, None)])
def test_a_run_that_refuses_its_own_start_is_not_tried_again(
    host: Path, code: int, cause: str | None
) -> None:
    faults(host, (code, 0), (code, 0))
    assert start(host, "--forfeit-at", "0") == code
    assert len(json.loads((host / "faults.json").read_text())) == 1
    stop = host / "run.watch/stop.json"
    assert (json.loads(stop.read_text())["cause"] if stop.exists() else None) == cause


def test_the_pause_and_every_try_count_towards_the_hours(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(watchdog, "RETRY_SECONDS", 20_000.0)
    monkeypatch.setattr(watchdog, "_pause", lambda seconds: None)
    faults(host, (4, 0), (4, 0))
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((host / "run.watch/stop.json").read_text())["cause"] == "max_hours"


def test_a_stopped_run_cleans_up_and_is_not_started_again(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    began = time.monotonic()
    assert start(host, "--forfeit-at", "2") == watchdog.EXIT_STOPPED
    assert time.monotonic() - began < 30
    assert (host / "run/cleaned").exists()
    pids = json.loads((host / "run/pids.json").read_text())
    wait_until(lambda: not any(map(alive, pids)))  # its worker and its detached service as well
    record = json.loads((host / "run.watch/stop.json").read_text())
    assert (record["cause"], record["generation"]) == ("forfeits", 2)
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
    assert "refused: run_stopped" in capsys.readouterr().err


def test_a_check_starts_nothing_and_a_credential_or_changed_limits_refuse(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(host, "--check-only", "--prune-keep", "2") == 0
    with pytest.raises(SystemExit):
        start(host, "--prune-keep", "0")
    assert not (host / "run").exists()
    assert start(host, environ={"AWS_SECRET_ACCESS_KEY": "canary"}) == watchdog.EXIT_REFUSED
    assert start(host, "--forfeit-at", "0") == 0
    limits(host, max_hours=99)
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "credentials_in_environment" in err
    assert "limits_changed" in err
    assert "canary" not in err


def test_a_later_start_goes_on_from_what_the_earlier_ones_used(host: Path) -> None:
    assert start(host, "--forfeit-at", "0") == 0
    path = host / "run.watch" / watchdog.WATCH
    plateau = {"done": 50, "missed": 1, "results": [[25, 600_000]]}
    change = {"used_seconds": 36_000, "plateau": plateau, "exit_code": None}
    state = json.loads(path.read_text()) | change
    path.write_text(json.dumps(state))
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((host / "run.watch/stop.json").read_text())["cause"] == "max_hours"
    assert json.loads(path.read_text())["plateau"] == plateau


def test_old_bulk_files_go_only_once_the_bucket_holds_them(tmp_path: Path) -> None:
    run = tmp_path / "run"
    streams = [layout.generation_dir(run, g) / "stream.jsonl" for g in range(5)]
    layout.write_file(streams[0], b"x")
    for g in range(1, 5):
        commit(run, g)
        layout.write_file(streams[g], b"x")

    def left(matches: int = 0, **options: Any) -> list[int]:
        found, _ = watch(tmp_path, FakeChild(ends_after=0), pruner=Pruner(run, 1), **options)
        match = FakeChild()
        found.plateau.asked = matches
        found.plateau.kill = match.kill
        found.plateau._start = lambda generation: match  # type: ignore[method-assign]
        assert found.run() == 0
        return [g for g, path in enumerate(streams) if path.exists()]

    def beat(**change: Any) -> None:
        beating = {"heartbeat_unix": time.time(), "failing": None}
        write(tmp_path / "run.push/heartbeat.json", beating | change)

    many = {"max_unpushed_generations": 9}
    beat()
    assert left(limits=many) == [0, 1, 2, 3, 4]  # nothing is confirmed
    push_state(tmp_path, 1)
    for silent in ({"failing": "not_checked_yet"}, {"heartbeat_unix": time.time() - 3600}):
        beat(**silent)  # nobody looks whether the bucket still has them
        assert left(limits=many) == [0, 1, 2, 3, 4]
    (tmp_path / "run.push/heartbeat.json").unlink()
    assert left(limits=many) == [0, 1, 2, 3, 4]
    beat()
    assert left(limits=many) == [2, 3, 4]
    push_state(tmp_path, 4)
    # The match of generation 3 is on, against generation 2; nothing it reads changes meanwhile.
    assert left(limits=many | {"plateau_every": 1}, matches=2) == [2, 3, 4]
    metrics_path(run, 4).unlink()  # the newest is not judged yet: an alarm there looks back at 3
    twice = {"collapse_generations": [1, 2, 3, 4], "collapse_alarms_in_a_row": 2}
    assert left(limits=many | twice) == [3, 4]
    assert left(limits=many) == [4]  # the newest stays


def test_a_file_that_cannot_be_deleted_ends_the_pruning_not_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    commit(run, 1)
    push_state(tmp_path, 1)
    write(tmp_path / "run.push/heartbeat.json", {"heartbeat_unix": time.time(), "failing": None})

    def refuse(folder: Path) -> int:
        raise PermissionError(1, "not permitted")

    monkeypatch.setattr(prune, "prune_generation", refuse)
    found, said = watch(tmp_path, FakeChild(ends_after=0), pruner=Pruner(run, 1))
    assert found.run() == 0
    assert said[-1].startswith("watchdog: pruning is over: a file could not be deleted (")
    assert found.pruner is None


def test_a_push_state_that_does_not_fit_ends_the_pruning_not_the_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write(tmp_path / "run.push/heartbeat.json", {"heartbeat_unix": time.time(), "failing": None})
    commit(run, 1)
    commit(run, 2)
    push_state(tmp_path, 2)
    write(layout.generation_dir(run, 0) / layout.MANIFEST, "changed since")
    found, said = watch(tmp_path, FakeChild(ends_after=0), pruner=Pruner(run, 1))
    assert found.run() == 0
    assert said[-1] == (
        "watchdog: pruning is over: the bucket holds another archive of a generation"
    )
    push_state(tmp_path, 2, run_key="b-run")
    found, _ = watch(tmp_path, FakeChild(ends_after=0), limits={"max_unpushed_generations": 2})
    assert found.run() == watchdog.EXIT_STOPPED  # another run's state confirms nothing


def test_what_the_run_leaves_behind_is_ended_with_it(host: Path) -> None:
    assert start(host, "--forfeit-at", "0") == 0
    pids = json.loads((host / "run/pids.json").read_text())
    wait_until(lambda: not any(map(alive, pids)))
    assert (host / "run.watch/run.log").read_text() == "the run speaks\n"
    assert "the run's output goes to" in (host / "run.watch/watchdog.log").read_text()


# The last is what a pull with --read-only leaves.
@pytest.mark.parametrize("text", ["{", "[]", '{"limits_hash": null}', '{"read_only":true}'])
def test_a_state_of_the_watchdog_that_cannot_be_read_is_refused(
    host: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    (host / "run.watch").mkdir()
    (host / "run.watch" / watchdog.WATCH).write_text(text)
    assert start(host) == watchdog.EXIT_REFUSED
    refusal = "limits_changed" if "null" in text else "watch_state_invalid"
    assert refusal in capsys.readouterr().err


def stopped_once(host: Path) -> Path:
    """A run its watchdog stopped after generation 2; returns the watch directory."""
    assert start(host, "--forfeit-at", "2") == watchdog.EXIT_STOPPED
    folder = host / "run.watch"
    assert json.loads((folder / watchdog.WATCH).read_text())["stops"] == 1
    return folder


def refused_for(host: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> list[str]:
    capsys.readouterr()
    assert start(host, "--forfeit-at", "0", *extra) == watchdog.EXIT_REFUSED
    found = re.findall(r"^watchdog: refused: (\w+):", capsys.readouterr().err, re.MULTILINE)
    return [str(code) for code in found]


def test_a_stop_counts_as_accepted_only_by_its_renamed_record(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = stopped_once(host)
    stop, accepted = folder / watchdog.STOP, folder / "accepted-stop-1.json"
    assert refused_for(host, capsys) == ["run_stopped"]
    record = stop.read_text()
    stop.unlink()
    assert refused_for(host, capsys) == ["stop_not_accepted"]
    (host / "elsewhere.json").write_text(record)  # moved away: not accepted either
    assert refused_for(host, capsys) == ["stop_not_accepted"]
    for wrong in ("", "{}", "[]"):
        accepted.write_text(wrong)
        assert refused_for(host, capsys) == ["watch_state_invalid"]
    accepted.unlink()
    (folder / "accepted-stop-2.json").write_text(record)  # not the first one's name
    assert refused_for(host, capsys) == ["watch_state_invalid"]
    (folder / "accepted-stop-2.json").rename(accepted)
    # The run goes on, is stopped again, and one accepted stop is no longer enough.
    write(host / "run/generations/g000003/generation.json", {"forfeits": 9, "games": [{}] * 10})
    write(host / "run/generations/g000003/manifest.json", {"files": {}})
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((folder / watchdog.WATCH).read_text())["stops"] == 2
    stop.unlink()
    assert refused_for(host, capsys) == ["stop_not_accepted"]
    (folder / "accepted-stop-2.json").write_text('{"accepted": true}')  # as a pull leaves it
    assert start(host, "--forfeit-at", "0") == 0


def test_a_stop_its_watchdog_did_not_live_to_count_is_counted_by_the_next_start(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = stopped_once(host)
    state = json.loads((folder / watchdog.WATCH).read_text())
    write(folder / watchdog.WATCH, state | {"stops": 0})
    record = (folder / watchdog.STOP).read_text()
    assert refused_for(host, capsys) == ["run_stopped"]
    (folder / watchdog.STOP).unlink()
    assert refused_for(host, capsys) == ["stop_not_accepted"]
    # Accepted before any start could count it: then the accepted one is the count.
    write(folder / watchdog.WATCH, state | {"stops": 0})
    (folder / "accepted-stop-1.json").write_text(record)
    assert start(host, "--forfeit-at", "0") == 0
    assert json.loads((folder / watchdog.WATCH).read_text())["stops"] == 1


def test_a_run_that_was_watched_is_not_started_without_its_state(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = stopped_once(host)
    noted = host / "run.push" / "watched.json"
    (folder / watchdog.WATCH).unlink()  # the stop is still there
    assert refused_for(host, capsys, "--never-watched") == ["watch_state_lost"]
    shutil.rmtree(folder)
    assert refused_for(host, capsys) == ["watch_state_missing"]  # the run has generations
    write(noted, {"format": "run-watched/1", "stops": 1, "used_seconds": 5})
    assert refused_for(host, capsys, "--never-watched") == ["watch_state_lost"]
    noted.unlink()
    # Its owner says so: it starts, is judged from its first generation, and stopped for the second.
    assert start(host, "--forfeit-at", "0", "--never-watched") == watchdog.EXIT_STOPPED


@pytest.mark.parametrize(
    ("known", "code"),
    [
        ({"stops": 1, "used_seconds": 5}, "watch_state_lost"),
        ({"stops": 0, "used_seconds": 3600}, "watch_state_lost"),
        ({}, "watch_state_invalid"),
        ({"stops": 0, "used_seconds": 50}, None),
    ],
)
def test_a_state_older_than_what_the_push_stored_is_refused(
    host: Path, capsys: pytest.CaptureFixture[str], known: dict[str, int], code: str | None
) -> None:
    assert start(host, "--forfeit-at", "0", "--generations", "1") == 0
    write(host / "run.push" / "watched.json", {"format": "run-watched/1"} | known)
    if code is None:
        assert start(host, "--forfeit-at", "0") == 0
    else:
        assert refused_for(host, capsys) == [code]


def test_a_run_another_process_still_runs_is_refused(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with layout.run_lock(host / "run"):
        assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
    assert "run_in_progress" in capsys.readouterr().err
    assert start(host, "--forfeit-at", "0") == 0


# ---- the watchdog itself is killed or loses its terminal ----

OUTSIDE = """
import sys
from pathlib import Path

from areneon_ml.loop import watchdog

watchdog.POLL_SECONDS = 0.05
watchdog.RETRY_SECONDS = 1.0
host = Path(sys.argv[1])
sys.exit(
    watchdog.main(sys.argv[2:], repo=host, command=(sys.executable, str(host / "loop.py")))
)
"""


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def wait_until(holds: Callable[[], bool], seconds: float = 30) -> None:
    until = time.monotonic() + seconds
    while not holds():
        assert time.monotonic() < until, "it did not happen in time"
        time.sleep(0.05)


@contextlib.contextmanager
def watching(host: Path, ready: Callable[[], bool], forfeit_at: str) -> Iterator[Any]:
    """The watchdog as its own process, watching a run that goes on until told."""
    roots = ("ml", "packages/schema/python")
    child = subprocess.Popen(
        [
            *(sys.executable, "-c", OUTSIDE, str(host), "--limits", str(host / "limits.json")),
            *("--run-dir", str(host / "run"), "--config", str(host / "config.json")),
            *("--generations", "3", "--forfeit-at", forfeit_at),
        ],
        env={
            "PATH": os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join(str(REPO / root) for root in roots),
        },
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        wait_until(ready)
        yield child
    finally:
        for pid in json.loads((host / "run/pids.json").read_text()):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(state_of(host)["started"]["pid"], signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            os.kill(child.pid, signal.SIGKILL)
        child.wait()


def state_of(host: Path) -> dict[str, Any]:
    return dict(json.loads((host / "run.watch" / watchdog.WATCH).read_text()))


def judged(host: Path) -> int:
    path = host / "run.watch" / watchdog.WATCH
    return int(state_of(host)["judged_generation"]) if path.exists() else 0


@pytest.fixture
def outside(host: Path) -> Iterator[subprocess.Popen[bytes]]:
    with watching(host, lambda: judged(host) == 3, "none") as child:
        yield child


def end_early(host: Path, *, crash: bool = False, all_at_once: bool = False) -> None:
    """One start that is ended before it commits anything: in order, or by a kill it cannot see."""
    (host / "waits").touch()
    pids = host / "run/pids.json"
    pids.unlink(missing_ok=True)

    def playing() -> bool:  # and this watchdog has written its state: the last one's is dead
        written = (host / "run.watch" / watchdog.WATCH).exists() and alive(state_of(host)["pid"])
        return written and pids.exists() and pids.read_text().endswith("]")

    with watching(host, playing, "0") as child:
        if all_at_once:  # what a service manager and a machine that shuts down do
            os.kill(json.loads(pids.read_text())[0], signal.SIGTERM)
        os.kill(child.pid, signal.SIGKILL if crash else signal.SIGTERM)
        child.wait(30)
        assert child.returncode == (-signal.SIGKILL if crash else 128 + signal.SIGTERM)
        wait_until(lambda: not any(map(alive, json.loads(pids.read_text()))))
    (host / "waits").unlink()


@pytest.mark.parametrize("all_at_once", [False, True])
def test_a_run_that_is_ended_in_order_keeps_its_tries(host: Path, all_at_once: bool) -> None:
    for _ in range(4):
        end_early(host, all_at_once=all_at_once)
    assert state_of(host)["tries"]["count"] == 0
    assert start(host, "--forfeit-at", "0") == 0


def test_a_run_whose_watchdog_is_killed_three_times_is_still_stopped(host: Path) -> None:
    for _ in range(3):
        end_early(host, crash=True)
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((host / "run.watch/stop.json").read_text())["cause"] == "no_progress"


def test_an_end_in_order_takes_no_crash_back(host: Path) -> None:
    for crash in (True, False, True, False, False):
        end_early(host, crash=crash)
    assert state_of(host)["tries"]["count"] == 2
    faults(host, (4, 0), (4, 0))
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED  # the third
    assert len(json.loads((host / "faults.json").read_text())) == 1


@pytest.mark.parametrize(
    ("ended", "count"), [(None, 0), (143, 0), (-signal.SIGTERM, 0), (4, 1), (137, 1), (0, 1)]
)
def test_only_a_run_that_still_played_is_ended_in_order(
    tmp_path: Path, ended: int | None, count: int
) -> None:
    found, _ = watch(tmp_path, FakeChild())
    found.tries = watchdog.Tries(0, 1)

    def told(_seconds: float) -> None:
        found.child.poll = lambda: ended  # type: ignore[method-assign]
        raise SystemExit(143)

    found.sleep = told
    with pytest.raises(SystemExit):
        found.run()
    state = state_of(tmp_path)
    assert state["tries"]["count"] == count
    assert state["exit_code"] is None


def test_an_end_while_a_generation_is_judged_does_not_call_it_judged(tmp_path: Path) -> None:
    found, _ = watch(tmp_path, FakeChild())
    found.tries = watchdog.Tries(0, 1)

    def told() -> None:
        found.judge.done = 7
        raise SystemExit(143)

    found._find = told  # type: ignore[method-assign]
    with pytest.raises(SystemExit):
        found.run()
    state = state_of(tmp_path)
    assert (state["judged_generation"], state["tries"]["count"]) == (0, 0)


def test_a_stop_is_not_forgotten_when_the_watchdog_dies_while_it_ends_the_run(
    host: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (host / "stubborn").touch()  # the run ignores SIGTERM: the watchdog is still ending it
    record = host / "run.watch" / watchdog.STOP
    with watching(host, record.exists, "2") as outside:
        pids = json.loads((host / "run/pids.json").read_text())
        time.sleep(0.5)
        assert outside.poll() is None
        assert alive(pids[0])
        # The tether goes as well, so nothing is left that would end the run.
        os.kill(outside.pid, signal.SIGKILL)
        os.kill(state_of(host)["started"]["pid"], signal.SIGKILL)
        outside.wait()
        assert alive(pids[0])
        monkeypatch.setattr(watchdog, "GRACE_SECONDS", 0.3)
        monkeypatch.setattr(watchdog, "LOCK_POLL_SECONDS", 0.05)
        assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
        assert "refused: run_stopped" in capsys.readouterr().err
        wait_until(lambda: not any(map(alive, pids)))  # refused, and still not left unwatched
    assert json.loads(record.read_text())["cause"] == "forfeits"


def test_a_run_that_lost_its_watchdog_and_its_tether_is_ended_by_the_next_start(
    host: Path, outside: subprocess.Popen[bytes], capsys: pytest.CaptureFixture[str]
) -> None:
    pids = json.loads((host / "run/pids.json").read_text())
    os.kill(outside.pid, signal.SIGSTOP)  # so that it does not see the tether go
    os.kill(state_of(host)["started"]["pid"], signal.SIGKILL)
    os.kill(outside.pid, signal.SIGKILL)
    outside.wait()
    time.sleep(1.5)
    assert alive(pids[0])  # unwatched
    assert start(host, "--forfeit-at", "0") == 0
    assert not any(map(alive, pids))
    assert "ended a run that no watchdog was watching" in capsys.readouterr().out
    assert (host / "run/cleaned").exists()  # it was asked first


@pytest.mark.parametrize("which", ["worker", "service"])
def test_what_a_dead_run_left_alive_is_ended_or_refuses_the_start(
    host: Path, outside: subprocess.Popen[bytes], capsys: pytest.CaptureFixture[str], which: str
) -> None:
    driver, worker, service = json.loads((host / "run/pids.json").read_text())
    os.kill(outside.pid, signal.SIGSTOP)
    gone = [driver, service if which == "worker" else worker]
    for pid in (state_of(host)["started"]["pid"], *gone, outside.pid):
        os.kill(pid, signal.SIGKILL)
    outside.wait()
    code = start(host, "--forfeit-at", "0")
    if which == "service":  # it has the mark: surely the last run's
        assert code == 0
        assert not alive(service)
        assert "ended a run that no watchdog was watching" in capsys.readouterr().out
    else:
        assert code == watchdog.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "run_in_progress" in err
        group = state_of(host)["started"]["pid"]
        assert f"process group {group} still has: {worker} (sleep)\n" in err
        assert alive(worker)


@pytest.mark.parametrize("change", [{"boot": "another"}, {"mark": "another"}, {"ticks": 1}])
def test_a_run_that_is_not_surely_the_last_start_is_left_alone_and_refused(
    host: Path,
    outside: subprocess.Popen[bytes],
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
) -> None:
    pids = json.loads((host / "run/pids.json").read_text())
    path = host / "run.watch" / watchdog.WATCH
    os.kill(outside.pid, signal.SIGSTOP)
    before = state_of(host)
    if "ticks" not in change:  # with the tether alive, its start time tells it from another
        os.kill(before["started"]["pid"], signal.SIGKILL)
    path.write_text(json.dumps(before | {"started": before["started"] | change}))
    try:
        (host / "run.watch" / watchdog.LOCK).unlink()  # as if the watchdog had let go of it
        assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
        assert "run_in_progress" in capsys.readouterr().err
        assert alive(pids[0])
    finally:
        path.write_text(json.dumps(before))


def test_a_second_watchdog_is_refused_and_touches_nothing(
    host: Path, outside: subprocess.Popen[bytes], capsys: pytest.CaptureFixture[str]
) -> None:
    for extra in ([], ["--check-only"]):
        assert start(host, *extra) == watchdog.EXIT_REFUSED
        assert "watchdog_running" in capsys.readouterr().err
    assert outside.poll() is None
    assert all(map(alive, json.loads((host / "run/pids.json").read_text())))


def test_what_a_killed_run_started_is_ended_by_its_watchdog(
    host: Path, outside: subprocess.Popen[bytes]
) -> None:
    pids = json.loads((host / "run/pids.json").read_text())
    assert all(map(alive, pids))
    os.kill(pids[0], signal.SIGKILL)
    wait_until(lambda: not any(map(alive, pids)))
    assert not (host / "run/cleaned").exists()  # it had no time to end them itself
    wait_until(lambda: json.loads((host / "run/pids.json").read_text()) != pids)
    assert outside.poll() is None  # the same watchdog has started the run again
    log, state = watched(host)
    assert f"after a new generation: exit code {128 + signal.SIGKILL}: " in log
    assert state["last_fault"]["code"] == 128 + signal.SIGKILL
    assert not (host / "run.watch" / watchdog.STOP).exists()


def test_a_run_ends_when_only_its_watchdog_is_killed_and_a_new_start_goes_on(
    host: Path, outside: subprocess.Popen[bytes]
) -> None:
    pids = json.loads((host / "run/pids.json").read_text())
    assert all(map(alive, pids))
    os.kill(outside.pid, signal.SIGKILL)
    wait_until(lambda: not any(map(alive, pids)))
    assert (host / "run/cleaned").exists()  # it was asked first
    before = json.loads((host / "run.watch" / watchdog.WATCH).read_text())
    assert start(host, "--forfeit-at", "0") == 0
    after = json.loads((host / "run.watch" / watchdog.WATCH).read_text())
    assert after["judged_generation"] == before["judged_generation"] == 3
    assert after["heartbeat_unix"] >= before["heartbeat_unix"]


def test_a_watchdog_that_dies_during_a_plateau_match_lets_the_run_clean_up(host: Path) -> None:
    """Both tethers live: the match's is done at once, the run's driver needs three seconds."""
    (host / "slow").touch()
    limits(host, collapse_generations=[9], max_unpushed_generations=9, plateau_every=1)
    match = host / "run/match.json"

    def playing() -> bool:
        return match.exists() and judged(host) == 3

    with watching(host, playing, "none") as outside:
        pids = [*json.loads((host / "run/pids.json").read_text()), json.loads(match.read_text())]
        assert all(map(alive, pids))
        os.kill(outside.pid, signal.SIGKILL)
        wait_until(lambda: not alive(pids[-1]))
        assert alive(pids[0])  # the match is gone and the driver still cleans up
        wait_until(lambda: not any(map(alive, pids)))
        assert (host / "run/cleaned").exists()
        (host / "slow").unlink()
        limits(host, collapse_generations=[9], max_unpushed_generations=9, plateau_every=1)
        assert start(host, "--forfeit-at", "0") == 0


def test_a_lost_terminal_ends_neither(host: Path, outside: subprocess.Popen[bytes]) -> None:
    assert outside.stdout is not None
    outside.stdout.close()  # what it prints from now on fails
    os.killpg(outside.pid, signal.SIGHUP)
    path = host / "run.watch" / watchdog.WATCH
    beat = path.stat().st_mtime_ns
    wait_until(lambda: path.stat().st_mtime_ns > beat)
    assert outside.poll() is None
    assert all(map(alive, json.loads((host / "run/pids.json").read_text())))
    commit(host / "run", 4, seconds=0)  # it still judges, and says so where it can
    wait_until(lambda: "generation 4 judged" in (host / "run.watch/watchdog.log").read_text())
    (host / "run/go").touch()
    assert outside.wait(30) == 0


def test_a_signal_to_the_watchdog_ends_it() -> None:
    with pytest.raises(SystemExit) as caught:
        watchdog._raise_exit(signal.SIGTERM, None)
    assert caught.value.code == 143


def test_a_native_run_needs_the_fast_play_or_the_word_that_it_may_be_slow(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(host / "config.json", CONFIG)
    installed = json.loads((host / INSTALLED).read_text())
    native = {"ledger_hash": CONFIG["generation"]["backends"][0]["admission_hash"], "files": {}}
    write(host / INSTALLED, installed | {"native": native})
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
    assert start(host, "--check-only") == watchdog.EXIT_REFUSED
    said = capsys.readouterr().err
    assert said.count("refused: native_play_slow") == 2
    assert "--native-profile" in said
    assert "--allow-slow-native" in said
    assert not (host / "run").exists()
    # The word is the watchdog's own: the run command does not know it.
    assert start(host, "--allow-slow-native", "--check-only") == watchdog.EXIT_REFUSED
    assert "refused: native_unaudited" in capsys.readouterr().err
    allowed = ("--allow-slow-native", "--unaudited-experiment", "yes")
    assert start(host, *allowed, "--forfeit-at", "0") == 0
    assert (host / "run/generations/g000003").is_dir()


def test_a_run_without_the_memory_guard_needs_the_watchdogs_own_word(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(host, "--no-memory-guard", "--check-only") == watchdog.EXIT_REFUSED
    said = capsys.readouterr().err
    assert "refused: memory_guard_off" in said
    assert "--allow-no-memory-guard" in said
    assert start(host, "--no-memory-guard", "--allow-no-memory-guard", "--check-only") == 0
    assert start(host, "--check-only") == 0


def test_an_end_from_outside_says_that_the_rent_goes_on(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def killed(*_args: object) -> int | None:
        raise SystemExit(143)

    monkeypatch.setattr(watchdog, "_once", killed)
    with pytest.raises(SystemExit) as ended:
        start(host)
    assert ended.value.code == 143
    assert (host / "run.watch" / watchdog.LOG).read_text().strip().endswith(watchdog.RENT)


def refused(run: Path, generation: int, native: int, games: dict[int, str]) -> None:
    """Commit a generation with records of refused games, the first of them from two tries."""
    commit(run, generation)
    folder = run / f"generations/g{generation:06d}"
    write(folder / "league-run.json", {"native": {"native_games": native}})
    for at, (game, cause) in enumerate([*games.items(), *list(games.items())[:1]]):
        write(folder / f"refused-games/game-{game}-{at}.json", {"cause": cause, "game": game})


LIST, CHOICE = "candidate_list", "refused_choice"


def test_wrong_lists_stop_a_run_from_three_games_and_one_in_ten_thousand_on(tmp_path: Path) -> None:
    found, run = judge(tmp_path), tmp_path / "run"
    refused(run, 1, 1_000, {3: LIST, 5: CHOICE, 6: CHOICE, 7: CHOICE})
    assert found.judge() is None
    assert found.notes[:1] == [
        "ALERT: generation 1: games with a wrong list from the native engine: 1, with a refused "
        "choice from its own list: 3. Their records are in refused-games/"
    ]
    refused(run, 2, 1_000, {3: LIST})
    assert found.judge() is None
    refused(run, 3, 27_997, {8: LIST})  # three in 30,000: not more than the limit
    assert found.judge() is None
    refused(run, 4, 9_998, {1: LIST, 2: LIST})
    assert found.judge() == watchdog.Stop("wrong_lists", 4)
    # A new start knows none of the counts and comes to the same.
    again = judge(tmp_path)
    again.done, again.calibrated = 3, True
    assert again.judge() == watchdog.Stop("wrong_lists", 4)
    assert again.count_refused(4) == refused_games.Counted(5, 3)
    # Accepted, the count starts again.
    write(tmp_path / "run.watch/accepted-stop-1.json", {"cause": "backlog", "generation": 1})
    write(tmp_path / "run.watch/accepted-stop-2.json", {"cause": "wrong_lists", "generation": 4})
    refused(run, 5, 10, {1: LIST, 2: LIST})
    assert again.judge() is None
    whole = {"refused_choice": 3, "wrong_list": 7, "wrong_list_since_accepted": 2}
    assert again.refused_state() == whole
    refused(run, 6, 10, {1: LIST})
    assert again.judge() == watchdog.Stop("wrong_lists", 6)


def test_a_run_on_showdown_is_not_stopped_for_wrong_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(watchdog, "on_showdown", lambda events: object())
    refused(tmp_path / "run", 1, 10, {1: LIST, 2: LIST, 3: LIST})
    assert judge(tmp_path).judge() is None


def test_a_record_that_cannot_be_read_stops_its_generation_and_is_noted_later(
    tmp_path: Path,
) -> None:
    refused(tmp_path / "run", 1, 10, {})
    write(tmp_path / "run/generations/g000001/refused-games/x.json", [])
    assert judge(tmp_path).judge() == watchdog.Stop("unreadable_generation", 1)
    later = judge(tmp_path)
    assert later.count_refused(1) == refused_games.Counted()
    assert later.notes == ["generation 1: its refused games: ValueError"]
    refused(tmp_path / "run", 2, 10, {1: LIST})
    later.done = 2
    (tmp_path / "run.watch").mkdir()
    (tmp_path / "run.watch/accepted-stop-1.json").write_text("{")
    state = later.refused_state()
    assert state is not None
    assert (state["wrong_list"], state["wrong_list_since_accepted"]) == (1, 1)


@pytest.mark.parametrize("manifest", [{"files": {"refused-games/game-9-aa.json": "a"}}, {}, []])
def test_a_missing_record_stops_its_generation_and_does_not_weaken_the_limit_later(
    tmp_path: Path, manifest: object
) -> None:
    refused(tmp_path / "run", 1, 10, {1: LIST, 2: LIST})
    folder = tmp_path / "run/generations/g000001"
    write(folder / layout.MANIFEST, manifest)
    assert judge(tmp_path).judge() == watchdog.Stop("unreadable_generation", 1)
    later = judge(tmp_path)
    later.done, later.calibrated = 1, True
    refused(tmp_path / "run", 2, 10, {1: LIST})
    assert later.judge() == watchdog.Stop("wrong_lists", 2)  # with the two that are there
    note = "generation 1: its refused games: its manifest or some records are missing"
    assert note in later.notes


def test_only_a_person_starts_the_count_of_wrong_lists_again(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(refused_games, "count", lambda folder: refused_games.Counted(3, 0))
    monkeypatch.setattr(refused_games, "native_games", lambda folder: 10)
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    stop = host / "run.watch/stop.json"
    before = stop.read_bytes()
    assert json.loads(before)["cause"] == "wrong_lists"
    # However often a supervisor starts it again, the run stays stopped.
    for _ in range(3):
        assert start(host, "--forfeit-at", "0") == watchdog.EXIT_REFUSED
    assert stop.read_bytes() == before
    assert not list((host / "run.watch").glob("accepted-stop-*"))
    assert json.loads(before)["generation"] == 1
    stop.rename(host / "run.watch/accepted-stop-1.json")
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads(stop.read_text())["generation"] == 2
    found = watched(host)[1]["refused_games"]
    assert (found["wrong_list"], found["wrong_list_since_accepted"]) == (6, 3)


def test_the_state_counts_the_refused_games_only_when_there_are_any(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1)
    found, _ = watch(tmp_path, FakeChild(0))
    found.run()
    state = tmp_path / "run.watch/watch.json"
    assert "refused_games" not in json.loads(state.read_text())
    refused(tmp_path / "run", 2, 10, {1: LIST})
    found, said = watch(tmp_path, FakeChild(0))
    found.run()
    counted = {"wrong_list": 1, "refused_choice": 0, "wrong_list_since_accepted": 1}
    assert json.loads(state.read_text())["refused_games"] == counted
    assert any("ALERT: generation 2" in line for line in said)
