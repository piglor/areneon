"""The watchdog: each stop fires at its generation and not before, and a good run is left alone."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.inspector.checkpoint_health import Alarm, HealthError, Report, RoleReport
from areneon_ml.loop import layout, watchdog
from areneon_ml.loop.metrics import metrics_path
from areneon_ml.loop.plateau import Plateau
from areneon_ml.loop.prune import Pruner
from areneon_ml.loop.run_limits import INSTALLED

from tests.ml.loop.test_run_limits import CONFIG, limits, write

GOOD = {"battle": {"clip_fraction": 0.1, "approx_kl": 0.01}, "preview": {"clip_fraction": 0.9}}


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


def test_a_generation_waits_for_its_metrics_and_does_without_lost_ones(tmp_path: Path) -> None:
    found, run = judge(tmp_path), tmp_path / "run"
    commit(run, 1)
    commit(run, 2, metrics=False)
    assert found.judge() is None
    assert found.done == 1
    commit(run, 3)
    assert found.judge() is None
    assert found.done == 3
    assert "no metrics" in found.notes[-1]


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


def test_a_warm_started_run_is_only_noted(tmp_path: Path) -> None:
    found = judge(tmp_path, lambda run, generation: report_of(alarm=True, warm=True))
    commit(tmp_path / "run", 1)
    assert found.judge() is None
    assert any("WARNING preview" in note for note in found.notes)


def test_a_check_that_cannot_be_made_stops_the_run(tmp_path: Path) -> None:
    def check(run: Path, generation: int) -> Report:
        raise HealthError("the stream cannot be read")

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
        Plateau(judged.run_dir, judged.limits, folder, ["false"], [], {"PATH": os.environ["PATH"]}),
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
    assert child.signals == []
    assert not (tmp_path / "run.watch" / watchdog.STOP).exists()
    state = json.loads((tmp_path / "run.watch" / watchdog.WATCH).read_text())
    assert (state["judged_generation"], state["used_seconds"]) == (1, 45)
    assert said[0].startswith("watchdog: generation 1 judged")


def test_the_hours_of_every_start_count_together(tmp_path: Path) -> None:
    child = FakeChild()
    found, _ = watch(tmp_path, child, used=9.5 * 3600)
    assert found.run() == watchdog.EXIT_STOPPED
    assert child.signals == [signal.SIGTERM]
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


def test_a_full_disk_stops_and_a_child_that_ignores_sigterm_is_killed(tmp_path: Path) -> None:
    child = FakeChild(stubborn=True)
    found, _ = watch(tmp_path, child, disk=lambda path: 900)
    assert found.run() == watchdog.EXIT_STOPPED
    assert child.signals == [signal.SIGTERM, signal.SIGKILL]
    assert stop_record(tmp_path)["cause"] == "disk"


def push_state(tmp: Path, confirmed: int, run_key: str = "a-run") -> None:
    layout.write_json(tmp / "run" / layout.CONFIG, {"seeds": {"run_key": "a-run"}})
    entries = []
    for g in range(confirmed + 1):
        manifest = layout.generation_dir(tmp / "run", g) / layout.MANIFEST
        write(manifest, g)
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


def test_a_run_that_has_gone_flat_is_stopped(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1)
    child = FakeChild()
    found, said = watch(tmp_path, child, limits={"plateau_every": 1, "plateau_results": 1})
    ended = FakeChild(ends_after=0)
    found.plateau.playing = (1, ended)
    found.plateau._score = lambda generation: 510_000  # type: ignore[method-assign]
    assert found.run() == watchdog.EXIT_STOPPED
    assert stop_record(tmp_path)["cause"] == "plateau"
    assert "watchdog: generation 1: scores 51.0% against generation 0" in said
    state = json.loads((tmp_path / "run.watch" / watchdog.WATCH).read_text())
    assert state["plateau"] == [[1, 510_000]]


def test_the_last_generation_of_a_finished_run_is_judged_too(tmp_path: Path) -> None:
    commit(tmp_path / "run", 1, forfeits=50)
    found, said = watch(tmp_path, FakeChild(ends_after=0))
    assert found.run() == watchdog.EXIT_STOPPED
    assert said[-1] == "watchdog: stopped the run at generation 1: forfeits"


def test_the_disk_share_is_read(tmp_path: Path) -> None:
    assert 0 <= watchdog.disk_used_permille(tmp_path) <= 1000


# ---- the command, with a real child ----

LOOP = """
import json, signal, sys, time
from pathlib import Path

args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
run = Path(args["--run-dir"])
signal.signal(signal.SIGTERM, lambda *_: (run / "cleaned").touch() or sys.exit(143))
for g in range(1, int(args["--generations"]) + 1):
    folder = run / "generations" / f"g{g:06d}"
    folder.mkdir(parents=True)
    (folder / "train-report.json").write_text(json.dumps({"battle": {}}))
    lost = 9 if args["--forfeit-at"] == str(g) else 0
    (folder / "generation.json").write_text(json.dumps({"forfeits": lost, "games": [{}] * 10}))
    (run / "metrics").mkdir(exist_ok=True)
    (run / "metrics" / f"g{g:06d}.json").write_text(json.dumps({"phase_ms": {"play": 1}}))
if args["--forfeit-at"] != "0":
    time.sleep(60)
"""


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git checkout with a finished setup (no native engine), a config and limits."""
    monkeypatch.setattr(watchdog, "POLL_SECONDS", 0.05)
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
    assert (host / "run/generations/g000003").is_dir()


def test_a_stopped_run_cleans_up_and_is_not_started_again(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    began = time.monotonic()
    assert start(host, "--forfeit-at", "2") == watchdog.EXIT_STOPPED
    assert time.monotonic() - began < 30
    assert (host / "run/cleaned").exists()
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
    state = json.loads(path.read_text()) | {"used_seconds": 36_000, "plateau": [[25, 600_000]]}
    path.write_text(json.dumps(state))
    assert start(host, "--forfeit-at", "0") == watchdog.EXIT_STOPPED
    assert json.loads((host / "run.watch/stop.json").read_text())["cause"] == "max_hours"
    assert json.loads(path.read_text())["plateau"] == [[25, 600_000]]


def test_old_bulk_files_go_only_once_the_bucket_holds_them(tmp_path: Path) -> None:
    run = tmp_path / "run"
    streams = [layout.generation_dir(run, g) / "stream.jsonl" for g in range(5)]
    layout.write_file(streams[0], b"x")
    for g in range(1, 5):
        commit(run, g)
        layout.write_file(streams[g], b"x")

    def left(**options: Any) -> list[int]:
        found, _ = watch(tmp_path, FakeChild(ends_after=0), pruner=Pruner(run, 1), **options)
        assert found.run() == 0
        return [g for g, path in enumerate(streams) if path.exists()]

    many = {"max_unpushed_generations": 9}
    assert left(limits=many) == [0, 1, 2, 3, 4]  # nothing is confirmed
    push_state(tmp_path, 1)
    assert left(limits=many) == [2, 3, 4]
    push_state(tmp_path, 4)
    assert left(limits=many | {"plateau_every": 3}) == [3, 4]  # the match of generation 3 is on
    assert left(limits=many) == [4]  # the newest stays


def test_a_push_state_that_does_not_fit_ends_the_pruning_not_the_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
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


def test_a_signal_to_the_watchdog_ends_it() -> None:
    with pytest.raises(SystemExit) as caught:
        watchdog._raise_exit(signal.SIGTERM, None)
    assert caught.value.code == 143
