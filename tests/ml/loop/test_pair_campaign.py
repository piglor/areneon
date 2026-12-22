"""The pair's part of the campaign: the order, the stops, going on, and the files at the end.

A stand-in plays the battles: a small program in place of Node that writes shard lines by the same
options, and one in place of Python that writes an evaluation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import stat
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs
from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.loop import pair_campaign as module
from areneon_ml.loop import pair_tests
from areneon_ml.loop.native_check_rule import load_native_check_rule
from areneon_ml.loop.pair_identity import PairIdentityError
from areneon_ml.loop.run_limits import is_secret

POLICY = "policy:" + "e" * 64
IDENTITY = {"policy_id": POLICY, "run_config_hash": "c" * 64, "generation": 40}
FIRST = 1000
GOOD: dict[str, dict[str, Any]] = {
    "t1": {"preview_alarm": False, "battle_alarm": False, "report_sha256": "1" * 64},
    "t2": {"games": 4, "score_lower_bound_ppm": 700_000, "record_sha256": "2" * 64},
}
NODE = """#!{python}
import json, os, sys, time
from pathlib import Path
o = dict(zip(sys.argv[3::2], sys.argv[4::2]))
here = Path(__file__).parent
with (here / "calls").open("a") as calls:
    calls.write(json.dumps(sys.argv[3:]) + "\\n")
fake = json.loads((here / "fake.json").read_text())
k, s = map(int, o["--shard"].split("/"))
out = Path(o["--out"])
held = [json.loads(l)["index"] for l in out.read_text().splitlines()] if out.exists() else []
first, end = int(o["--from"]), int(o["--battles"])
assert all(first <= i < end for i in held), "an earlier start's battles are out of the range"
if out.parent.name == "shards":
    assert Path(o["--pair-tests"]).exists()
mixes = ["uniform-all", "random-legal", "pending-first", "pair"]
for i in range(first, end):
    if i % s != k or i in held:
        continue
    if i == fake.get("fail_at"):
        sys.exit(1)
    if i == fake.get("hang_at"):
        time.sleep(60)
    mix = mixes[i % 4]
    move = "move:a" if mix == "pair" and not fake.get("random") else f"move:{{'bc'[i // 4 % 2]}}"
    line = {{
        "source": {{"actor_mix": {{"pair": {{"policy_id": "{policy}"}}}}}},
        "index": i, "battle_id": f"fresh/{{mix}}/{{i}}",
        "exercised": [[move]] * fake["steps"], "difference": None,
        "ms": {{"record": 1500, "natural": 250, "forced": 250}},
    }}
    if mix == "pair":
        line["blocks"] = {{"requests": 100, "refused": fake.get("refused", 0)}}
    if i == fake.get("differs_at"):
        line["difference"] = {{"step": 0}}
    if i == fake.get("unplayable_at"):
        line = {{"source": line["source"], "index": i, "unplayable": {{}}}}
    if fake.get("says"):
        line["note"] = fake["says"]
    with out.open("a") as handle:
        handle.write(json.dumps(line) + "\\n")
"""
PYTHON = """#!{python}
import json, sys
from pathlib import Path
o = sys.argv
with (Path(__file__).parent / "calls").open("a") as calls:
    calls.write(json.dumps(o[1:]) + "\\n")
to = Path(o[o.index("--progress-dir") + 1]) / f"g{{int(o[o.index('--generation') + 1]):06d}}"
to.mkdir(parents=True)
(to / "progress.json").write_text("{{}}")
(to / "games.jsonl").write_text("not saved")
"""


class Machine:
    """A run, the stand-ins and the command on them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.run_dir = root / "run"
        self.out = root / "run.campaign"
        self.run_dir.mkdir()
        config = {
            "seeds": {"run_key": "key"},
            "team_dataset": {"path": "data", "dataset_hash": "d" * 64},
        }
        (self.run_dir / "run-config.json").write_bytes(jcs(config) + b"\n")
        for name, text in (("node", NODE), ("python", PYTHON)):
            file = root / name
            file.write_text(text.format(python=sys.executable, policy=POLICY))
            file.chmod(file.stat().st_mode | stat.S_IXUSR)
        self.fake()

    def fake(self, **facts: Any) -> None:
        (self.root / "fake.json").write_text(json.dumps({"steps": 5, **facts}))

    def calls(self) -> list[list[str]]:
        file = self.root / "calls"
        return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []

    def __call__(self, *more: str, ask: Callable[[str], str] = lambda _: "yes") -> int:
        return module.main(
            ["--run-dir", str(self.run_dir), "--generation", "40",
             "--engine-data", str(self.root / "table.json"), "--node", str(self.root / "node"),
             "--python", str(self.root / "python"), "--native", str(self.root / "native"),
             "--processes", "2", *more],
            ask=ask, poll=0.02,
        )  # fmt: skip

    def indices(self, folder: str) -> list[int]:
        files = (self.out / folder).glob("shard-*.jsonl")
        return sorted(json.loads(x)["index"] for f in files for x in f.read_text().splitlines())


@pytest.fixture
def rule(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    found = load_native_check_rule()
    found["check_1"] |= {"min_battles": 64, "min_pair_battles": 16, "min_pair_steps": 80}
    found["pair_tests"] |= {"t2_games": 4, "t3_steps_per_group": 60}
    found["battle_ranges"] = {
        "check_1": {"first": 0, "last": 127},
        "check_2": {"first": 128, "last": 255},
        "pair_tests": {"first": FIRST, "last": FIRST + 399},
    }
    monkeypatch.setattr(module, "load_native_check_rule", lambda: found)
    monkeypatch.setattr(pair_tests, "load_native_check_rule", lambda: found)
    # both halves of a scripted player's battles use the same two moves
    found["pair_tests"]["t3_scripted_distance_below_ppm"] = 1_000_000
    return found


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: dict[str, Any]) -> Machine:
    def health(_run: Path, _generation: int, _table: Path, file: Path) -> dict[str, Any]:
        file.write_text("{}")
        return GOOD["t1"]

    for name in list(os.environ):
        if is_secret(name):
            monkeypatch.delenv(name)
    monkeypatch.setattr(module, "pair_identity", lambda *_: IDENTITY)
    monkeypatch.setattr(pair_tests, "pair_identity", lambda *_: IDENTITY)
    monkeypatch.setattr(pair_tests, "health", health)
    monkeypatch.setattr(pair_tests, "strength", lambda *_: GOOD["t2"])
    monkeypatch.setattr(module, "machine_words", lambda: [b"/home/somebody"])
    return Machine(tmp_path)


def test_it_tests_then_plays_the_pairs_quarter_and_lists_what_to_save(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine() == module.DONE
    said = capsys.readouterr().out
    order = ["small sample", "Estimate:", "T1 passed", "T2 passed", "T3 passed", "16 battles",
             "DONE", "must be saved", "Do not give the machine back"]  # fmt: skip
    places = [said.index(text) for text in order]
    assert places == sorted(places)
    assert machine.indices("shards") == [i for i in range(64) if i % 4 == 3]
    tested = machine.indices("tests")
    assert tested == list(range(FIRST, FIRST + len(tested)))
    assert len(tested) * 5 // 4 >= 60, "each group has its steps"
    record = json.loads((machine.out / "files.json").read_text())
    assert {k: v for k, v in record.items() if k != "files"} == {
        "schema_version": 1, "data_class": "synthetic", "run_key": "key",
        "run_config_hash": "c" * 64, "generation": 40, "dataset_hashes": ["d" * 64],
    }  # fmt: skip
    paths = [entry["path"] for entry in record["files"]]
    assert paths == sorted(paths)
    assert {p for p in paths if "shard-" not in p} == {
        "campaign.json", "pair-identity.json", "pair-tests.json", "pair-tests.health.json",
        "progress/g000040/progress.json",
    }  # fmt: skip
    for entry in record["files"]:
        data = (machine.out / entry["path"]).read_bytes()
        assert (len(data), hashlib.sha256(data).hexdigest()) == (entry["size"], entry["sha256"])
    listed = {machine.out / p for p in paths}
    others = {p for p in machine.out.rglob("*") if p.is_file()} - listed
    assert {p.relative_to(machine.out).parts[0] for p in others} == {"logs", ".lock", "files.json"}
    results = json.loads((machine.out / "pair-tests.json").read_text())
    assert (results["policy_id"], results["t2"]) == (POLICY, GOOD["t2"])
    assert [p.name for p in machine.run_dir.iterdir()] == ["run-config.json"], "only read"
    # once more: nothing is played again, and the list is the same
    calls = len(machine.calls())
    assert machine() == module.DONE
    assert len(machine.calls()) == calls
    assert json.loads((machine.out / "files.json").read_text()) == record


def test_the_commands_name_the_pair_the_pool_and_the_native_engine(machine: Machine) -> None:
    assert machine("--member", "m1") == module.DONE
    shard = next(c for c in machine.calls() if c[-2] == "--pair-tests")
    options = dict(zip(shard[::2], shard[1::2], strict=True))
    assert options["--fork-commit"] == module.fork_commit()
    assert options["--pool"] == f"dataset:{REPO / 'data'}"
    assert options["--pair-member"] == "m1"
    assert (options["--from"], options["--battles"]) == ("0", "64")
    assert options["--native-module"] == str(machine.root / "native/python")
    (evaluation,) = [c for c in machine.calls() if "progress" in c]
    assert evaluation[evaluation.index("--anchor-games") + 1] == "4"
    assert evaluation[evaluation.index("--member") + 1] == "m1"


def test_the_estimate_alone_plays_the_sample_alone(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine("--estimate-only") == module.DONE
    assert "hours to go" in capsys.readouterr().out
    assert not (machine.out / "shards").exists()
    sampled = machine.indices("tests")
    pair = [i for i in sampled if i % 4 == 3]
    assert len(pair) == 2 * module.SAMPLE_PAIR
    assert machine() == module.DONE
    assert set(sampled) <= set(machine.indices("tests")), "the sample is part of T3"


def test_a_sample_larger_than_t3_is_kept_whole(machine: Machine, rule: dict[str, Any]) -> None:
    rule["pair_tests"]["t3_steps_per_group"] = 5
    assert machine() == module.DONE
    assert len(machine.indices("tests")) >= 2 * 4 * module.SAMPLE_PAIR


def test_without_a_yes_nothing_starts(machine: Machine, capsys: pytest.CaptureFixture[str]) -> None:
    assert machine(ask=lambda _: "no") == module.UNFINISHED
    assert "The same command goes on" in capsys.readouterr().out
    assert not (machine.out / "pair-tests.health.json").exists()


def test_a_limit_replaces_the_question_and_must_hold_the_estimate(machine: Machine) -> None:
    def never(_: str) -> str:
        raise AssertionError("asked")

    assert machine("--max-hours", "0.01", ask=never) == module.UNFINISHED
    assert not (machine.out / "pair-tests.health.json").exists()
    assert machine("--max-hours", "5", ask=never) == module.DONE


def test_the_hours_of_every_start_count(machine: Machine) -> None:
    assert machine("--estimate-only") == module.DONE
    state = json.loads((machine.out / "campaign.json").read_text())
    assert state["used_ms"] > 0
    (machine.out / "campaign.json").write_text(json.dumps({**state, "used_ms": 5 * 3_600_000}))
    assert machine("--max-hours", "5") == module.UNFINISHED


def test_the_limit_stops_what_is_playing(machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.fake(hang_at=31)
    monkeypatch.setattr(module, "agree", lambda *_: None)
    assert machine("--estimate-only") == module.DONE
    file = machine.out / "campaign.json"
    state = json.loads(file.read_text())
    limit = (state["used_ms"] + 4000) / 3_600_000
    began = time.monotonic()
    assert machine("--max-hours", str(limit)) == module.UNFINISHED
    assert time.monotonic() - began < 30, "the hanging battle is ended"
    machine.fake()
    assert machine() == module.DONE


@pytest.mark.parametrize(
    ("part", "over", "name"),
    [("health", {"battle_alarm": True}, "T1"), ("strength", {"score_lower_bound_ppm": 1}, "T2")],
)
def test_a_test_not_passed_ends_it_before_the_next(  # noqa: PLR0913, PLR0917
    machine: Machine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    part: str,
    over: dict[str, Any],
    name: str,
) -> None:
    found = GOOD["t1" if name == "T1" else "t2"] | over
    monkeypatch.setattr(pair_tests, part, lambda *_: found)
    assert machine() == module.FAILED
    assert f"{name} is not passed" in capsys.readouterr().out
    assert ("progress" in str(machine.calls())) == (name == "T2")
    assert not (machine.out / "shards").exists()
    assert not (machine.out / "files.json").exists()


def test_a_pair_that_plays_at_random_or_cannot_be_measured_plays_no_campaign(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(random=True)
    assert machine() == module.FAILED
    assert "T3 is not passed" in capsys.readouterr().out
    assert not (machine.out / "shards").exists()

    def cannot(*_: Any) -> Any:
        raise pair_tests.PairTestsError("T2: the evaluation record cannot be read")

    monkeypatch.setattr(pair_tests, "strength", cannot)
    assert machine() == module.FAILED


def test_battles_shorter_than_the_samples_are_made_up_for(machine: Machine) -> None:
    assert machine("--estimate-only") == module.DONE
    machine.fake(steps=1)
    assert machine() == module.FAILED, "then the campaign itself has too few steps"
    assert len(machine.indices("tests")) >= 4 * 40


@pytest.mark.parametrize(
    ("facts", "message"),
    [
        ({"differs_at": 7}, "the engines differ in battle 7"),
        ({"unplayable_at": 7}, "battle 7 could not be played"),
        ({"refused": 2}, "the belief refused more sheet blocks"),
        ({"says": "/home/somebody/x"}, "names this machine's user or home"),
    ],
)
def test_what_makes_the_campaign_worthless_ends_it(
    machine: Machine, capsys: pytest.CaptureFixture[str], facts: dict[str, Any], message: str
) -> None:
    machine.fake(**facts)
    assert machine() == module.FAILED
    assert message in capsys.readouterr().out
    assert not (machine.out / "files.json").exists()
    if "differs_at" in facts:  # and it is not forgotten
        machine.fake()
        assert machine() == module.FAILED


def test_after_a_failed_process_the_same_command_goes_on(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(fail_at=35)
    assert machine() == module.UNFINISHED
    assert "failed: see its file in logs/" in capsys.readouterr().out
    before = machine.indices("shards")
    assert 35 not in before
    file = machine.out / "shards" / "shard-007.jsonl"
    with file.open("a") as handle:
        handle.write("")
    machine.fake()
    assert machine() == module.DONE
    assert set(before) < set(machine.indices("shards"))
    assert len([c for c in machine.calls() if "progress" in c]) == 1, "T2 is not played again"


def test_a_line_half_written_is_left_for_later(tmp_path: Path) -> None:
    file = tmp_path / "s.jsonl"
    battle = {"index": 3, "exercised": [[]], "difference": None, "ms": {"record": 2}}
    whole = json.dumps(battle) + "\n"
    file.write_text(whole + whole[:20])
    shards = module.Shards()
    shards.look(tmp_path / "none.jsonl")
    shards.look(file)
    assert list(shards.of(tmp_path)) == [3]
    file.write_text(whole + json.dumps({**battle, "index": 7}) + "\n")
    shards.look(file)
    assert sorted(shards.of(tmp_path)) == [3, 7]


def test_a_signal_ends_the_processes_and_keeps_the_battles(machine: Machine) -> None:
    machine.fake(hang_at=35)

    def later() -> None:
        until = time.monotonic() + 60
        while 27 not in machine.indices("shards") and time.monotonic() < until:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=later)
    thread.start()
    began = time.monotonic()
    assert machine() == module.UNFINISHED
    thread.join()
    assert time.monotonic() - began < 50, "the hanging battle did not run out"
    machine.fake()
    assert machine() == module.DONE


def test_other_settings_a_second_start_and_a_credential_are_refused(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine("--estimate-only") == module.DONE
    assert machine("--processes", "3") == module.WRONG
    assert "--processes 2" in capsys.readouterr().out
    monkeypatch.setattr(module, "fork_commit", lambda: "0" * 40)
    assert machine() == module.WRONG
    monkeypatch.undo()
    with (machine.out / ".lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(module.CampaignError, match="another start"), module.locked(machine.out):
            pass
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    assert machine() == module.WRONG
    assert "a credential is set" in capsys.readouterr().out


def test_a_pair_that_cannot_be_named_or_a_run_without_teams_is_a_wrong_request(
    machine: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    (machine.run_dir / "run-config.json").write_text("{}")
    assert machine() == module.WRONG

    def unknown(*_: Any) -> Any:
        raise PairIdentityError("no such generation")

    monkeypatch.setattr(module, "pair_identity", unknown)
    assert machine() == module.WRONG


def test_the_plan_counts_only_what_is_left(rule: dict[str, Any]) -> None:
    played = {FIRST + i: {"steps": 10, "ms": 3_600_000} for i in range(8)}
    whole = module.plan_of(rule, played, 2)
    assert (whole.test_first, whole.end) == (FIRST, 64)
    assert whole.test_end == FIRST + 4 * 7  # 60 steps and a tenth more, 10 steps a battle
    # 7 battles of four players and 16 of the pair on two processes, 16 games one after another
    assert whole.test_hours == pytest.approx(1.25 * (7 * 4 / 2 + 16))
    assert whole.hours == pytest.approx(whole.test_hours + 1.25 * 16 / 2)
    left = module.plan_of(rule, played, 2, tested=True, done=12)
    assert left.test_hours == 0
    assert left.hours == pytest.approx(1.25 * 4 / 2)
    with pytest.raises(module.CampaignError, match="sample is not complete"):
        module.plan_of(rule, {FIRST: played[FIRST]}, 2)


def test_the_machines_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert module.installed_node(tmp_path) == "node"
    (tmp_path / ".tmp/run-host").mkdir(parents=True)
    (tmp_path / ".tmp/run-host/installed.json").write_text('{"node_bin": "/n/bin"}')
    assert module.installed_node(tmp_path) == "/n/bin/node"
    assert module.processes_of(tmp_path / "none", None) >= 1
    assert module.processes_of(tmp_path / "none", 3) == 3
    monkeypatch.setattr("getpass.getuser", lambda: "somebody")
    assert b"somebody" in module.machine_words()
    monkeypatch.setattr("getpass.getuser", lambda: "ubuntu")
    assert len(module.machine_words()) == 1
    with pytest.raises(module.CampaignError, match="does not name the native"):
        module.fork_commit(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(module.CampaignError, match="give --max-hours"):
        module.ask_terminal("?")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert module.ask_terminal("?") == "yes"


@pytest.mark.parametrize(
    "words", [["--max-hours", "0"], ["--max-hours", "nan"], ["--processes", "0"]]
)
def test_a_limit_is_a_number_above_nothing(machine: Machine, words: list[str]) -> None:
    with pytest.raises(SystemExit):
        machine(*words)
