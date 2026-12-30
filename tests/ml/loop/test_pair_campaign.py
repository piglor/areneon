"""The pair's part of the campaign: the order, the stops, going on, and the files at the end.

A stand-in plays the battles: a small program in place of Node that writes shard lines by the same
options, and one in place of Python that writes an evaluation."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import signal
import stat
import subprocess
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
from areneon_ml.loop import pair_tests, tether
from areneon_ml.loop.native_check_rule import RULE_FILE, load_native_check_rule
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
assert sys.argv.pop(1) == "--no-wasm-code-gc"
o = dict(zip(sys.argv[3::2], sys.argv[4::2]))
here = Path(__file__).parent
if sys.argv[2] == "host":
    facts = json.loads((here / "fake.json").read_text())
    if facts.get("no_module"):
        sys.exit(1)
    print(json.dumps({{"fork_commit": "f" * 40, "native_sha256": facts.get("build", "0") * 64}}))
    sys.exit(0)
with (here / "calls").open("a") as calls:
    calls.write(json.dumps(sys.argv[2 if sys.argv[2] == "refusals" else 3:]) + "\\n")
if sys.argv[2] == "refusals":
    Path(o["--out"]).write_text("asked")
    sys.exit(0)
assert Path(o["--refusals"]).read_text() == "asked"
fake = json.loads((here / "fake.json").read_text())
k, s = map(int, o["--shard"].split("/"))
out = Path(o["--out"])
if out.exists():  # a line cut short is dropped, as `readShard` does
    out.write_text("".join(l for l in out.read_text().splitlines(True) if l.endswith("\\n")))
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
    if i == fake.get("dies_at"):
        while "opens_at" in fake and not (here / "opened").exists():
            time.sleep(0.01)
        died = here / "died"
        died.write_text(died.read_text() + "x" if died.exists() else "x")
        if len(died.read_text()) <= fake["deaths"]:
            with out.open("a") as handle:
                handle.write(fake.get("torn", ""))
            os.kill(os.getpid(), 5)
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
        if i == fake.get("opens_at"):
            (here / "opened").touch()
            time.sleep(60)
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
            "team_dataset": {"path": str(root / "data"), "dataset_hash": "d" * 64},
        }
        self.teams("data", 4)
        self.start = self.run_dir / "generations/g000000"
        self.start.mkdir(parents=True)
        (self.start / "learner-0.safetensors").write_bytes(b"state")
        files = {"learner-0.safetensors": hashlib.sha256(b"state").hexdigest()}
        manifest = jcs({"generation": 0, "files": files}) + b"\n"
        (self.start / "manifest.json").write_bytes(manifest)
        (self.run_dir / "run-config.json").write_bytes(jcs(config) + b"\n")
        for name, text in (("node", NODE), ("python", PYTHON)):
            file = root / name
            file.write_text(text.format(python=sys.executable, policy=POLICY))
            file.chmod(file.stat().st_mode | stat.S_IXUSR)
        self.fake()

    def teams(self, name: str, validation: int) -> Path:
        """A dataset, as far as its size is read."""
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        splits = [{"split": "validation", "teams": validation}]
        (folder / "manifest.json").write_text(json.dumps({"splits": splits}))
        return folder

    def fake(self, **facts: Any) -> None:
        (self.root / "fake.json").write_text(json.dumps({"steps": 5, **facts}))

    def calls(self) -> list[list[str]]:
        file = self.root / "calls"
        return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []

    def __call__(self, *more: str, ask: Callable[[str], str] = lambda _: "yes") -> int:
        return module.main(
            ["--run-dir", str(self.run_dir), "--generation", "40",
             "--engine-data", str(self.root / "table.json"), "--node", str(self.root / "node"),
             "--python", str(self.root / "python"),
             "--processes", "2", *more],
            ask=ask, poll=0.02, any_rule=True,
        )  # fmt: skip

    def end(self) -> tuple[str, str | None, int | None]:
        """How it ended; the list says the same, and lists what is there with its hash."""
        state = json.loads((self.out / "campaign.json").read_text())
        record = json.loads((self.out / "files.json").read_text())
        assert record["state"] == state["state"]
        assert {"campaign.json", "pair-identity.json"} <= {e["path"] for e in record["files"]}
        for entry in record["files"]:
            data = (self.out / entry["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]
            # A shard whose process was ended before its first whole line is empty.
            assert data == b"" or data.endswith(b"\n") or "shard-" not in entry["path"]
        return state["state"], state["cause"], state["battle"]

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
    monkeypatch.setattr("getpass.getuser", lambda: "ubuntu")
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
        "schema_version": 1, "data_class": "synthetic", "run_key": "key", "state": "passed",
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
    read = {p.relative_to(machine.run_dir).as_posix() for p in machine.run_dir.rglob("*.*")}
    start = "generations/g000000"
    assert read == {
        "run-config.json", f"{start}/manifest.json", f"{start}/learner-0.safetensors"
    }, "only read"  # fmt: skip
    # once more: nothing is played again, and the list is the same
    calls = len(machine.calls())
    assert machine() == module.DONE
    assert len(machine.calls()) == calls
    assert json.loads((machine.out / "files.json").read_text()) == record


def test_a_passed_campaign_goes_on_to_more_battles_when_asked(machine: Machine) -> None:
    assert machine() == module.DONE
    before = {p.name: p.read_bytes() for p in (machine.out / "shards").iterdir()}
    tests = machine.indices("tests")
    results = (machine.out / "pair-tests.json").read_bytes()
    calls = len(machine.calls())
    assert machine("--battles", "128") == module.DONE
    assert machine.end() == ("passed", None, None)
    assert machine.indices("shards") == [i for i in range(128) if i % 4 == 3]
    for name, data in before.items():
        assert (machine.out / "shards" / name).read_bytes().startswith(data), "kept, not replayed"
    assert machine.indices("tests") == tests
    assert (machine.out / "pair-tests.json").read_bytes() == results
    added = [call[0] for call in machine.calls()[calls:]]
    assert added == ["refusals", "--fork-commit", "--fork-commit"], "two shards, and no test again"
    # once more, with the number and without it: nothing is played, the list is the same
    record = (machine.out / "files.json").read_bytes()
    assert machine("--battles", "128") == machine() == module.DONE
    assert len(machine.calls()) == calls + 3
    assert (machine.out / "files.json").read_bytes() == record


def test_a_first_start_may_ask_for_more_battles(machine: Machine) -> None:
    assert machine("--battles", "96") == module.DONE
    assert machine.indices("shards") == [i for i in range(96) if i % 4 == 3]


@pytest.mark.parametrize("battles", ["60", "66", "132"])
def test_only_whole_rounds_of_the_campaigns_own_battles_can_be_asked_for(
    machine: Machine, capsys: pytest.CaptureFixture[str], battles: str
) -> None:
    assert machine("--battles", battles) == module.WRONG
    assert "from 64 to 128" in capsys.readouterr().out
    assert machine.calls() == []


def test_fewer_battles_than_were_played_are_refused_and_change_nothing(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine("--battles", "128") == module.DONE
    record = (machine.out / "files.json").read_bytes()
    assert machine("--battles", "96") == module.WRONG
    assert "--battles 128" in capsys.readouterr().out
    assert (machine.out / "files.json").read_bytes() == record
    assert machine.end() == ("passed", None, None)


def test_an_extension_cut_short_is_not_passed_and_goes_on(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine() == module.DONE
    machine.fake(fail_at=87)
    assert machine("--battles", "128") == module.UNFINISHED
    machine.fake()
    # without the number the same command would call half of an extension passed
    assert machine() == module.WRONG
    assert "--battles" in capsys.readouterr().out
    assert machine("--battles", "128") == module.DONE
    assert machine.indices("shards") == [i for i in range(128) if i % 4 == 3]


def test_asking_about_an_extension_does_not_take_the_pass_away(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine() == module.DONE
    record = (machine.out / "files.json").read_bytes()
    more = ("--battles", "128")
    assert machine(*more, "--estimate-only") == module.DONE
    assert machine(*more, ask=lambda _: "no") == module.UNFINISHED
    assert machine(*more, "--max-hours", "0.0000001") == module.UNFINISHED
    assert capsys.readouterr().out.count("Nothing was added, so the campaign stays passed") == 3
    assert machine.end() == ("passed", None, None)
    assert machine.indices("shards") == [i for i in range(64) if i % 4 == 3]
    before, after = (
        {e["path"]: e["sha256"] for e in json.loads(text)["files"] if e["path"] != "campaign.json"}
        for text in (record, (machine.out / "files.json").read_bytes())
    )
    assert after == before, "only the hours used differ"


def test_an_added_battle_that_could_not_be_finished_takes_the_pass_away(machine: Machine) -> None:
    assert machine() == module.DONE
    machine.fake(fail_at=67)
    assert machine("--battles", "128") == module.UNFINISHED
    assert machine.end()[0] == "stopped"


def test_a_difference_in_the_added_battles_ends_the_whole_campaign(machine: Machine) -> None:
    assert machine() == module.DONE
    machine.fake(differs_at=99)
    assert machine("--battles", "128") == module.FAILED
    assert machine.end() == ("difference", None, 99)
    machine.fake()
    assert machine("--battles", "128") == module.FAILED, "more battles do not mend it"


def test_the_commands_name_the_pair_the_pool_and_the_native_engine(machine: Machine) -> None:
    assert machine("--member", "m1") == module.DONE
    shard = next(c for c in machine.calls() if c[-2] == "--pair-tests")
    options = dict(zip(shard[::2], shard[1::2], strict=True))
    assert options["--fork-commit"] == "f" * 40
    assert options["--pool"] == f"dataset:{machine.root / 'data'}"
    assert options["--pair-member"] == "m1"
    assert (options["--from"], options["--battles"]) == ("0", "64")
    assert options["--native-python"] == str(machine.root / "python")
    (evaluation,) = [c for c in machine.calls() if "progress" in c]
    assert evaluation[evaluation.index("--anchor-games") + 1] == "4"
    assert evaluation[evaluation.index("--member") + 1] == "m1"


def test_other_teams_of_the_strength_test_are_played_and_fixed_at_the_first_start(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run's own dataset can be too small; the campaign's battles still come from it."""
    machine.teams("data", 3)
    others, name = machine.teams("others", 4), "a" * 64
    given = ("--eval-dataset-dir", str(others), "--eval-dataset-hash", name)
    assert machine(*given, "--estimate-only") == module.DONE
    assert machine() == module.WRONG
    assert "other settings" in capsys.readouterr().out
    assert machine("--eval-dataset-dir", str(others), "--eval-dataset-hash", "b" * 64) == (
        module.WRONG
    )
    assert machine(*given) == module.DONE
    (evaluation,) = [c for c in machine.calls() if "progress" in c]
    assert evaluation[evaluation.index("--eval-dataset-dir") + 1] == str(others)
    assert evaluation[evaluation.index("--eval-dataset-hash") + 1] == name
    shard = next(c for c in machine.calls() if "--shard" in c)
    assert shard[shard.index("--pool") + 1] == f"dataset:{machine.root / 'data'}"
    state = json.loads((machine.out / "campaign.json").read_text())
    assert state["settings"]["evaluation_dataset_hash"] == name


def test_without_that_option_the_command_and_the_settings_are_as_before(machine: Machine) -> None:
    assert machine() == module.DONE
    (evaluation,) = [c for c in machine.calls() if "progress" in c]
    assert "--eval-dataset-dir" not in evaluation
    state = json.loads((machine.out / "campaign.json").read_text())
    assert "evaluation_dataset_hash" not in state["settings"]


@pytest.mark.parametrize(
    ("words", "says"),
    [
        (("--eval-dataset-dir", "x"), "go together"),
        (("--eval-dataset-dir", "x", "--eval-dataset-hash", "short"), "64 lower-case"),
        (("--eval-dataset-dir", "/nowhere", "--eval-dataset-hash", "a" * 64), "cannot read"),
    ],
)
def test_a_wrong_choice_of_teams_is_a_wrong_request(
    machine: Machine, capsys: pytest.CaptureFixture[str], words: tuple[str, ...], says: str
) -> None:
    assert machine(*words) == module.WRONG
    assert says in capsys.readouterr().out
    assert machine.calls() == []


def test_what_the_strength_test_needs_is_asked_before_the_first_battle(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.teams("data", 3)
    assert machine() == module.WRONG
    assert "T2 needs 2 pairs of validation teams, the dataset has 1" in capsys.readouterr().out
    machine.teams("data", 4)
    learner = machine.start / "learner-0.safetensors"
    learner.unlink()  # pruned, as an older generation's
    assert machine() == module.WRONG
    assert "generation 0 is not whole" in capsys.readouterr().out
    assert machine.calls() == [], "nothing was played"
    assert not (machine.out / "campaign.json").exists()
    learner.write_bytes(b"state")
    assert machine() == module.DONE
    # the evaluation is there now, so neither is needed again
    learner.unlink()
    machine.teams("data", 3)
    assert machine() == module.DONE


def test_the_engine_is_asked_once_which_teams_it_refuses_before_any_battle(
    machine: Machine,
) -> None:
    assert machine() == module.DONE
    first, *others = machine.calls()
    asked = machine.out / "logs/refused-teams.json"
    assert first[0] == "refusals"
    assert not [c for c in others if c[0] == "refusals"]
    options = dict(zip(first[1::2], first[2::2], strict=True))
    assert options["--out"] == str(asked)
    shard = next(c for c in others if "--shard" in c)
    given = dict(zip(shard[::2], shard[1::2], strict=True))
    assert given["--refusals"] == str(asked)
    for name in ("--pool", "--fork-commit", "--native-python", "--native-threads"):
        assert options[name] == given[name]
    listed = json.loads((machine.out / "files.json").read_text())["files"]
    assert not [e for e in listed if "refused" in e["path"]]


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
    said = capsys.readouterr().out
    assert "The same command goes on" in said
    assert "these files must still be saved" in said
    assert not (machine.out / "pair-tests.health.json").exists()
    assert machine.end() == ("stopped", "not_agreed", None)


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
    (machine.out / "campaign.json").write_bytes(jcs({**state, "used_ms": 5 * 3_600_000}) + b"\n")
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
    assert machine.end() == ("hours_used", None, None)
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
    assert machine.end() == ("tests_failed", name.lower(), None)
    state = json.loads((machine.out / "campaign.json").read_text())
    assert state["tests"][name.lower()] == found, "the figures are kept"
    assert not (machine.out / "pair-tests.json").exists()


def test_a_pair_that_plays_at_random_plays_no_campaign(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(random=True)
    assert machine() == module.FAILED
    assert "T3 is not passed" in capsys.readouterr().out
    assert not (machine.out / "shards").exists()
    assert machine.end() == ("tests_failed", "t3", None)
    # an end like this is final: nothing is played or judged again
    calls = len(machine.calls())
    machine.fake()
    assert machine() == module.FAILED
    assert len(machine.calls()) == calls


def test_the_one_pair_of_the_exception_plays_on_and_t3_is_not_called_passed(
    machine: Machine, rule: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(random=True)
    rule["pair_exception"] |= {"policy_id": POLICY, "found_ppm": 0}
    assert machine() == module.DONE
    said = capsys.readouterr().out
    assert "T3 is NOT passed (0 ppm, needed 200000)" in said
    assert "ADR-031 E31.6 allows exactly this pair" in said
    assert "T3 passed" not in said
    assert machine.indices("shards") == [i for i in range(64) if i % 4 == 3]
    assert json.loads((machine.out / "pair-tests.json").read_text())["t3"]["distance_ppm"] == 0


@pytest.mark.parametrize("other", [{"policy_id": "policy:" + "0" * 64}, {"found_ppm": 1}])
def test_the_exception_of_another_pair_or_figure_starts_no_campaign(
    machine: Machine, rule: dict[str, Any], other: dict[str, Any]
) -> None:
    machine.fake(random=True)
    rule["pair_exception"] |= {"policy_id": POLICY, "found_ppm": 0} | other
    assert machine() == module.FAILED
    assert machine.end() == ("tests_failed", "t3", None)
    assert not (machine.out / "shards").exists()


def test_a_test_that_cannot_be_measured_may_be_tried_again(
    machine: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cannot(*_: Any) -> Any:
        raise pair_tests.PairTestsError("T2: the evaluation record cannot be read")

    good = pair_tests.strength
    monkeypatch.setattr(pair_tests, "strength", cannot)
    assert machine() == module.UNFINISHED
    assert machine.end() == ("stopped", "not_measured", None)
    monkeypatch.setattr(pair_tests, "strength", good)
    assert machine() == module.DONE


def test_battles_shorter_than_the_samples_are_made_up_for(machine: Machine) -> None:
    assert machine("--estimate-only") == module.DONE
    machine.fake(steps=1)
    assert machine() == module.FAILED, "then the campaign itself has too few steps"
    assert machine.end() == ("rule_not_met", "too_few", None)
    assert len(machine.indices("tests")) >= 4 * 40


@pytest.mark.parametrize(
    ("facts", "message", "end"),
    [
        ({"differs_at": 7}, "the engines differ in battle 7", ("difference", None, 7)),
        ({"unplayable_at": 7}, "battle 7 could not be played", ("unplayable", None, 7)),
        ({"refused": 2}, "refused too many sheet blocks", ("rule_not_met", "refused", None)),
    ],
)
def test_what_makes_the_campaign_worthless_ends_it_and_is_listed_to_be_saved(
    machine: Machine,
    capsys: pytest.CaptureFixture[str],
    facts: dict[str, Any],
    message: str,
    end: tuple[str, str | None, int | None],
) -> None:
    machine.fake(**facts)
    assert machine() == module.FAILED
    said = capsys.readouterr().out
    assert message in said
    assert "THE CAMPAIGN DID NOT PASS" in said
    assert "These files must still be saved" in said
    assert machine.end() == end
    if end[2] is not None:
        assert 7 in machine.indices("shards"), "the battle itself is in the listed files"
    listed = (machine.out / "files.json").read_bytes()
    calls = len(machine.calls())
    machine.fake()
    assert machine() == module.FAILED, "it is not forgotten"
    assert len(machine.calls()) == calls
    assert (machine.out / "files.json").read_bytes() == listed


def test_a_file_that_names_the_machines_user_is_not_listed(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(says="/home/somebody/x")
    assert machine() == module.WRONG
    assert "names this machine's user or a home directory" in capsys.readouterr().out
    assert not (machine.out / "files.json").exists()
    assert not (machine.out / "pair-tests.health.json").exists(), "known after the sample alone"


def test_while_it_plays_no_list_says_how_it_ended(machine: Machine) -> None:
    assert machine("--estimate-only") == module.DONE
    assert machine.end()[0] == "stopped"
    seen: list[bool] = []

    def ask(_: str) -> str:
        seen.append((machine.out / "files.json").exists())
        return "yes"

    assert machine(ask=ask) == module.DONE
    assert seen == [False]
    # cut off between its end and the list: the next start writes the list
    (machine.out / "files.json").unlink()
    assert machine() == module.DONE
    assert machine.end() == ("passed", None, None)


def test_after_a_failed_process_the_same_command_goes_on(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(fail_at=35)
    assert machine() == module.UNFINISHED
    assert "failed: see its file in logs/" in capsys.readouterr().out
    before = machine.indices("shards")
    assert 35 not in before
    file = machine.out / "shards" / "shard-007.jsonl"
    assert machine.end() == ("stopped", "process_failed", None)
    whole = file.read_bytes() if file.exists() else b""
    file.write_bytes(whole + b'{"half a')
    machine.fake()
    module.cut_torn_lines(machine.out)
    assert file.read_bytes() == whole
    assert machine() == module.DONE
    assert set(before) < set(machine.indices("shards"))
    assert len([c for c in machine.calls() if "progress" in c]) == 1, "T2 is not played again"


def test_a_battle_process_that_dies_is_started_again(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(dies_at=35, deaths=2, torn='{"index": 35, "difference": null, "ha')
    assert machine() == module.DONE
    said = capsys.readouterr().out
    assert "shards-003 died (exit code 133): started again, try 2 of 3" in said
    assert "try 3 of 3" in said
    assert machine.end() == ("passed", None, None)
    played = machine.indices("shards")
    assert len(played) == len(set(played)), "whole battles are kept and not played again"
    same = [c for c in machine.calls() if "3/8" in c and any("shards/" in word for word in c)]
    assert len(same) == 3
    assert same[0] == same[1] == same[2], "the same battles, and so the same seeds"


def test_a_battle_process_that_dies_each_time_ends_the_start(machine: Machine) -> None:
    machine.fake(dies_at=35, deaths=99)
    assert machine() == module.UNFINISHED
    assert machine.end() == ("stopped", "process_failed", None)
    assert (machine.root / "died").read_text() == "x" * module.SHARD_STARTS
    machine.fake()
    assert machine() == module.DONE, "the same command still goes on"


def test_a_process_that_says_why_it_ends_is_not_started_again(machine: Machine) -> None:
    machine.fake(fail_at=35)
    assert machine() == module.UNFINISHED
    calls = [c for c in machine.calls() if "3/8" in c and any("shards/" in word for word in c)]
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("torn", "end"),
    [
        ('{"index": 35, "exercised": [], "difference": {"step": 0}, "ms": {}}\n', "difference"),
        ('{"index": 35, "exercised": [], "difference": {"st', "stopped"),
        ('{"index": 35, "exer', "stopped"),
    ],
)
def test_a_battle_that_may_have_ended_in_a_difference_is_not_played_again(
    machine: Machine, torn: str, end: str
) -> None:
    machine.fake(dies_at=35, deaths=1, torn=torn)
    assert machine() != module.DONE
    assert machine.end()[0] == end
    assert (machine.root / "died").read_text() == "x"


def test_a_process_ended_before_its_first_line_leaves_an_empty_shard_and_the_next_start_plays_it(
    machine: Machine,
) -> None:
    machine.fake(opens_at=7, dies_at=35, deaths=1, torn='{"index": 35, "exer')
    assert machine() == module.UNFINISHED
    assert machine.end()[0] == "stopped"
    assert (machine.out / "shards" / "shard-007.jsonl").read_bytes() == b""
    machine.fake()
    assert machine() == module.DONE
    assert machine.indices("shards") == list(range(3, 64, 4))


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
    assert machine.end() == ("stopped", "signal", None)
    machine.fake()
    assert machine() == module.DONE


def test_other_settings_a_second_start_and_a_credential_are_refused(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert machine("--estimate-only") == module.DONE
    assert machine("--processes", "3") == module.WRONG
    assert "--processes 2" in capsys.readouterr().out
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
    assert module.processes_of(None, None) >= 1
    assert module.processes_of(None, 3) == 3
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert module.ask_terminal("?") == "yes"


@pytest.mark.parametrize(
    "words", [["--max-hours", "0"], ["--max-hours", "nan"], ["--processes", "0"]]
)
def test_a_limit_is_a_number_above_nothing(machine: Machine, words: list[str]) -> None:
    with pytest.raises(SystemExit):
        machine(*words)


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("the file /home/li/x", True),
        ("C:\\\\Users\\\\li", True),
        ('"\\/home\\/somebody"', True),
        ("run of li, today", True),
        ('{"by":"LI"}', True),
        ('"\\u006ci"', True),
        ("ability:flowerveil move:light", False),
        ("li2 and gen9li", False),
        ("a homely place", False),
    ],
)
def test_a_name_is_found_as_a_word_and_not_by_chance(text: str, names: bool) -> None:
    assert module.person(text, "li") is names
    assert module.person("run of ubuntu", "ubuntu") is False


def test_nothing_is_played_before_somebody_can_answer(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert machine(ask=module.ask_terminal) == module.WRONG
    assert "give --max-hours" in capsys.readouterr().out
    assert machine.calls() == []
    assert machine("--estimate-only", ask=module.ask_terminal) == module.DONE


def test_a_full_disk_is_known_at_the_start(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(module, "FREE_BYTES", 1 << 62)
    assert machine() == module.WRONG
    assert "of disk are free" in capsys.readouterr().out
    assert machine.calls() == []


@pytest.mark.parametrize("broken", [b"", b"{", b'{"format":"other"}\n', b"[]\n", None])
def test_the_hours_used_are_never_forgotten(
    machine: Machine, capsys: pytest.CaptureFixture[str], broken: bytes | None
) -> None:
    assert machine("--estimate-only") == module.DONE
    calls = len(machine.calls())
    if broken is None:
        (machine.out / "campaign.json").unlink()
    else:
        (machine.out / "campaign.json").write_bytes(broken)
    assert machine() == module.WRONG
    assert "are unknown" in capsys.readouterr().out
    assert len(machine.calls()) == calls
    kept = machine.out / "campaign.json"
    assert (kept.read_bytes() if kept.exists() else None) == broken, "nor written over"


def test_another_native_module_is_another_campaign(machine: Machine) -> None:
    assert machine("--estimate-only") == module.DONE
    machine.fake(build="1")
    assert machine() == module.WRONG
    machine.fake(no_module=True)
    assert machine() == module.WRONG
    machine.fake()
    assert machine() == module.DONE


def test_only_the_committed_rule_is_taken(
    tmp_path: Path, machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    module.refuse_changed_rule()
    name = RULE_FILE.relative_to(REPO)

    def git(*words: str) -> None:
        who = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *who, *words], cwd=tmp_path, check=True, capture_output=True)

    copy = tmp_path / name
    copy.parent.mkdir(parents=True)
    copy.write_bytes(RULE_FILE.read_bytes())
    git("init", "-q")
    with pytest.raises(module.CampaignError, match="not the committed one"):
        module.refuse_changed_rule(tmp_path)
    git("add", str(name))
    git("commit", "-q", "-m", "x")
    module.refuse_changed_rule(tmp_path)
    copy.write_bytes(copy.read_bytes() + b" ")
    with pytest.raises(module.CampaignError, match="not the committed one"):
        module.refuse_changed_rule(tmp_path)
    with pytest.raises(SystemExit):  # and there is no option for it
        machine("--any-rule")


def test_a_start_waits_for_what_an_earlier_one_left(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {**os.environ, tether.MARK: module.mark_of(machine.out)}
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
    try:
        # Popen returns before the kernel has set up the environment: wait until the mark shows
        deadline = time.monotonic() + 10
        while left.pid not in tether.marked(env[tether.MARK]):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        monkeypatch.setattr(module, "LEFT_SECONDS", 0.5)
        monkeypatch.setattr(module.wait_for_left, "__kwdefaults__", {"end": False, "seconds": 0.5})
        assert machine() == module.WRONG
        assert "earlier start of this campaign are still running" in capsys.readouterr().out
        assert machine.calls() == []
        module.wait_for_left(machine.out, end=True, seconds=20)
        assert left.wait(10) == -signal.SIGKILL
    finally:
        left.kill()
        left.wait()
    assert machine() == module.DONE


def test_only_known_files_are_listed(machine: Machine) -> None:
    assert machine() == module.DONE
    for stray in ("pair-tests.json.part", ".campaign.json.partial", "tests/notes.txt", "x.json"):
        (machine.out / stray).write_text("x")
    names = {p.relative_to(machine.out).as_posix() for p in module.saved_files(machine.out)}
    assert not {n for n in names if "part" in n or "notes" in n or n == "x.json"}
