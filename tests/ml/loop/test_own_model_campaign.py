"""The battles of the check with the run's own model: what is played, added and written, and what a
start refuses.

A stand-in plays the battles: a small program in place of Node that writes shard lines and a result
by the same options as the campaign's own commands."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_admission import fresh_seed
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import read_native_check_result_text
from areneon_ml.loop import own_model_campaign as module
from areneon_ml.loop.native_check_rule import load_native_check_rule
from areneon_ml.loop.own_model_check import OwnModelCheckError
from areneon_ml.loop.pair_campaign import CampaignError
from areneon_ml.loop.run_limits import is_secret

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "fixtures/contracts/v1/native-check-result/valid/closed-only.json"
FORK, HEAD = "f" * 40, "9" * 40
FIRST, LAST = 400_000, 400_019
NODE = """#!{python}
import json, sys, time
from pathlib import Path
assert sys.argv.pop(1) == "--no-wasm-code-gc"
mode, words = sys.argv[2], sys.argv[3:]
here = Path(__file__).parent
fake = json.loads((here / "fake.json").read_text())
if mode == "host":
    print(json.dumps({{"fork_commit": "{fork}", "native_sha256": fake.get("build", "0") * 64}}))
    sys.exit(0)
real = "--pair-real-teams" in words
words = [w for w in words if w != "--pair-real-teams"]
o = dict(zip(words[::2], words[1::2])) | ({{"--pair-real-teams": "yes"}} if real else {{}})
with (here / "calls").open("a") as calls:
    calls.write(json.dumps([mode, o]) + "\\n")
if mode == "refusals":
    Path(o["--out"]).write_text("asked")
    sys.exit(0)
assert (mode == "shard") == ("--refusals" in o)
if mode == "shard":
    assert Path(o["--refusals"]).read_text() == "asked"
first, end, out = int(o["--from"]), int(o["--battles"]), Path(o["--out"])
if mode == "shard":
    k, s = map(int, o["--shard"].split("/"))
    held = [json.loads(l)["index"] for l in out.read_text().splitlines()] if out.exists() else []
    with out.open("a") as handle:
        for i in range(first, end):
            if i % s != k or i in held:
                continue
            if i == fake.get("fail_at"):
                sys.exit(1)
            line = {{"index": i, "exercised": [[]] * 5, "difference": None,
                    "classes": [["c1", "c2"] if n < fake.get("shown", 5) else ["c1"]
                                for n in range(5)]}}
            if i == fake.get("differs_at"):
                line["difference"] = {{"step": 1}}
            if i == fake.get("unplayable_at"):
                line = {{"index": i, "unplayable": {{}}}}
            handle.write(json.dumps(line) + "\\n")
            handle.flush()
    sys.exit(0)
lines = [json.loads(l) for f in o["--shards"].split(",") for l in Path(f).read_text().splitlines()]
assert sorted(b["index"] for b in lines) == list(range(first, end))
result = json.loads(Path(r"{sample}").read_text())
played = [b for b in lines if "unplayable" not in b]
last = int(o["--declared-last"])
n = lambda b: 5 if b["difference"] is None else b["difference"]["step"] + 1
steps = lambda bs: sum(map(n, bs))
differs = [b["index"] for b in played if b["difference"] is not None]
result["corpus"] |= {{"first_index": first, "declared_last_index": last, "last_index": end - 1,
                     "extra_steps": steps([b for b in played if b["index"] > last])}}
result["closed"] = {{"battles": len(played), "steps": steps(played)}}
result["classes"] = [{{"id": c, "steps": sum(c in s for b in played for s in b["classes"][:n(b)])}}
                     for c in ("c1", "c2")]
result["unplayable"] = [{{"index": b["index"], "word": "pair-actor-forfeit"}}
                        for b in lines if "unplayable" in b]
result["differing_battles"] = len(differs)
result["differences"] = [
    {{"index": i, "step": 1, "mode": "natural", "kind": "state", "seat": None}} for i in differs]
result["differing_entities"] = [
    {{"id": "move:a", "battles": len(differs), "first_index": differs[0]}}] if differs else []
sys.path[:0] = {paths!r}
from areneon_contracts.contracts import jcs
out.write_bytes(jcs(result) + b"\\n")
"""


class Machine:
    """A run with a declared check, the stand-in and the command on them."""

    def __init__(self, root: Path, rule: dict[str, Any]) -> None:
        self.root, self.run_dir = root, root / "run"
        self.out = root / f"run.check-{FIRST}"
        self.run_dir.mkdir()
        backend = {"backend_commit": FORK, "backend_format": 1, "admission_hash": "e" * 64}
        config = {
            "generation": {"backends": [backend]},
            "team_dataset": {"path": "data", "dataset_hash": "d" * 64},
        }
        (self.run_dir / "run-config.json").write_bytes(jcs(config) + b"\n")
        node = root / "node"
        paths = [p for p in sys.path if p]
        node.write_text(NODE.format(python=sys.executable, fork=FORK, sample=SAMPLE, paths=paths))
        node.chmod(node.stat().st_mode | stat.S_IXUSR)
        self.declared: dict[str, Any] = {
            "generation": 30,
            "first_index": FIRST,
            "last_index": LAST,
            "rule_hash": sha256_hex(jcs(rule)),
            "campaign_commit": HEAD,
            "campaign_seed": fresh_seed(FORK, 1),
            "team_dataset_hash": "d" * 64,
            "outcome": None,
        }
        self.fake()

    def fake(self, **facts: Any) -> None:
        (self.root / "fake.json").write_text(json.dumps(facts))

    def calls(self, mode: str) -> list[dict[str, str]]:
        file = self.root / "calls"
        lines = file.read_text().splitlines() if file.exists() else []
        return [options for of, options in map(json.loads, lines) if of == mode]

    def __call__(self, *more: str) -> int:
        return module.main(
            ["--run-dir", str(self.run_dir), "--generation", "30",
             "--engine-data", str(self.root / "table.json"), "--node", str(self.root / "node"),
             "--python", str(self.root / "python"), "--processes", "2", *more],
            poll=0.02, any_rule=True,
        )  # fmt: skip

    def result(self) -> dict[str, Any]:
        return read_native_check_result_text((self.out / "result.json").read_text())


@pytest.fixture
def rule() -> dict[str, Any]:
    found = load_native_check_rule()
    found["check_2"] |= {"min_steps": 100, "min_class_steps": 20, "max_extra_steps": 100}
    return found


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: dict[str, Any]) -> Machine:
    for name in list(os.environ):
        if is_secret(name):
            monkeypatch.delenv(name)
    made = Machine(tmp_path, rule)
    monkeypatch.setattr(module, "load_native_check_rule", lambda: rule)
    monkeypatch.setattr(module, "class_names", lambda: ["c1", "c2"])
    monkeypatch.setattr(module, "checkout_commit", lambda: HEAD)
    monkeypatch.setattr(module, "open_declaration", lambda *_: made.declared)
    monkeypatch.setattr(
        module, "pair_identity", lambda *_, **__: {"policy_id": "policy:" + "5" * 64}
    )
    return made


def test_it_plays_the_declared_battles_and_writes_a_result_that_passes(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(machine.run_dir.iterdir())
    assert machine() == module.DONE
    said = capsys.readouterr().out
    assert "20 battles, 100 compared steps" in said
    assert "PASS" in said
    assert "record-check --result" in said
    corpus = machine.result()["corpus"]
    assert (corpus["first_index"], corpus["declared_last_index"]) == (FIRST, LAST)
    assert (corpus["last_index"], corpus["extra_steps"]) == (LAST, 0)
    shards = machine.calls("shard")
    assert sorted(o["--shard"] for o in shards) == ["0/2", "1/2"]
    assert {(o["--from"], o["--battles"]) for o in shards} == {(str(FIRST), str(LAST + 1))}
    assert all("--pair-tests" not in o for o in shards)
    (asked,) = machine.calls("refusals")
    assert {o["--refusals"] for o in shards} == {asked["--out"]}
    assert asked["--pool"] == shards[0]["--pool"]
    (check,) = machine.calls("check")
    assert (check["--campaign-commit"], check["--admission-hash"]) == (HEAD, "e" * 64)
    assert check["--pair-generation"] == "30"
    assert "--shard" not in check
    assert sorted(machine.run_dir.iterdir()) == before, "the run is only read"
    # Once more: nothing is played again.
    assert machine() == module.DONE
    assert len(machine.calls("shard")) == 2


def test_battles_are_added_for_a_class_that_was_seen_too_rarely(machine: Machine) -> None:
    machine.declared["last_index"] = FIRST + 15
    machine.fake(shown=1)  # 16 steps of c2, and 80 in all
    assert machine() == module.DONE
    corpus = machine.result()["corpus"]
    assert corpus["declared_last_index"] == FIRST + 15
    assert corpus["last_index"] > FIRST + 15
    assert 0 < corpus["extra_steps"] <= 100
    assert machine.result()["classes"][1]["steps"] >= 20


def test_no_more_is_added_than_the_rule_allows_and_the_result_is_then_no_pass(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(shown=0)
    assert machine() == module.FAILED
    assert "NO PASS: 0 steps of class c2" in capsys.readouterr().out
    assert 0 < machine.result()["corpus"]["extra_steps"] <= 100


def test_a_difference_ends_nothing_before_every_declared_battle_is_played(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(differs_at=FIRST + 3, unplayable_at=FIRST + 5)
    assert machine() == module.FAILED
    said = capsys.readouterr().out
    assert said.index(f"DIFFER in battle {FIRST + 3}") < said.index("20 battles")
    assert "THE ENGINES DIFFER in 1 battles" in said
    result = machine.result()
    assert result["corpus"]["last_index"] == LAST
    assert result["closed"] == {"battles": 19, "steps": 18 * 5 + 2}
    assert [d["index"] for d in result["differences"]] == [FIRST + 3]
    assert [u["index"] for u in result["unplayable"]] == [FIRST + 5]


def test_it_goes_on_from_whole_battles_and_refuses_other_settings(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.fake(fail_at=FIRST + 9)
    assert machine() == module.UNFINISHED
    assert not (machine.out / "result.json").exists()
    machine.fake(build="1")
    assert machine() == module.WRONG
    assert "other settings" in capsys.readouterr().out
    assert machine("--processes", "3") == module.WRONG
    machine.fake()
    assert machine() == module.DONE
    held = [
        json.loads(line)["index"]
        for file in (machine.out / "shards").iterdir()
        for line in file.read_text().splitlines()
    ]
    assert sorted(held) == list(range(FIRST, LAST + 1))
    # Without its state the hours and the added battles are unknown.
    (machine.out / "campaign.json").write_text('{"format":"x"}')
    assert machine() == module.WRONG
    (machine.out / "campaign.json").unlink()
    assert machine() == module.WRONG
    assert "is missing beside battles" in capsys.readouterr().out


def test_the_limit_in_hours_stops_it(machine: Machine) -> None:
    assert machine("--max-hours", "0.0000001") == module.UNFINISHED


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rule_hash", "0" * 64),
        ("campaign_commit", "0" * 40),
        ("campaign_seed", "0" * 64),
        ("team_dataset_hash", "0" * 64),
    ],
)
def test_what_was_declared_is_what_is_played(
    machine: Machine, capsys: pytest.CaptureFixture[str], field: str, value: str
) -> None:
    machine.declared[field] = value
    assert machine() == module.WRONG
    assert field in capsys.readouterr().out
    assert not machine.out.exists()


def test_a_credential_or_a_changed_rule_or_no_declaration_is_refused(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MY_TOKEN", "x")
    assert machine() == module.WRONG
    monkeypatch.delenv("MY_TOKEN")

    def refuse(*_: object) -> None:
        raise OwnModelCheckError("no open declaration")

    monkeypatch.setattr(module, "open_declaration", refuse)
    assert machine() == module.WRONG
    assert "no open declaration" in capsys.readouterr().out


def test_battles_to_add_follow_the_rule(rule: dict[str, Any]) -> None:
    known = rule | {"classes": ["c1"]}
    battle = {"steps": 5, "classes": {"c1": 5}, "differs": False}
    played = {FIRST + i: battle for i in range(10)}
    last = FIRST + 9
    # 50 steps are missing: ten battles, and a margin.
    assert 10 < module.battles_to_add(played, last, known) <= 12
    assert module.battles_to_add({}, last, known) == 0
    assert module.battles_to_add({FIRST: battle | {"differs": True}}, last, known) == 0
    # Never past the end of the range.
    end = rule["battle_ranges"]["check_2"]["last"]
    assert module.battles_to_add({end - 1: battle}, end, known) == 1


def test_the_classes_are_those_of_the_reviewed_file() -> None:
    assert "redirection" in module.class_names()


def test_the_commit_of_a_clean_checkout_alone_is_taken(tmp_path: Path) -> None:
    with pytest.raises(CampaignError, match="no git checkout"):
        module.checkout_commit(tmp_path)

    def git(*words: str) -> str:
        names = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        done = subprocess.run(
            ["git", *names, *words], cwd=tmp_path, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    git("init", "-q")
    (tmp_path / "a").write_text("1")
    git("add", "a")
    git("commit", "-q", "-m", "a")
    assert module.checkout_commit(tmp_path) == git("rev-parse", "HEAD")
    (tmp_path / "a").write_text("2")
    with pytest.raises(CampaignError, match="changed files"):
        module.checkout_commit(tmp_path)


# ---- a run on real teams ----


def on_real_teams(machine: Machine, field: str) -> None:
    """The same run with ``field`` in its config, below a private directory."""
    folder = machine.root / "private-data/runs"
    folder.mkdir(parents=True)
    machine.root.chmod(0o700)
    machine.run_dir = machine.run_dir.rename(folder / "run")
    machine.run_dir.chmod(0o700)
    machine.out = folder / f"run.check-{FIRST}"
    file = machine.run_dir / "run-config.json"
    file.write_bytes(jcs(json.loads(file.read_text()) | {field: {"data_class": "private"}}) + b"\n")


@pytest.mark.parametrize("field", ["private_pool", "public_teams"])
def test_a_network_that_learned_on_real_teams_is_checked_in_private(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    on_real_teams(machine, field)
    asked: list[Any] = []
    monkeypatch.setattr(module, "assert_owner_start", lambda *given: asked.append(given))
    before = os.umask(0o022)
    try:
        assert machine() == module.DONE
    finally:
        os.umask(before)
    assert len(asked) == (field == "private_pool")
    assert all("--pair-real-teams" in line for line in shard_lines(machine))
    for path in (machine.out, *machine.out.rglob("*")):
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0, path.name


def shard_lines(machine: Machine) -> list[str]:
    return [line for line in (machine.root / "calls").read_text().splitlines() if "shard" in line]


def test_the_owners_run_is_not_checked_without_their_yes(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    on_real_teams(machine, "private_pool")
    monkeypatch.setenv("CLAUDECODE", "1")
    assert machine() == module.WRONG
    assert "agent" in capsys.readouterr().out
    assert not machine.out.exists()


def test_a_run_on_real_teams_in_an_open_place_is_refused(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    on_real_teams(machine, "public_teams")
    machine.run_dir.chmod(0o755)
    assert machine() == module.WRONG
    assert "mode 0700" in capsys.readouterr().out
    assert machine.calls("shard") == []
