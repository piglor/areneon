"""scripts/learning_rate_pilot.py: two runs that differ only in the rate, and a verdict by the rule fixed before."""

# ruff: noqa: E501
from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.native_profile import parse_profile

from scripts import learning_rate_pilot as lp
from scripts import native_profile as base
from scripts import speed_test as st

ROOT = Path(__file__).resolve().parents[2]
DECLARED = st.read_json(ROOT / lp.DECLARATION)
STEADY, RISING = lp.Run("steady", 6101), lp.Run("rising", 6101)
#: A small pilot with the declared rule: three generations, matches at the first and the last.
SMALL = DECLARED | {
    "generations": 3,
    "evaluation": DECLARED["evaluation"] | {"games": {"1": 4, "3": 8}},
}


# ---- what is played ----


def test_the_variants_differ_only_in_the_rate_and_the_epochs() -> None:
    steady, rising = (lp.run_config(ROOT, DECLARED, run) for run in (STEADY, RISING))
    assert [c["seeds"].pop("run_key") for c in (steady, rising)] == [STEADY.key, RISING.key]
    ppo = [c.pop("ppo") for c in (steady, rising)]
    assert steady == rising
    assert steady["seeds"] == {"init_preview": 6101, "init_battle": 6102, "learner": 6103}
    changed = {k for k in ppo[0] | ppo[1] if ppo[0].get(k) != ppo[1].get(k)}
    assert changed == {"epochs", "learning_rate_schedule"}


def test_the_runs_are_the_experiments_control_arm_without_damage_rows() -> None:
    config = lp.run_config(ROOT, DECLARED, RISING)
    assert "sheet_regimes" not in config
    assert set(config["model"]["encoder"]["options"]) == {
        "candidate_matchup",
        "recent_history",
        "history_facts",
    }
    assert config["model"]["encoder"]["max_moves"] == 9
    assert config["experiment_arm"] is True
    read = read_run_config(config)  # the loop's own reader takes it
    assert read.ppo.epochs == 2


def test_another_size_than_the_templates_is_refused() -> None:
    with pytest.raises(lp.Refused, match="not the template's"):
        lp.run_config(ROOT, DECLARED | {"games": 2304}, STEADY)


def test_a_rate_is_taken_by_its_name() -> None:
    assert lp.rate(ROOT, "steady") == {"epochs": 4, "learning_rate_micro": 30}
    with pytest.raises(lp.Refused, match="rising, steady"):
        lp.rate(ROOT, "fast")


def test_both_matches_play_the_same_games() -> None:
    assert DECLARED["evaluation"]["games"] == {"10": 1000, "20": 1000}


def test_the_seeds_are_not_the_experiments() -> None:
    used = {seed + i for seed in DECLARED["seeds"] for i in range(len(lp.SEEDED))}
    assert len(used) == 6
    assert not used & set(range(5101, 5204))


def test_the_evaluation_teams_are_a_set_of_their_own() -> None:
    own = st.read_json(ROOT / DECLARED["evaluation"]["teams"])
    final = st.read_json(ROOT / "config/evaluation/sheet-policy-teams.json")
    assert len(own["sets"]) == 1
    for key in ("dataset_id", "generation_seed", "assignment_seed", "dataset_hash"):
        assert own["sets"][0][key] not in {one[key] for one in final["sets"]}
    assert own | {"sets": []} == final | {"sets": []}
    assert own["usable_teams_min"] >= max(DECLARED["evaluation"]["games"].values())


# ---- the command lines ----


@pytest.fixture
def stage(tmp_path: Path) -> lp.Stage:
    for name in ("config", "fixtures"):
        (tmp_path / name).symlink_to(ROOT / name)
    installed = st.Installed(Path("/node/bin"), tmp_path / "ledger.jsonl", tmp_path / "seat.json")
    return lp.Stage(tmp_path, SMALL, installed, vcpus=12)


def test_the_loop_is_started_as_a_run_of_the_experiment(stage: lp.Stage) -> None:
    step = lp.loop_step(stage, STEADY)
    words = " ".join(step.argv)
    assert "--unaudited-experiment" not in words
    assert "--native-wave" in words
    assert f"--native-profile {stage.root / lp.PROFILES['L4']}" in words
    assert "--learner-micro-batch 64" in words, "the speed test's own number"
    larger = replace(stage, micro_batch=256)
    assert "--learner-micro-batch 256" in " ".join(lp.loop_step(larger, STEADY).argv)
    assert "--generations 3 " in words
    assert "--load-processes 4" in words
    service = json.loads(step.env["ARENEON_WAVE_SERVICE_COMMAND"])
    assert "areneon_ml.native_play.service" in service
    assert "--device" not in service


def test_each_gpu_has_settings_made_for_it_and_no_other_gpu_is_taken() -> None:
    names = {"L4": "NVIDIA L4, 23034", "A100": "NVIDIA A100-SXM4-40GB, 40960"}
    assert lp.PROFILES.keys() == names.keys()
    assert lp.PROFILES["L4"] == "config/native-play/colab-l4-v3.json"  # the pilot's runs
    for gpu, path in lp.PROFILES.items():
        profile = st.read_json(ROOT / path)
        assert parse_profile(profile).name == Path(path).stem
        assert profile["machine"]["gpu_name"] == gpu
        for other, printed in names.items():
            if other == gpu:
                st.require_gpu(profile, printed)
                assert st.machine_notes(profile, 12, printed) == []
            else:
                with pytest.raises(st.Refused, match=f"made for an {gpu}"):
                    st.require_gpu(profile, printed)


def test_the_loop_plays_with_the_settings_of_its_gpu(stage: lp.Stage) -> None:
    other = replace(stage, profile=lp.PROFILES["A100"])
    argv = lp.loop_step(other, STEADY).argv
    assert argv[argv.index("--native-profile") + 1] == str(stage.root / lp.PROFILES["A100"])
    assert other.folder(STEADY) != stage.folder(STEADY)


def test_only_a_smoke_measures_the_learners_memory(stage: lp.Stage) -> None:
    assert st.MEMORY_CHECK not in lp.loop_step(stage, STEADY).argv
    small = replace(stage, smoke=True)
    argv = lp.loop_step(small, STEADY).argv
    at = argv.index(st.MEMORY_CHECK)
    assert argv[at + 1 : at + 3] == (str(small.folder(STEADY) / lp.MEMORY), "run")
    assert "areneon_ml.loop" not in argv


def test_networks_made_with_other_settings_are_never_gone_on_with(stage: lp.Stage) -> None:
    other = DECLARED["variants"] | {"steady": {"epochs": 3, "learning_rate_micro": 30}}
    stages = [
        stage,
        replace(stage, micro_batch=256),
        replace(stage, cpu=True),
        replace(stage, smoke=True),
        replace(stage, declaration=SMALL | {"variants": other}),
        replace(stage, declaration=SMALL | {"max_moves": 8}),
        replace(stage, declaration=SMALL | {"generations": 4}),
    ]
    folders = [one.folder(STEADY) for one in stages] + [stage.folder(RISING)]
    folders.append(stage.folder(lp.Run("steady", 6201)))
    assert len({folder.name for folder in folders}) == len(folders)
    # What changes only the speed goes on with the same networks.
    assert replace(stage, vcpus=4).folder(STEADY) == stage.folder(STEADY)


def test_a_run_with_another_micro_batch_begins_anew(stage: lp.Stage, loop: Loop) -> None:
    loop.stops_after = 1
    first = session(stage, loop, match=lambda *_: match_of([1, 1]), deadline=-1.0)
    with pytest.raises(lp.Refused, match="time limit"):
        first.play(STEADY)
    first.pool.shutdown()
    assert lp.committed(stage.folder(STEADY) / "run") != []
    larger = replace(stage, micro_batch=256)
    again = session(larger, loop)
    again.store = st.Store(stage.root / "another")
    assert lp.committed(larger.folder(STEADY) / "run") == []
    loop.stops_after = None
    again.play(STEADY)
    again.wait()
    assert lp.complete(again, STEADY)


def test_without_a_gpu_the_loop_gets_the_small_service(stage: lp.Stage) -> None:
    small = lp.Stage(stage.root, SMALL, stage.installed, vcpus=4, cpu=True, smoke=True)
    step = lp.loop_step(small, STEADY)
    assert "--native-profile" not in step.argv
    assert "--learner-micro-batch" not in step.argv
    assert step.argv[step.argv.index("--native-workers") + 1] == "3"
    service = json.loads(step.env["ARENEON_WAVE_SERVICE_COMMAND"])
    assert service[-len(st.CPU_SERVICE) :] == list(st.CPU_SERVICE)


def test_the_teams_are_made_once(stage: lp.Stage) -> None:
    steps: list[base.Step] = []

    def run(step: base.Step) -> str:
        steps.append(step)
        return ""

    (stage.root / lp.FILES).mkdir(parents=True)
    lp.make_teams(stage, run)
    lp.make_teams(stage, run)
    assert len(steps) == 1
    assert steps[0].argv[-1] == "config/evaluation/rate-pilot-teams.json"
    assert stage.teams == stage.root / lp.FILES / "teams/eval-rate-pilot"


def fake_run(
    monkeypatch: pytest.MonkeyPatch, code: int, out: str = "", do: Callable[[], None] | None = None
) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> SimpleNamespace:
        calls.append(argv)
        if do is not None:
            do()
        return SimpleNamespace(returncode=code, stdout=out, stderr="the reason")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.parametrize("code", [0, 1])
def test_the_health_check_reports_with_and_without_an_alarm(
    stage: lp.Stage, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    calls = fake_run(monkeypatch, code, '{"roles": {}}')
    assert lp.health(stage, Path("/run"), 4) == {"roles": {}}
    assert calls[0][calls[0].index("--generation") + 1] == "4"


def test_a_generation_that_cannot_be_checked_is_not_passed(
    stage: lp.Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_run(monkeypatch, 2, "what it did")
    with pytest.raises(lp.Refused, match=r"could not be checked: the reason \(exit status 2\)"):
        lp.health(stage, stage.root / "r/run", 4)
    assert (stage.root / "r/check-g4.log").read_text() == "what it did\nthe reason"


def record(outcomes: list[dict[str, Any]], match: str = "actor-rule-argmax") -> dict[str, Any]:
    rows = [{"match_id": match, "game": i, "outcome": o} for i, o in enumerate(outcomes)]
    totals = [{"match_id": m, "turns_total": t} for m, t in (("another", 1), (match, 45))]
    return {"matches": totals, "games": [{"match_id": "another", "game": 0, "outcome": {}}, *rows]}


def won(by: str) -> dict[str, Any]:
    return {"kind": "played", "winner": by}


def test_a_match_is_read_pair_by_pair(stage: lp.Stage, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = stage.root / "r/run"
    lost, given = ({"kind": "forfeit", "loser": who} for who in ("candidate", "opponent"))
    outcomes = [won("candidate"), won("tie"), won("opponent"), lost, given, won("candidate")]

    def write() -> None:
        out = stage.root / "r/progress-g2/g000002"
        out.mkdir(parents=True)
        (out / "progress.json").write_text(json.dumps(record(outcomes)))

    calls = fake_run(monkeypatch, 0, do=write)
    assert lp.evaluate(stage, run_dir, 2, 6) == {
        "pairs": [3, 0, 4],
        "ends": {"wins": 2, "losses": 1, "ties": 1, "forfeits": 1, "forfeits_of_opponent": 1},
        "mean_turns": 7.5,
    }
    assert calls[0][:3] == ["nice", "-n", "19"]
    assert calls[0][calls[0].index("--evaluation-key") + 1] == "learning-rate-pilot"
    assert calls[0][calls[0].index("--only-match") + 1] == "actor-rule-argmax"
    with pytest.raises(lp.Refused, match="does not have the 8 games"):
        lp.played_match(record(outcomes), "actor-rule-argmax", 8)


def test_a_match_that_fails_is_said(stage: lp.Stage, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_run(monkeypatch, 1)
    with pytest.raises(lp.Refused, match="match of generation 2 failed: the reason"):
        lp.evaluate(stage, stage.root / "r/run", 2, 6)
    assert (stage.root / "r/match-g2.log").is_file()


# ---- a run directory ----


def commit(run_dir: Path, generation: int, weights: str = "w") -> None:
    """One generation as the loop leaves it."""
    where = run_dir / "generations" / f"g{generation:06d}"
    (where / "episodes").mkdir(parents=True)
    name = f"{weights}{generation}"
    (where / "manifest.json").write_text(
        json.dumps({"checkpoints": {"preview": f"p-{name}", "battle": f"b-{name}"}})
    )
    for file in ("stream.jsonl", f"learner-{generation}.safetensors", "episodes/1.json"):
        (where / file).write_text(name)
    role = {"approx_kl": 0.01, "clip_fraction": 0.1}
    (where / "train-report.json").write_text(json.dumps({"preview": role, "battle": role}))
    for folder in ("checkpoints", "metrics"):
        (run_dir / folder).mkdir(exist_ok=True)
    for part in ("p", "b"):
        (run_dir / "checkpoints" / f"{part}-{name}.safetensors").write_text(name)
    (run_dir / "metrics" / f"g{generation:06d}.json").write_text(
        json.dumps({"phase_ms": {"play": 90_000, "train": 30_500}})
    )
    (run_dir / "native").mkdir(exist_ok=True)
    (run_dir / "native" / f"g{generation:06d}.json").write_text(
        json.dumps({"rescore": {"sampled": 256, "differing": generation}})
    )
    (run_dir / ".lock").touch()
    # Generation 1 holds the start; after it a generation takes 100 seconds.
    os.utime(where / "manifest.json", (0, 1000 + 100 * generation))


def report(spread: float = 0.1, alarm: str | None = None) -> dict[str, Any]:
    alarms = [] if alarm is None else [{"check": alarm, "message": "m"}]
    battle = {"state_spread": 0.2, "start_spread": 0.2, "value_sd": 0.05, "alarms": []}
    return {
        "roles": {"preview": battle | {"state_spread": spread, "alarms": alarms}, "battle": battle}
    }


def test_the_bulky_files_are_the_ones_the_loop_calls_prunable() -> None:
    for name in ("stream.jsonl", "learner-12.safetensors", "episodes/a/b.json", "plan.json"):
        assert (lp.BULKY.fullmatch(name) is not None) == layout.prunable(name)


def test_a_copy_holds_what_the_run_needs_to_go_on(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    for g in range(4):
        commit(run_dir, g)
    partial = run_dir / "generations/.g000004.partial"
    partial.mkdir()
    (partial / "plan.json").touch()
    names = {str(p.relative_to(run_dir)) for p in lp.wanted(run_dir, {1, 3})}
    streams = {n for n in names if n.endswith("stream.jsonl")}
    assert streams == {f"generations/g00000{g}/stream.jsonl" for g in (1, 3)}
    assert {n for n in names if n.endswith("train-report.json")} == {
        f"generations/g00000{g}/train-report.json" for g in range(4)
    }
    stored = {n for n in names if n.startswith("checkpoints/")}
    assert stored == {f"checkpoints/{r}-w{g}.safetensors" for r in "pb" for g in (0, 1, 3)}
    assert ".lock" not in names
    assert not any("partial" in n for n in names)


@pytest.fixture
def keeper(tmp_path: Path) -> lp.Keeper:
    return lp.Keeper(st.Store(tmp_path / "drive"))


def test_the_newest_whole_copy_comes_back(tmp_path: Path, keeper: lp.Keeper) -> None:
    run_dir = tmp_path / "a/run"
    for g in range(3):
        commit(run_dir, g)
        assert keeper.save(STEADY, run_dir, ()) == g
    assert len(list(keeper.store.directory.glob("*.tar.gz"))) == 2
    back = tmp_path / "b/run"
    back.parent.mkdir()
    assert keeper.restore(STEADY, back) == 2
    assert lp.committed(back) == [0, 1, 2]
    # Generation 2 is in the slot generation 0 was in; when it is torn, generation 1 is still there.
    keeper._packed(STEADY, 0).write_bytes(b"torn")
    older = tmp_path / "c/run"
    older.parent.mkdir()
    assert keeper.restore(STEADY, older) == 1
    assert keeper.restore(RISING, tmp_path / "d") is None
    keeper.forget(STEADY)
    assert list(keeper.store.directory.iterdir()) == []


def test_a_generation_finished_while_packing_is_packed_too(
    tmp_path: Path, keeper: lp.Keeper, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "a/run"
    commit(run_dir, 0)
    real = lp.wanted

    def slow(where: Path, whole: Any) -> list[Path]:
        found = real(where, whole)
        if lp.committed(where) == [0]:
            commit(where, 1)
        return found

    monkeypatch.setattr(lp, "wanted", slow)
    assert keeper.save(STEADY, run_dir, ()) == 1


# ---- playing ----


class Loop:
    """Stands in for the training loop: every look at it finishes one more generation."""

    def __init__(self, stage: lp.Stage) -> None:
        self.stage = stage
        self.starts: list[str] = []
        self.weights = "w"
        #: Generations a start makes before it ends by itself, and how it ends.
        self.stops_after: int | None = None
        self.code = 0
        self.says = ""

    def __call__(self, argv: list[str], **given: Any) -> Any:
        config = Path(argv[argv.index("--config") + 1])
        run_dir = Path(argv[argv.index("--run-dir") + 1])
        key = json.loads(config.read_text())["seeds"]["run_key"]
        self.starts.append(key)
        given["stdout"].write(self.says.encode())
        given["stdout"].flush()
        assert given["env"]["PYTHONUNBUFFERED"] == "1"
        phase = {"process": "loop", "phase": "learn", "wall_ms": 1}
        Path(given["env"][st.PHASE_LOG_ENV]).write_text(json.dumps(phase) + "\n")
        child = SimpleNamespace(returncode=None, pid=0, made=0, wait=lambda **_: None)

        def poll() -> int | None:
            done = lp.committed(run_dir)
            target = self.stage.declaration["generations"]
            if (done and done[-1] == target) or child.made == self.stops_after:
                child.returncode = self.code
                return self.code
            commit(run_dir, len(done), self.weights)
            child.made += 1
            return None

        child.poll = poll
        return child


@pytest.fixture
def loop(stage: lp.Stage, monkeypatch: pytest.MonkeyPatch) -> Loop:
    monkeypatch.setattr(lp, "end", lambda _child: None)
    return Loop(stage)


#: Each run's pair scores by generation: the rising rate is the better one and both learn.
SCORES = {
    ("steady", 1): [1, 1],
    ("steady", 3): [2, 2, 2, 1],
    ("rising", 1): [2, 1],
    ("rising", 3): [4, 3, 4, 3],
}


def match_of(pairs: list[int]) -> dict[str, Any]:
    """A match with these pair scores, as the driver stores it."""
    return {"pairs": pairs, "ends": dict.fromkeys(lp.ENDS, 0), "mean_turns": 9.5}


def session(
    stage: lp.Stage, loop: Loop, alarm: tuple[str, *tuple[int, ...]] = ("",), **change: Any
) -> lp.Session:
    def check(_: lp.Stage, run_dir: Path, generation: int) -> dict[str, Any]:
        variant = run_dir.parent.name.split("-")[2]
        return report(
            alarm="state_spread" if variant == alarm[0] and generation in alarm[1:] else None
        )

    def match(_: lp.Stage, run_dir: Path, generation: int, games: int) -> dict[str, Any]:
        pairs = SCORES[run_dir.parent.name.split("-")[2], generation]
        assert len(pairs) * 2 == games
        return match_of(pairs)

    given: dict[str, Any] = {"deadline": 1e9, "clock": lambda: 0.0, "sleep": lambda _: None}
    store = st.Store(stage.root / "drive")
    given |= {"popen": loop, "check": check, "match": match} | change
    return lp.Session(stage, store, **given)


PINS = {"commit": "c" * 40, "module": "m" * 40, "ledger": "l" * 64}


def played(play: lp.Session, run: lp.Run) -> dict[str, Any]:
    """One session of the notebook, and its block as it is copied."""
    play.play(run)
    play.wait()
    block: dict[str, Any] = json.loads(json.dumps(lp.block(play, run, PINS)))
    play.clear()
    return block


def test_a_session_plays_one_run_and_gives_its_block(stage: lp.Stage, loop: Loop) -> None:
    play = session(stage, loop)
    found = played(play, STEADY)
    assert loop.starts == [STEADY.key]
    assert lp.complete(play, STEADY)
    assert not lp.complete(play, RISING)
    assert (found["variant"], found["seed"], found["finished"]) == ("steady", 6101, True)
    assert (found["out"], found["smoke"], found["alarms"]) == (None, False, {})
    assert found["rescore"] == {str(g): {"sampled": 256, "differing": g} for g in (1, 2, 3)}
    assert {g: match["pairs"] for g, match in found["scores"].items()} == {
        "1": [1, 1],
        "3": [2, 2, 2, 1],
    }
    assert found["scores"]["1"]["ends"].keys() == set(lp.ENDS)
    assert found["scores"]["1"]["mean_turns"] == 9.5
    assert found["hours"] == pytest.approx(0.1)
    assert len(found["generations"]) == 3
    assert "verdict" not in found
    assert not stage.folder(STEADY).exists()
    # Run all again plays nothing and says the same.
    assert played(session(stage, loop), STEADY) == found
    assert len(loop.starts) == 1


def test_no_network_is_stored_unless_it_is_asked_for(stage: lp.Stage, loop: Loop) -> None:
    drive = stage.root / "drive"
    session(stage, loop).play(STEADY)
    assert not list(drive.glob("copy-*"))
    play = session(stage, loop, copies=True)
    play.play(RISING)
    assert len(list(drive.glob("copy-*.tar.gz"))) == 2
    play.wait()
    play.clear()
    assert not list(drive.glob("copy-*"))


def test_a_network_that_stays_collapsed_ends_its_run(stage: lp.Stage, loop: Loop) -> None:
    play = session(stage, loop, alarm=("steady", 1, 2))
    found = played(play, STEADY)
    assert found["out"] == "collapse, in a row up to generation 2 (preview: state_spread)"
    assert found["alarms"] == {g: ["preview: state_spread"] for g in ("1", "2")}
    assert len(found["generations"]) == 2
    assert lp.complete(play, STEADY)


def test_a_single_alarm_ends_nothing_and_stands_in_the_block(stage: lp.Stage, loop: Loop) -> None:
    found = played(session(stage, loop, alarm=("steady", 2)), STEADY)
    assert (found["out"], found["finished"]) == (None, True)
    assert found["alarms"] == {"2": ["preview: state_spread"]}
    kept = [dict(zip(found["columns"], row, strict=True)) for row in found["generations"]]
    assert [row["generation"] for row in kept] == [1, 2, 3]
    for role, spread in (("preview", 0.1), ("battle", 0.2)):
        for name, value in (("spread", spread), ("start_spread", 0.2), ("value_sd", 0.05)):
            assert [row[f"{role}_{name}"] for row in kept] == [value] * 3


def test_with_copies_a_lost_machine_costs_one_generation(stage: lp.Stage, loop: Loop) -> None:
    late = itertools.chain([0.0, 0.0], itertools.repeat(99.0))
    first = session(stage, loop, deadline=10.0, clock=lambda: next(late), copies=True)
    with pytest.raises(lp.Refused, match="time limit was reached in rate-pilot-steady-6101"):
        first.play(STEADY)
    first.pool.shutdown()
    assert len(first.rows(STEADY)) == 2
    unfinished = lp.block(first, STEADY, PINS)
    assert (unfinished["finished"], len(unfinished["generations"])) == (False, 2)
    shutil.rmtree(stage.root / lp.FILES)  # another machine
    second = session(stage, loop, copies=True)
    second.play(STEADY)
    second.wait()
    assert len(second.rows(STEADY)) == 3
    assert lp.complete(second, STEADY)


@pytest.mark.parametrize("cpu", [True, False])
def test_without_a_gpu_a_match_left_from_before_ends_before_the_loop_starts(
    stage: lp.Stage, loop: Loop, cpu: bool
) -> None:
    stage = replace(stage, cpu=cpu)
    late = iter([0.0, 0.0, 11.0])
    first = session(stage, loop, deadline=10.0, clock=lambda: next(late))
    with pytest.raises(lp.Refused, match="the time limit"):
        first.play(RISING)
    first.pool.shutdown()
    (stage.root / f"drive/match-{RISING.key}-g1.json").unlink()  # it was cut off during the match

    started = threading.Event()
    before: list[bool] = []

    def popen(argv: list[str], **given: Any) -> Any:
        started.set()
        return loop(argv, **given)

    def match(_: lp.Stage, _run_dir: Path, generation: int, games: int) -> dict[str, Any]:
        if generation == 1:
            # Beside the loop this ends at once; before it, nothing starts however long the match takes.
            before.append(not started.wait(timeout=0.3 if cpu else 30))
        return match_of([1] * (games // 2))

    second = session(stage, loop, popen=popen, match=match)
    assert played(second, RISING)["finished"]
    assert before == [cpu]


def test_what_is_known_of_other_weights_is_forgotten(stage: lp.Stage, loop: Loop) -> None:
    """The records of a generation reached the store and no copy did: it is played again, with other weights."""
    late = itertools.chain([0.0, 0.0], itertools.repeat(99.0))
    first = session(stage, loop, deadline=10.0, clock=lambda: next(late), copies=True)
    with pytest.raises(lp.Refused):
        first.play(STEADY)
    first.pool.shutdown()
    assert first.matches(STEADY).keys() == {1}
    shutil.rmtree(stage.root / lp.FILES)
    first.keeper.forget(STEADY)
    loop.weights = "v"
    second = session(stage, loop)
    second.play(STEADY)
    second.wait()
    assert [row["checkpoints"]["battle"] for row in second.rows(STEADY)] == ["b-v1", "b-v2", "b-v3"]
    assert second.matches(STEADY).keys() == {1, 3}


# One generation of 100 s is left after generation 2, then a match of 8 games at 1.1 s, with a quarter on top.
NEEDS = 1.25 * (100 + 8 * 1.1)


def test_a_run_that_does_not_fit_stops_after_two_generations(
    stage: lp.Stage, loop: Loop, capsys: pytest.CaptureFixture[str]
) -> None:
    short = session(stage, loop, deadline=NEEDS - 1)
    with pytest.raises(lp.Refused, match=r"does not fit into this session\. 100 s a generation"):
        short.play(STEADY)
    short.pool.shutdown()
    assert len(short.rows(STEADY)) == 2
    assert "1 generations left" in capsys.readouterr().out
    # On the same machine the next Run all goes on from there.
    longer = session(stage, loop)
    longer.play(STEADY)
    longer.wait()
    assert lp.complete(longer, STEADY)
    assert len(loop.starts) == 2


def test_a_run_that_fits_or_can_go_on_elsewhere_is_only_told_the_time(
    stage: lp.Stage, loop: Loop, capsys: pytest.CaptureFixture[str]
) -> None:
    for run, deadline in ((STEADY, NEEDS + 1), (RISING, 1.0)):
        play = session(stage, loop, copies=run is RISING, deadline=deadline)
        play.play(run)
        play.wait()
        assert lp.complete(play, run)
        assert capsys.readouterr().out.count("more hours") == 1


def test_a_generation_waits_for_its_times_while_the_loop_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "r/run"
    stage = lp.Stage(tmp_path, SMALL, None, 4)  # type: ignore[arg-type]
    play = session(stage, None, match=lambda *_: match_of([1, 1]))  # type: ignore[arg-type]
    play.check = lambda *_: report()
    for g in range(3):
        commit(run_dir, g)
    lp.metrics_file(run_dir, 2).unlink()
    play._look(STEADY, run_dir, alive=True)
    assert [row["seconds"] for row in play.rows(STEADY)] == [120]
    # The loop was ended between the two files: nobody will write the second one.
    play._look(STEADY, run_dir)
    assert [row["seconds"] for row in play.rows(STEADY)] == [120, None]
    play.pool.shutdown()


def test_a_loop_that_ends_is_started_again_until_it_brings_nothing(
    stage: lp.Stage, loop: Loop
) -> None:
    loop.stops_after, loop.code = 1, 5
    play = session(stage, loop)
    play.play(STEADY)
    assert len(loop.starts) == 4, "generation 0 and three more, one a start"
    loop.stops_after = 0
    loop.says = f"Traceback\nRuntimeError: no room below {stage.root}/x"
    with pytest.raises(
        lp.Refused, match=r"3 starts brought no generation\. The last one: "
    ) as stop:
        play.play(RISING)
    assert "RuntimeError: no room below ./x (exit status 5 of: the training loop)" in str(
        stop.value
    )
    play.pool.shutdown()
    # Every failed start is in the block, also those that a later start made good.
    assert len(lp.block(play, STEADY, PINS)["failed_starts"]) == 4
    failed = lp.block(play, RISING, PINS)["failed_starts"]
    assert len(failed) == 3
    assert failed[0]["last_output"] == "Traceback\nRuntimeError: no room below ./x"
    assert failed[0]["training_loop"]["last_phase"] == "learn"
    assert str(stage.root) not in json.dumps(failed)


def test_a_smoke_with_a_failed_start_stops_the_pilot_and_stands_in_its_block(
    stage: lp.Stage, loop: Loop
) -> None:
    small = replace(stage, declaration=lp.smoke(SMALL), smoke=True)
    loop.stage, loop.stops_after, loop.code, loop.says = small, 1, 5, "RuntimeError: odd"
    tried = session(small, loop, match=lambda *_: match_of([2, 3]))
    tried.store = st.Store(stage.root / "smoke")
    tried.play(STEADY)
    tried.wait()
    assert lp.complete(tried, STEADY), "later starts made it good"
    with pytest.raises(lp.Refused, match=r"3 of the smoke's starts failed.*RuntimeError: odd"):
        lp.require_clean(tried, "steady")
    with pytest.raises(lp.Refused, match="did not measure the learner's memory"):
        lp.require_clean(tried, "rising")
    pilot = session(stage, loop)
    found = lp.block(pilot, lp.Run("steady", 6201), PINS, tried)
    assert found["failed_starts"] == []
    assert len(found["failed_smoke_starts"]) == 3
    assert found["failed_smoke_starts"][0]["exit_status"] == 5
    assert lp.block(pilot, STEADY, PINS)["failed_smoke_starts"] == []


def test_a_smoke_that_leaves_too_little_memory_stops_the_pilot(
    stage: lp.Stage, loop: Loop, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = replace(stage, declaration=lp.smoke(SMALL), smoke=True)
    loop.stage = small
    fits = {
        "fits": True,
        "store_mib": 0,
        "total_mib": 22_563,
        "others_mib": 9_000,
        "reserved_mib": 1,
    }
    sizes = [
        fits | {"micro_batch": n, "allocated_mib": need}
        for n, need in ((64, 6_500), (128, 8_300), (256, 10_800))
    ]
    step = lp.loop_step

    def measuring(one: lp.Stage, run: lp.Run) -> base.Step:
        (one.folder(run) / lp.MEMORY).write_text(json.dumps(sizes))
        return step(one, run)

    monkeypatch.setattr(lp, "loop_step", measuring)
    tried = session(small, loop, match=lambda *_: match_of([2, 3]))
    tried.store = st.Store(stage.root / "smoke")
    tried.play(STEADY)
    tried.wait()
    tried.clear()
    lp.require_clean(tried, "steady")
    whole = replace(tried, stage=replace(small, micro_batch=256))
    with pytest.raises(lp.Refused, match="largest minibatch in parts of 256"):
        lp.require_clean(whole, "steady")
    found = lp.block(session(stage, loop), STEADY, PINS, tried)
    assert found["native_profile"] == "colab-l4-v3"
    assert [one["micro_batch"] for one in found["memory_check"]] == [64, 128, 256]
    assert [one["enough"] for one in found["memory_check"]] == [True, True, False]


def test_a_failed_start_says_how_far_it_came_and_what_the_gpu_held(stage: lp.Stage) -> None:
    folder = stage.folder(STEADY)
    commit(folder / "run", 0)
    commit(folder / "run", 1)
    (folder / lp.GPU).write_text("90, 2000\n95, 21000\n10, 9000\n")
    lp.metrics_file(folder / "run", 1).write_text(
        json.dumps({"generation": 1, "peak_accelerator_memory_bytes": 7, "phase_ms": {}})
    )
    error = st.CommandFailed("the training loop", 5, 90.0, "out of memory")
    facts = lp.failed_start(stage.root, folder, error)
    assert facts["reason"] == "out of memory (exit status 5 of: the training loop)"
    assert (facts["exit_status"], facts["minutes"]) == (5, 1.5)
    assert facts["gpu_memory"] == {"last_used_mib": 9000, "most_used_mib": 21000}
    assert facts["training_loop"]["committed"] == [0, 1]
    assert facts["last_whole_generation"] == {
        "generation": 1,
        "peak_accelerator_memory_bytes": 7,
    }
    assert facts["disk_free_gib"] > 0


def test_the_kept_logs_hold_no_network_and_no_game(stage: lp.Stage, tmp_path: Path) -> None:
    folder = stage.folder(STEADY)
    commit(folder / "run", 1)
    for name in (lp.LOOP_LOG, lp.PHASES, lp.GPU, "match-g10.log", "config.json"):
        (folder / name).write_text("x")
    (stage.root / lp.FILES / lp.TEAMS_LOG).write_text("x")
    (stage.root / ".tmp" / st.INSTALL_LOG).write_text("x")
    to = tmp_path / "evidence"
    mine = f"pilot/{folder.name}"
    names = lp.keep_evidence(stage.root, to)
    assert sorted(names) == sorted(
        [st.INSTALL_LOG, lp.TEAMS_LOG]
        + [f"{mine}/{n}" for n in (lp.LOOP_LOG, lp.PHASES, lp.GPU, "match-g10.log", "g000001.json")]
    )
    assert {str(p.relative_to(to)) for p in to.rglob("*") if p.is_file()} == set(names)


def test_a_match_that_fails_stops_the_pilot(stage: lp.Stage, loop: Loop) -> None:
    def fails(*_: object) -> dict[str, Any]:
        raise lp.Refused("the match failed")

    play = session(stage, loop, match=fails)
    with pytest.raises(lp.Refused, match="the match failed"):
        played(play, STEADY)
    assert not lp.complete(play, STEADY)


def test_a_match_that_outlasts_the_session_is_played_by_the_next(
    stage: lp.Stage, loop: Loop
) -> None:
    play = session(stage, loop)
    play.asked[STEADY.key, 1] = Future()
    play.clock = lambda: 2e9
    with pytest.raises(lp.Refused, match="during a match"):
        play.wait()


def test_a_smoke_plays_every_step_beside_the_pilot_and_judges_no_network(
    stage: lp.Stage, loop: Loop
) -> None:
    declared = lp.smoke(SMALL)
    small = lp.Stage(stage.root, declared, stage.installed, 4, cpu=True, smoke=True)
    assert small.folder(STEADY) != stage.folder(STEADY)
    loop.stage = small
    seen: list[int] = []

    def match(_: lp.Stage, run_dir: Path, generation: int, games: int) -> dict[str, Any]:
        config = json.loads(run_dir.with_name("config.json").read_text())
        seen.append(config["generation"]["games"])
        assert config["learner"]["device"] == "cpu"
        return match_of([2, 3, 2, 3][: games // 2])

    play = session(small, loop, alarm=("steady", 1), match=match)
    found = played(play, STEADY)
    assert lp.complete(play, STEADY)
    assert (found["smoke"], found["finished"], found["out"]) == (True, True, None)
    assert seen == [64] * 2


def test_a_start_is_asked_to_end_and_then_killed() -> None:
    sent: list[int] = []
    waits = iter([subprocess.TimeoutExpired("loop", 1), None, None])

    def wait(**_: object) -> None:
        if (found := next(waits)) is not None:
            raise found

    lp.end(SimpleNamespace(pid=7, wait=wait), lambda _pid, sig: sent.append(sig))
    assert sent == [signal.SIGTERM, signal.SIGKILL]

    def gone(_pid: int, _sig: int) -> None:
        raise ProcessLookupError

    lp.end(SimpleNamespace(pid=7, wait=lambda **_: None), gone)


# ---- the rule ----


def rows(**change: Any) -> list[dict[str, Any]]:
    one = {"alarms": [], "battle_clip": 0.1, "battle_kl": 0.01}
    return [one | {"generation": g} | change for g in (1, 2, 3)]


def test_a_run_is_out_for_what_the_experiments_limits_stop() -> None:
    assert lp.ruled_out(DECLARED, rows()) is None
    assert lp.ruled_out(DECLARED, []) is None
    assert lp.ruled_out(DECLARED, rows(battle_kl=0.2)) is None, "at the limit is not above it"
    assert (
        lp.ruled_out(DECLARED, rows(battle_kl=0.21))
        == "battle kl above its limit at generations 1 to 3"
    )
    assert "battle clip" in str(lp.ruled_out(DECLARED, rows(battle_clip=None)))
    assert lp.ruled_out(DECLARED, rows(battle_clip=0.9)[:2]) is None, "three in a row"


def alarms(*said: str) -> str | None:
    """What becomes of a run with these alarms, one entry for each of its generations."""
    found = [
        rows()[0] | {"generation": g, "alarms": [a for a in each.split(", ") if a]}
        for g, each in enumerate(said, 1)
    ]
    return lp.ruled_out(DECLARED | {"generations": len(said)}, found)


def test_an_alarm_counts_when_the_same_network_has_it_again_or_at_the_end() -> None:
    flat, value, battle = "preview: state_spread", "preview: value_sd", "battle: value_sd"
    assert alarms(flat, "", flat, "") is None, "not in a row"
    assert alarms(flat, battle, flat, "") is None, "not the same network"
    assert "up to generation 2" in str(alarms(flat, value, "", "")), "any of its alarms"
    assert "up to generation 3" in str(alarms("", f"{battle}, {flat}", battle, ""))
    assert "at the last generation 3" in str(alarms("", "", battle))
    assert "not finite at generation 1" in str(alarms("battle: non_finite", "", ""))


def test_the_check_calls_numbers_that_are_not_finite_what_the_driver_looks_for() -> None:
    source = (ROOT / "ml/areneon_ml/inspector/checkpoint_health.py").read_text()
    assert f'"{lp.COLLAPSE_RULE.NOT_FINITE.removeprefix(": ")}"' in source


def scores(early: int, late: int, pairs: int = 40) -> dict[int, list[int]]:
    """Pair scores around a mean, in tenths of a half-game, with some spread."""
    values = {10: early, 20: late}
    return {
        g: [min(4, v // 10 + (k % 10 < v % 10)) for k in range(pairs)] for g, v in values.items()
    }


IN = {"steady": None, "rising": None}


def test_a_lead_beyond_the_noise_wins() -> None:
    found = lp.verdict(DECLARED, IN, [{"steady": scores(15, 20), "rising": scores(15, 30)}])
    assert (found["winner"], found["start"]) == ("rising", True)
    assert found["lead"] == pytest.approx(0.25)
    found = lp.verdict(DECLARED, IN, [{"steady": scores(15, 30), "rising": scores(15, 20)}])
    assert found["winner"] == "steady"
    assert "leads" in found["why"]


def test_within_the_noise_the_declared_fallback_is_taken() -> None:
    better = scores(15, 30)
    better[20][0] += 1
    found = lp.verdict(DECLARED, IN, [{"steady": scores(15, 30), "rising": better}])
    assert (found["winner"], found["ahead"]) == ("steady", "rising")
    assert "no difference beyond the noise" in found["why"]
    same = {"steady": scores(15, 30), "rising": scores(15, 30)}
    assert lp.verdict(DECLARED, IN, [same])["winner"] == "steady"


def test_two_seeds_are_pooled_and_the_leader_leads_in_both() -> None:
    clear = {"steady": scores(15, 20), "rising": scores(15, 33)}
    other = {"steady": scores(15, 25), "rising": scores(15, 23)}
    assert lp.verdict(DECLARED, IN, [clear, clear])["winner"] == "rising"
    found = lp.verdict(DECLARED, IN, [clear, other])
    assert found["lead"] >= 2 * found["lead_error"]
    assert found["winner"] == "steady"


def test_a_winner_that_stopped_learning_does_not_start_the_experiment() -> None:
    found = lp.verdict(DECLARED, IN, [{"steady": scores(20, 20), "rising": scores(30, 30)}])
    assert (found["winner"], found["start"]) == ("rising", False)
    assert found["why"].endswith("learns too slowly or has stopped; do not start E1 on this")
    alone = lp.verdict(DECLARED, IN | {"steady": "collapse"}, [{"rising": scores(30, 20)}])
    assert (alone["winner"], alone["start"]) == ("rising", False)


def test_a_clear_lead_counts_also_near_the_top() -> None:
    # 87.5% against 70% at generation 20, although the other one was ahead at generation 10.
    seed = {"steady": scores(25, 28), "rising": scores(15, 35)}
    found = lp.verdict(DECLARED, IN, [seed])
    assert (found["winner"], found["judged_at"], found["start"]) == ("rising", 20, True)


def test_near_the_top_without_a_clear_lead_the_early_match_decides() -> None:
    seed = {"steady": scores(15, 35), "rising": scores(28, 35)}
    found = lp.verdict(DECLARED, IN, [seed])
    assert (found["winner"], found["judged_at"]) == ("rising", 10)
    assert "too close to the top to separate; it leads at generation 10" in found["why"]
    even = {"steady": scores(20, 35), "rising": scores(20, 35)}
    found = lp.verdict(DECLARED, IN, [even])
    assert (found["winner"], found["judged_at"]) == ("steady", 10)
    assert "no difference beyond the noise at generation 10" in found["why"]


def test_near_the_top_twice_there_is_no_winner_by_strength() -> None:
    seed = {"steady": scores(20, 36), "rising": scores(36, 36)}
    found = lp.verdict(DECLARED, IN, [seed])
    assert (found["winner"], found["start"]) == ("steady", True)
    assert "which is not out" in found["why"]
    assert "lead" not in found
    # When it has collapsed, the steady rate is out, and it is not taken.
    alone = lp.verdict(DECLARED, IN | {"steady": "collapse"}, [{"rising": scores(36, 36)}])
    assert alone["winner"] == "rising"


def test_a_winner_near_the_top_need_not_show_a_gain() -> None:
    flat = {"steady": scores(36, 36), "rising": scores(36, 36)}
    assert lp.verdict(DECLARED, IN, [flat])["start"] is True
    lower = {"steady": scores(30, 30), "rising": scores(30, 30)}
    assert lp.verdict(DECLARED, IN, [lower])["start"] is False


def test_below_the_top_generation_20_decides_alone() -> None:
    # Generation 10 has a clear leader, and it does not matter.
    seed = {"steady": scores(15, 30), "rising": scores(28, 30)}
    found = lp.verdict(DECLARED, IN, [seed])
    assert (found["winner"], found["judged_at"]) == ("steady", 20)


def test_at_85_percent_generation_20_still_decides() -> None:
    seed = {"steady": scores(20, 34), "rising": scores(20, 34)}
    assert lp.verdict(DECLARED, IN, [seed])["judged_at"] == 20


def test_both_out_is_no_winner() -> None:
    both = lp.verdict(DECLARED, {"steady": "a", "rising": "b"}, [])
    assert (both["winner"], both["start"]) == (None, False)
    assert "rate of its own" in both["why"]


# ---- the blocks, compared ----


def block(variant: str, late: int = 20, seed: int = 6101, **change: Any) -> dict[str, Any]:
    pairs = {str(g): match_of(p) for g, p in scores(15, late, pairs=500).items()}
    return {
        "format": lp.FORMAT,
        "pins": PINS,
        "declaration": lp.digest(ROOT / lp.DECLARATION),
        "teams": "t" * 64,
        "smoke": False,
        "variant": variant,
        "seed": seed,
        "out": None,
        "finished": True,
        "micro_batch": 64,
        "native_profile": "colab-l4-v3",
        "scores": pairs,
    } | change


def test_two_blocks_give_the_verdict_in_any_order() -> None:
    pair = [block("steady"), block("rising", 30)]
    found = lp.compare(ROOT, pair)
    assert (found["verdict"]["winner"], found["verdict"]["seeds"]) == ("rising", 1)
    assert found["pins"] == PINS
    assert lp.compare(ROOT, pair[::-1]) == found


def test_four_blocks_pool_both_seeds() -> None:
    four = [
        block(name, late, seed)
        for name, late in (("steady", 20), ("rising", 30))
        for seed in (6101, 6201)
    ]
    assert lp.compare(ROOT, four)["verdict"]["seeds"] == 2


def test_a_run_that_is_out_needs_no_matches() -> None:
    gone = block("steady", out="collapse at generation 2", scores={})
    found = lp.compare(ROOT, [gone, block("rising", 30)])
    assert found["verdict"]["winner"] == "rising"
    assert found["out"] == {"steady": "collapse at generation 2", "rising": None}


@pytest.mark.parametrize(
    ("other", "why"),
    [
        ({"pins": PINS | {"commit": "d" * 40}}, "same pins"),
        ({"pins": PINS | {"module": "d" * 40}}, "same pins"),
        ({"pins": PINS | {"ledger": "d" * 64}}, "same pins"),
        ({"pins": {"commit": "c" * 40, "ledger": "l"}}, "does not name its module"),
        ({"teams": "u" * 64}, "same teams"),
        ({"micro_batch": 256}, "same micro_batch"),
        ({"native_profile": "colab-a100-v1"}, "same native_profile"),
        ({"declaration": "u" * 64}, "same declaration"),
        ({"smoke": True}, "this is a smoke"),
        ({"finished": False}, "not finished"),
        ({"format": "another"}, "no block of the pilot"),
        ({"variant": "steady"}, "exactly once"),
        ({"seed": 6201}, "exactly once"),
        ({"scores": {"20": match_of([1, 2])}}, "not the declared ones"),
    ],
)
def test_blocks_that_do_not_belong_together_are_refused(other: dict[str, Any], why: str) -> None:
    with pytest.raises(lp.Refused, match=why):
        lp.compare(ROOT, [block("steady"), block("rising", 30) | other])


@pytest.mark.parametrize(
    ("ends", "why"),
    [
        ({"forfeits": 6, "forfeits_of_opponent": 4}, None),
        ({"forfeits": 6, "forfeits_of_opponent": 5}, "11 forfeits in 1000 games at generation 10"),
        ({"ties": 100}, None),
        ({"ties": 101}, "101 ties in 1000 games at generation 10"),
    ],
)
def test_too_many_forfeits_or_ties_make_it_invalid(ends: dict[str, int], why: str | None) -> None:
    rising = block("rising", 30)
    rising["scores"]["10"]["ends"] |= ends
    found = lp.compare(ROOT, [block("steady"), rising])
    assert found["matches"]["rising 6101"]["10"]["ends"].items() >= ends.items()
    if why is None:
        assert found["verdict"]["winner"] == "rising"
    else:
        assert found["verdict"] == {
            "winner": None,
            "start": False,
            "why": f"invalid: rising 6101: {why}",
        }


def test_blocks_of_an_older_declaration_are_refused() -> None:
    old = [block(name, declaration="0" * 64) for name in ("steady", "rising")]
    with pytest.raises(lp.Refused, match="another declaration than this checkout's"):
        lp.compare(ROOT, old)


def test_the_command_reads_saved_and_copied_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved, copied = tmp_path / "a.json", tmp_path / "b.txt"
    saved.write_text(json.dumps(block("steady")))
    copied.write_text(f"x\n{lp.BEGIN}\n{json.dumps(block('rising', 30))}\n{lp.END}\ny\n")
    assert lp.main(["compare", str(saved), str(copied)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"]["winner"] == "rising"
    assert lp.main(["compare", str(saved)]) == 1
    assert "refused: every variant" in capsys.readouterr().err
    assert lp.main(["compare"]) == 2


def test_the_result_says_what_the_experiment_has_more() -> None:
    text = " ".join(lp.LIMITS)
    for word in ("more games", "luck of a run", "sheet arm", "damage rows"):
        assert re.search(word, text)
