"""The learner's two questions on one GPU: the steps, their time limit, and the rules fixed before the run."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.learner.early import DEFAULT_LIMIT_MB
from areneon_ml.loop.__main__ import _parser
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_path_check
from scripts import learner_paths as lp
from scripts import native_profile as base
from scripts import speed_test as st
from scripts import two_units as tu
from tests.ml.loop.support import make_loop

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / st.CONFIG).read_text())
DECLARED = lp.declaration(ROOT)
METRICS = ROOT / "fixtures/contracts/v1/run-metrics/valid/early-load.json"


# ---- the declaration ----


def test_the_comparison_comes_right_after_the_run_it_reads_and_the_loader_alternates() -> None:
    steps, order = DECLARED["steps"], DECLARED["order"]
    assert order == ["plain-1", "paths", "early-1", "early-2", "plain-2"] == list(steps)
    loops = [steps[name]["early_load"] for name in order if name != "paths"]
    assert loops == [False, True, True, False]
    assert sum(step["expected_minutes"] for step in steps.values()) <= 70, (
        "90 minutes with the install"
    )
    for small in (False, True):
        declared = lp.smoke(DECLARED) if small else DECLARED
        unit = {"games": declared["games"], "run_key": declared["run_key"]}
        assert read_run_config(tu.with_games(CONFIG, unit, cpu=small)).run_key == "learner-paths"


# ---- the steps, with stand-in programs ----

LOOP = """
import json, os, pathlib, sys, time
args = sys.argv[1:]
run = pathlib.Path(args[args.index("--run-dir") + 1])
mode = os.environ.get("MODE", "")
if mode == "hang":
    time.sleep(60)
if mode == "die":
    sys.exit("areneon_ml.loop: no space left")
(run / "metrics").mkdir(parents=True, exist_ok=True)
sample = json.loads(pathlib.Path(METRICS).read_text())
early = sample.pop("early_load")
for generation in (1, 2):
    own = {"early_load": early} if "--early-load-workers" in args else {}
    (run / f"metrics/g{generation:06d}.json").write_text(json.dumps({**sample, **own, "generation": generation}))
print(json.dumps(args))
"""


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., lp.Session]:
    program = tmp_path / "loop.py"
    program.write_text(LOOP.replace("METRICS", repr(str(METRICS))))

    def make_stage(
        root: Path, name: str, config: Any, plan: Any, _i: Any, *, cpu: bool
    ) -> st.Stage:
        directory = root / f".tmp/speed-test-{name}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(config))
        ctx = base.Context(
            root, directory / "out", directory / "config.json", directory / "plan.json",
            directory / "run", root, root, dict(os.environ), 1, 2,
        )  # fmt: skip
        return st.Stage(ctx, plan, held=not cpu)

    def checkpoint_step(stage: st.Stage) -> base.Step:
        argv = (sys.executable, str(program), "--run-dir", str(stage.ctx.run_dir))
        return base.Step("the loop", argv, str(tmp_path), stage.ctx.env)

    monkeypatch.setattr(st, "make_stage", make_stage)
    monkeypatch.setattr(st, "checkpoint_step", checkpoint_step)
    monkeypatch.setattr(base, "engine_data", lambda _root: Path("table.json"))
    (tmp_path / st.PLAN).parent.mkdir(parents=True)
    (tmp_path / st.PLAN).write_text((ROOT / st.PLAN).read_text())
    (tmp_path / "scripts").mkdir()
    (tmp_path / lp.CHECK).write_text(
        "import json, sys\nprint('reading')\nprint(json.dumps({'asked': sys.argv[1:]}))\n"
    )

    def make(**changed: Any) -> lp.Session:
        given: dict[str, Any] = {
            "installed": st.Installed(tmp_path, tmp_path, tmp_path),
            "config": CONFIG,
            **changed,
        }
        return lp.Session(tmp_path, DECLARED, st.Store(tmp_path / "results"), **given)

    return make


def test_every_step_is_run_once_on_the_same_games_and_the_check_reads_the_first_run(
    session: Callable[..., lp.Session], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one = session()
    one.run_all()
    assert one.finished
    for name in ("plain-1", "plain-2", "early-1", "early-2"):
        found = one.store.load(name)
        assert found is not None and len(found["generations"]) == 2
        assert (found["generations"][1]["early_load"] is not None) is name.startswith("early")
    asked = (one.store.load("paths") or {})["asked"]
    given = dict(zip(asked[::2], asked[1::2], strict=True))
    assert given["--run-dir"].endswith("speed-test-learner-paths-plain-1/run")
    assert given["--micro-batches"] == "64,128,256" and given["--seconds"] == str(25 * 60)
    assert given["--resident-mb"] == "4096" and given["--generation"] == "2"
    configs = {path.read_text() for path in tmp_path.glob(".tmp/*/config.json")}
    assert len(configs) == 1
    capsys.readouterr()
    session().run_all()
    assert capsys.readouterr().out.count("already finished") == 5
    assert (
        "--resident-mb"
        not in lp.check_step(tmp_path, session(cpu=True).stage("plain-1"), [64], 9).argv
    )
    lp.clean(tmp_path)
    assert not list(tmp_path.glob(".tmp/*"))


def test_the_loop_knows_the_options_of_the_early_loader_and_the_store_is_the_loops_own() -> None:
    run = ["run", "--config", "c", "--run-dir", "r", "--engine-data", "e", "--generations", "2"]
    known = _parser().parse_args([*run, *lp.early_options(DECLARED)])
    assert (known.early_load_workers, known.early_load_mb) == (4, DEFAULT_LIMIT_MB)
    small = _parser().parse_args([*run, *lp.early_options(lp.smoke(DECLARED))])
    assert (small.early_load_workers, small.early_load_mb) == (1, 512), (
        "a small CI runner has no room for more beside what the loop keeps free for its other parts"
    )
    assert (
        f'"--learner-resident-mb", "{lp.RESIDENT_MB}"'
        in (ROOT / "scripts/speed_test.py").read_text()
    )


def test_a_step_that_fails_says_why_and_the_next_ones_still_run(
    session: Callable[..., lp.Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = session()
    monkeypatch.setenv("MODE", "die")
    one.run("plain-1")
    one.run("paths")
    monkeypatch.setenv("MODE", "")
    one.run("early-1")
    left = lp.block(one)["without_result"]
    assert "no space left (exit status 1 of: the loop)" in left["plain-1"]["void"]
    assert left["plain-1"]["last_output"].endswith("no space left")
    assert "the run whose games it needs has no result" in left["paths"]["void"]
    assert one.store.load("early-1") is not None
    one.run_all()  # Run all once more, and now it works
    assert one.finished and lp.block(one)["without_result"] == {}


def test_a_check_that_was_ended_still_gives_the_answer_it_printed(
    session: Callable[..., lp.Session], tmp_path: Path
) -> None:
    one = session()
    one.run("plain-1")
    program = tmp_path / lp.CHECK
    program.write_text("print('{\"complete\": false}')\nraise SystemExit(3)\n")
    one.run("paths")
    found = one.store.load("paths") or {}
    assert found["complete"] is False and "exit status 3" in found["stopped"]
    assert lp.block(one)["questions"]["shared_parts"]["answer"] == "not decided"
    (one.store.directory / "paths.json").unlink()
    program.write_text("raise SystemExit('no such file')\n")
    one.run("paths")
    assert "no such file" in lp.block(one)["without_result"]["paths"]["void"]


def test_the_time_limit_stops_a_step_and_leaves_out_what_does_not_fit(
    session: Callable[..., lp.Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODE", "hang")
    now = [0.0]
    one = session(deadline=13 * 60.0, clock=lambda: now[0])

    def one_second(step: base.Step, seconds: float) -> base.Step:
        assert seconds == 13 * 60
        now[0] = 13 * 60.0
        return limited(step, 1)

    monkeypatch.setattr(lp, "limited", one_second)
    one.run_all()
    left = lp.block(one)["without_result"]
    assert left["plain-1"]["void"] == "cut off at the time limit"
    assert "left out: it would pass the time limit" in left["early-1"]["void"]
    one.run("plain-1")
    assert lp.block(one)["without_result"]["plain-1"]["void"] == "cut off at the time limit"


limited = lp.limited


def test_nothing_is_played_before_the_install(session: Callable[..., lp.Session]) -> None:
    with pytest.raises(lp.Refused, match="nothing is installed"):
        session(installed=None).stage("plain-1")


def test_a_check_without_an_answer_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.log").write_text("Traceback\n")
    with pytest.raises(lp.Refused, match=r"x\.log holds no answer"):
        lp.last_json(tmp_path / "x.log")


# ---- the first question ----


def _check(**changed: Any) -> dict[str, Any]:
    """An answer of the check in which every condition holds."""
    near = {"shared": {"gradient_apart": 1e-6}, "other_micro_batch": {"gradient_apart": 1e-6}}

    def ran(path: str, size: int, lasting: float, mib: int) -> dict[str, Any]:
        return {
            "path": path,
            "micro_batch": size,
            "seconds": [99.0, lasting],
            "allocated_mib": 1,
            "reserved_mib": mib,
        }

    return {
        "agreement": {"widest": near, "narrowest": near},
        "repeat": {"step": True, "update_shared": True},
        "not_repeatable": [],
        "finals": {
            "ran": [
                ran("graphs", 256, 20, 12000), ran("shared", 128, 17, 9000),
                ran("shared", 128, 18, 9100), ran("graphs", 256, 21, 12100),
                {"path": "today", "micro_batch": 256, "out_of_memory": True},
            ]
        },
        **changed,
    }  # fmt: skip


def test_the_answer_is_yes_only_when_every_condition_holds() -> None:
    found = lp.read_paths(DECLARED, _check())
    assert found["answer"] == "yes" and set(found["holds"].values()) == {True}
    assert (found["shared"]["micro_batch"], found["shared"]["reserved_mib"]) == (128, 9100)
    assert (found["today"]["path"], found["today"]["reserved_mib"]) == ("graphs", 12100)
    assert found["time_permille"] == 900, "its slowest, 18 s, against today's fastest, 20 s"


def test_one_condition_that_does_not_hold_makes_it_no() -> None:
    far = {"shared": {"gradient_apart": 1e-4}, "other_micro_batch": {"gradient_apart": 1e-6}}
    slow, heavy = _check(), _check()
    slow["finals"]["ran"][2]["seconds"][-1] = 18.1
    heavy["finals"]["ran"][2]["reserved_mib"] = 12101
    for name, check in {
        "faster": slow,
        "memory": heavy,
        "repeats": _check(repeat={"step": True, "update_shared": False}),
        "agrees": _check(agreement={"widest": far}),
    }.items():
        found = lp.read_paths(DECLARED, check)
        assert found["answer"] == "no"
        assert [key for key, held in found["holds"].items() if held is False] == [name]
    warned = lp.read_paths(DECLARED, _check(not_repeatable=["cumsum is not deterministic"]))
    assert warned["holds"]["repeats"] is False


def test_what_was_not_measured_is_not_decided() -> None:
    check = _check(repeat={})
    del check["agreement"]
    for update in check["finals"]["ran"]:
        update.pop("reserved_mib", None)
    found = lp.read_paths(DECLARED, check)
    assert found["answer"] == "not decided"
    assert found["holds"] == {"faster": True, "repeats": None, "memory": None, "agrees": None}
    only = _check(finals={"ran": [{"path": "today", "micro_batch": 64, "seconds": [1, 1]}]})
    assert lp.read_paths(DECLARED, only)["holds"]["faster"] is None


def test_a_side_that_was_timed_only_once_on_all_games_is_not_faster_or_slower() -> None:
    for lost in (0, 1):  # one of today's, one of the shared parts'
        check = _check()
        cut = check["finals"]["ran"][lost]
        cut |= {"out_of_memory": True}
        del cut["seconds"]
        found = lp.read_paths(DECLARED, check)
        assert found["holds"]["faster"] is None and found["answer"] == "not decided"


def test_gradients_agree_only_when_both_comparisons_were_made() -> None:
    whole = _check()["agreement"]
    for made in ({}, {"widest": whole["widest"]}):
        found = lp.read_paths(DECLARED, _check(agreement=made))
        assert found["holds"]["agrees"] is None and found["answer"] == "not decided"


def test_there_is_no_yes_when_todays_learner_was_not_tried_in_every_setting(tmp_path: Path) -> None:
    assert lp.read_paths(DECLARED, _check(left_out=["screening shared at 256"]))["answer"] == "yes"
    short = _check(left_out=["screening shared at 256", "screening graphs at 256"])
    found = lp.read_paths(DECLARED, short)
    assert found["answer"] == "not decided" and set(found["holds"].values()) == {True}
    assert found["not_tried_for_today"] == ["screening graphs at 256"]
    one = lp.Session(ROOT, DECLARED, st.Store(tmp_path))
    one.store.save("paths", short)
    assert "not tried in every setting" in lp.headline(lp.block(one))
    short["repeat"]["step"] = False
    assert lp.read_paths(DECLARED, short)["answer"] == "no"


def test_the_answer_of_the_real_check_can_be_read(tmp_path: Path) -> None:
    """The check's own answer for a tiny run on the CPU, not an invented one."""
    make_loop(tmp_path).run(1)
    answer = learner_path_check.main(
        [
            "--run-dir",
            str(tmp_path),
            "--engine-data",
            str(engine_data_path(ACTIVE_FORMAT)),
            "--micro-batches",
            "4,8",
        ]
    )
    found = lp.read_paths(DECLARED, json.loads(json.dumps(answer)))
    assert found["holds"]["repeats"] is True and found["holds"]["agrees"] is not None
    assert found["holds"]["faster"] is not None and found["holds"]["memory"] is None
    assert found["shared"]["path"] == "shared" and found["today"]["path"] == "today"


# ---- the second question ----


def _runs(tmp_path: Path, ready: int = 1268, /, **seconds: tuple[float, float]) -> dict[str, Any]:
    """Runs whose figures come from the loop's own metrics, with the play and load seconds given. Of the 1280 Episodes
    `ready` were encoded early in the second generation of a run with the option."""
    out: dict[str, Any] = {}
    for name, (play, load) in seconds.items():
        run_dir = tmp_path / name
        shutil.rmtree(run_dir, ignore_errors=True)
        (run_dir / "metrics").mkdir(parents=True)
        for generation in (1, 2):
            metrics = json.loads(METRICS.read_text()) | {"generation": generation}
            if not name.startswith("early"):
                del metrics["early_load"]
            elif generation == 2:
                metrics["early_load"]["used"] = ready
            metrics["phase_ms"] |= {"play": round(play * 1000), "load": round(load * 1000)}
            (run_dir / f"metrics/g{generation:06d}.json").write_text(json.dumps(metrics))
        out[name.replace("_", "-")] = st.learner_facts(run_dir)
    return out


def test_the_early_loader_is_read_by_the_limits_set_before_the_run(tmp_path: Path) -> None:
    def answer(**seconds: tuple[float, float]) -> dict[str, Any]:
        return lp.read_early(DECLARED, _runs(tmp_path, **seconds))

    plain: dict[str, tuple[float, float]] = {"plain_1": (100, 30), "plain_2": (102, 30)}
    good = answer(**plain, early_1=(103, 5), early_2=(104, 5))
    assert good["answer"] == "yes" and good["load_saved_seconds"] == 25 and good["pairs"] == 2
    assert good["play_permille"] == 1025
    slower = answer(**plain, early_1=(108, 5), early_2=(108, 5))
    assert slower["answer"] == "no", "play took 6.9% longer"
    assert answer(**plain, early_1=(101, 31), early_2=(101, 5))["answer"] == "no"
    noisy = answer(**plain, early_1=(100, 5), early_2=(106, 5))
    assert noisy["answer"] == "not decided" and noisy["same_kind_permille"] == 1060
    half = answer(plain_1=(100, 30), early_1=(100, 5))
    assert half["answer"] == "not decided" and half["pairs"] == 1
    assert answer(plain_1=(100, 30))["answer"] == "not decided"


def test_an_option_that_took_nothing_is_not_judged_by_the_chance_of_the_clock(
    tmp_path: Path,
) -> None:
    better = {"plain_1": (100, 30), "plain_2": (102, 30), "early_1": (100, 5), "early_2": (101, 5)}
    for ready, wanted in ((0, "not decided"), (639, "not decided"), (640, "yes")):
        found = lp.read_early(DECLARED, _runs(tmp_path, ready, **better))
        assert found["answer"] == wanted
        assert found["ready"] == {name: [ready, 1280] for name in ("early-1", "early-2")}
    runs = _runs(tmp_path, **better)
    runs["early-2"]["generations"][-1]["early_load"] = None
    unknown = lp.read_early(DECLARED, runs)
    assert unknown["answer"] == "not decided" and unknown["ready"]["early-2"] is None


def test_the_limits_are_compared_before_rounding(tmp_path: Path) -> None:
    runs = {"plain_1": (1000.0, 300.0), "plain_2": (1000.0, 300.0)}
    over = lp.read_early(
        DECLARED, _runs(tmp_path, **runs, early_1=(1050.4, 5), early_2=(1050.4, 5))
    )
    assert over["play_permille"] == 1050 and over["answer"] == "no"


# ---- the block ----


def test_the_block_holds_the_rules_whatever_was_measured(tmp_path: Path) -> None:
    one = lp.Session(ROOT, DECLARED, st.Store(tmp_path / "s"), small=True)
    empty = lp.block(one)
    for name in ("shared_parts", "early_load"):
        assert empty["questions"][name]["rule"] == DECLARED[name]["rule"]
        assert empty["questions"][name]["answer"] == "not decided"
    assert lp.headline(empty).count("NOT DECIDED") == 2 and "SMOKE" in lp.headline(empty)
    one.store.save("paths", _check(repeat={}))
    runs = _runs(tmp_path, plain_1=(100, 30), plain_2=(100, 30), early_1=(100, 5), early_2=(100, 5))
    for name, run in runs.items():
        one.store.save(name, run)
    full = lp.block(one)
    text = lp.headline({**full, "smoke": False})
    assert full["finished"] and full["questions"]["early_load"]["answer"] == "yes"
    assert "repeats: not measured" in text and "faster: holds" in text
    assert "25.0 seconds of load saved" in text and "SMOKE" not in text
    one.store.save("paths", _check(repeat={"step": False, "update_shared": False}))
    assert "repeats: DOES NOT HOLD" in lp.headline(lp.block(one))
