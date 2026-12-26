"""Two play units on one GPU: the configs, the copies of the networks, the runs and the reading."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout

from scripts import native_profile as base
from scripts import speed_test as st
from scripts import two_units as tu

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / st.CONFIG).read_text())
PLAN = json.loads((ROOT / st.PLAN).read_text())
DECLARED = tu.declaration(ROOT)


def _games(config: dict[str, Any]) -> list[int]:
    generation = config["generation"]
    return [generation["games"], *(entry["games"] for entry in generation["baseline_games"])]


# ---- the declaration, the configs and the plans ----


def test_the_steps_are_the_three_sizes_and_the_pair_whose_first_unit_is_played_alone_too() -> None:
    steps = DECLARED["steps"]
    assert DECLARED["order"] == ["single", "pair", "half", "quarter"] == list(steps)
    sizes = {name: [unit["games"] for unit in step["units"]] for name, step in steps.items()}
    assert sizes == {"single": [768], "pair": [384, 384], "half": [384], "quarter": [192]}
    assert steps["pair"]["units"][0] == steps["half"]["units"][0]
    keys = {unit["run_key"] for step in steps.values() for unit in step["units"]}
    assert len(keys) == 4, "every other unit plays games of its own"
    assert len(DECLARED["gain"]["readings"]) == len(DECLARED["gain"]["limits_permille"]) + 1


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("cpu", [False, True])
def test_every_unit_has_the_run_configs_mix_and_a_config_the_loop_reads(
    small: bool, cpu: bool
) -> None:
    declared = tu.smoke(DECLARED) if small else DECLARED
    for step in declared["steps"].values():
        for unit in step["units"]:
            config = tu.with_games(CONFIG, unit, cpu=cpu)
            own, first, second = _games(config)
            assert own + first + second == unit["games"]
            assert (own, first) == (4 * first, second)
            assert (config["model"]["d_model"] == 32) is cpu
            # the config's own reader: the hash in the copied records is the one the launcher checks
            assert read_run_config(config).hash == tu.config_hash(config)
            assert config["seeds"]["run_key"] == unit["run_key"]
    assert _games(CONFIG) == [512, 128, 128], "the speed test's config is not changed"


def test_games_that_do_not_divide_in_the_mix_are_refused() -> None:
    with pytest.raises(tu.Refused, match="100 games cannot be divided"):
        tu.with_games(CONFIG, {"games": 100, "run_key": "x"})


def test_a_units_plan_keeps_the_settings_and_has_the_floors_of_its_size() -> None:
    config = tu.with_games(CONFIG, {"games": 192, "run_key": "x"})
    plan = tu.launcher_plan(PLAN, config)
    changed = {key for key in plan if plan[key] != PLAN[key]}
    assert changed == {"min_games", "min_decisions", "min_native_games_per_generation"}
    assert plan["min_games"] == 192 and plan["min_native_games_per_generation"] == 128
    small = tu.launcher_plan(PLAN, config, small=True)
    assert small["audit_min_decisions"] == 1 and small["min_native_games_per_generation"] == 128


# ---- the copies of the networks ----


def _trained(run_dir: Path) -> None:
    """What the training loop leaves, as far as it matters here."""
    for generation in range(3):
        directory = run_dir / f"generations/g{generation:06d}"
        (directory / "records").mkdir(parents=True)
        (directory / "manifest.json").write_text("{}")
        (directory / "learner-state.safetensors").write_text("state")
        for role in tu.ROLES:
            own = f"{role}{generation}"
            record = {
                **json.loads((ROOT / "fixtures/play-unit/checkpoint-record.json").read_text())
            }
            record |= {"checkpoint_id": own, "role": role, "run_config_hash": "of the small run"}
            (directory / f"records/{role}.json").write_text(json.dumps(record))
            (run_dir / "checkpoints").mkdir(exist_ok=True)
            (run_dir / f"checkpoints/{own}.safetensors").write_text(f"weights of {own}")
    (run_dir / "run-config.json").write_text("{}")


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_a_copy_names_its_config_and_its_purpose_and_the_original_is_untouched(
    tmp_path: Path,
) -> None:
    source, target = tmp_path / "source", tmp_path / "unit/run"
    _trained(source)
    before = _tree(source)
    config = tu.with_games(CONFIG, {"games": 192, "run_key": "x"})
    tu.copy_weights(source, target, config)
    assert _tree(source) == before
    copied = _tree(target)
    named = tu.config_hash(config)
    assert json.loads(copied.pop(tu.MARKER)) == {"purpose": tu.PURPOSE, "run_config_hash": named}
    for generation in (1, 2):
        for role in tu.ROLES:
            own = f"{role}{generation}"
            path = f"generations/g{generation:06d}/records/{role}.json"
            assert json.loads(copied.pop(path)) == {
                **json.loads(before[path]),
                "run_config_hash": named,
            }
            weights = f"checkpoints/{own}.safetensors"
            assert copied.pop(weights) == before[weights]
    assert copied == {}, "nothing else is copied: no manifest, no learner state, no run config"
    tu.require_copy(target, config)
    tu.copy_weights(source, target, CONFIG)  # a copy may be made again
    with pytest.raises(tu.Refused, match="not the copy made for this size"):
        tu.require_copy(target, config)


def test_only_a_copy_is_played_with_and_only_a_copy_is_replaced(tmp_path: Path) -> None:
    source, other = tmp_path / "source", tmp_path / "other"
    _trained(source)
    _trained(other)
    with pytest.raises(tu.Refused, match="not the copy"):
        tu.require_copy(source, CONFIG)
    with pytest.raises(tu.Refused, match="is not a copy made here"):
        tu.copy_weights(source, other, CONFIG)
    assert _tree(other) == _tree(source)


def test_the_training_loop_does_not_go_on_from_a_copy(tmp_path: Path) -> None:
    source, target = tmp_path / "source", tmp_path / "copy"
    _trained(source)
    tu.copy_weights(source, target, CONFIG)
    with pytest.raises(layout.RunDirError, match=r"\[1, 2\], not 0\.\.1"):
        layout.latest_complete(target)


def test_nothing_here_can_send_a_file_anywhere() -> None:
    text = (ROOT / "scripts/two_units.py").read_text()
    for word in ("urllib", "http", "bucket", "push", "upload", "drive"):
        assert word not in text.lower(), word


# ---- processors ----


def test_two_units_never_share_a_physical_core_when_the_cores_can_be_divided() -> None:
    def neighbours(cpu: int) -> tuple[int, ...]:
        return (cpu % 6, cpu % 6 + 6)

    assert tu.split_cpus(range(12), 2, neighbours) == [(0, 1, 2, 6, 7, 8), (3, 4, 5, 9, 10, 11)]
    assert tu.split_cpus(range(5), 2, lambda cpu: (cpu,)) == [(0, 1), (2, 3)]
    with pytest.raises(tu.Refused, match="1 processors cannot be shared by 2"):
        tu.split_cpus([3], 2)


def test_the_processors_of_a_core_are_read_from_the_kernel(tmp_path: Path) -> None:
    for cpu, text in ((0, "0,6\n"), (1, "0-1\n"), (2, "odd\n")):
        path = tmp_path / f"cpu{cpu}/topology/thread_siblings_list"
        path.parent.mkdir(parents=True)
        path.write_text(text)
    assert [tu.siblings(cpu, tmp_path) for cpu in range(4)] == [(0, 6), (0, 1), (2,), (3,)]


# ---- playing units: a stand-in launcher that leaves what the real one leaves ----

#: What the real launcher and service left of one unit in a rehearsal: 96 games in each of two generations.
REAL = ROOT / "fixtures/play-unit"
LAUNCHER = """
import json, os, pathlib, sys, time
real = pathlib.Path(REAL)
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
name, out = args["--run-id"], pathlib.Path(args["--out"])
mode = json.loads(pathlib.Path(args["--config"]).read_text())["mode"]
work, own = pathlib.Path(args["--work-dir"]), out / name
if mode == "hang":
    time.sleep(60)
if mode == "die":
    sys.exit(3)
if mode == "refuse":
    (own / "generation-void.json").write_text(json.dumps({"reason": "out of memory"}))
    sys.exit(1)
work.mkdir(parents=True, exist_ok=True)
log, lines = (work / "phases.jsonl").open("a"), iter((real / "phases.jsonl").read_text().splitlines())
for g in (3, 4):
    for line in lines:
        print(line, file=log, flush=True)
        if json.loads(line)["phase"] == "native_generation":
            print(line.replace("native_generation", "generation"), file=log, flush=True)
            break
    played = work / f"play/g{g}"
    (played / "episodes").mkdir(parents=True)
    (played / "episodes/a.json").write_text(f"game of {g}")
    (played / "league-run.json").write_text("{}")
    (work / f"play/summary-g{g}.json").write_text(json.dumps({"rescore": {"sampled": g}}))
    (played / "inference-env.json").write_bytes((real / "inference-env.json").read_bytes())
    time.sleep(0.7)
if mode == "unreadable":
    (played / "inference-env.json").write_text("{}")
if mode == "short":
    (played / "league-run.json").unlink()
record = json.loads((real / "generation-run.json").read_text())
if mode == "routed":
    record["generations"][1]["native_games"] -= 1
(own / "generation-run.json").write_text(json.dumps(record))
(own / "seen.json").write_text(json.dumps({"env": dict(os.environ), "cpus": sorted(os.sched_getaffinity(0))}))
"""


@pytest.fixture
def make_unit(tmp_path: Path) -> Callable[..., tu.Unit]:
    launcher = tmp_path / "launcher.py"
    launcher.write_text(LAUNCHER.replace("REAL", repr(str(REAL))))
    _trained(tmp_path / "source")
    (tmp_path / tu.PROFILE).parent.mkdir(parents=True)
    (tmp_path / tu.PROFILE).write_text((ROOT / tu.PROFILE).read_text())
    (tmp_path / "config/regulation").mkdir(parents=True)
    for name in ("active.json", "engine-data.json"):
        (tmp_path / "config/regulation" / name).write_text(
            (ROOT / "config/regulation" / name).read_text()
        )

    def make(name: str, mode: str = "play", cpus: tuple[int, ...] | None = None) -> tu.Unit:
        directory = tmp_path / ".tmp" / f"speed-test-{tu.PREFIX}{name}"
        directory.mkdir(parents=True)
        config = {"mode": mode}
        (directory / "config.json").write_text(json.dumps(config))
        tu.copy_weights(tmp_path / "source", directory / "run", config)
        ctx = base.Context(
            root=tmp_path,
            out=directory / "out",
            config=directory / "config.json",
            plan=directory / "plan.json",
            run_dir=directory / "run",
            ledger=tmp_path / "ledger",
            node_bin=tmp_path,
            env={"OWN": name},
            checkpoint_a=1,
            checkpoint_b=2,
            launcher=(sys.executable, str(launcher)),
        )
        plan = {**st.smoke_plan(PLAN), "min_native_games_per_generation": 1}
        return tu.Unit(name, st.Stage(ctx, plan, held=False), config, cpus)

    return make


def _like(invented: Any, real: Any, at: str = "") -> list[str]:
    """Where an invented record has a field the real one has not, or one of another kind."""
    if isinstance(invented, dict) and not at.endswith(("episodes", "g3", "g4")):
        out = [f"{at}.{key}: missing" for key in invented if key not in real]
        for key in invented.keys() & real.keys():
            out += _like(invented[key], real[key], f"{at}.{key}")
        return out
    numbers = isinstance(invented, int | float) and isinstance(real, int | float)
    return [] if numbers or type(invented) is type(real) else [f"{at}: another kind"]


def test_two_units_play_at_the_same_time_each_with_its_own_processors_and_cache(
    make_unit: Callable[..., tu.Unit],
) -> None:
    cpus = tu.split_cpus(sorted(os.sched_getaffinity(0)), 2)
    units = [make_unit(f"pair-{n}", cpus=cpus[n - 1]) for n in (1, 2)]
    done = tu.play_units(units)
    assert "void" not in done, done
    seen = [json.loads((unit.out / "seen.json").read_text()) for unit in units]
    assert [tuple(found["cpus"]) for found in seen] == cpus
    caches = {found["env"][tu.RINV_CACHE_ENV] for found in seen}
    assert len(caches) == 2 and [found["env"]["OWN"] for found in seen] == ["pair-1", "pair-2"]
    windows = [unit["window"] for unit in done["units"]]
    assert max(start for start, _ in windows) < min(end for _, end in windows)
    for unit in done["units"]:
        assert unit["games"] == 96 and unit["decisions"] == 2259 and unit["cpus"] == len(cpus[0])
        assert unit["wall_ms"] == 74976 and unit["cold_wall_ms"] == 120997
        assert unit["shadow_games"] == 64 and unit["audit_checked"] == 1027
        seconds = {name: unit["phases"][name]["seconds"] for name in ("wave", *tu.FLOORS)}
        assert seconds == {"wave": 14.3, "audit_floor": 8.1, "rescore": 12.0, "shadow": 18.0}
        # the service makes its full check at its first reload: in the cold generation
        assert unit["full_check_seconds"] == 0 and unit["full_check_of_the_run_seconds"] == 0.3
        assert _like(_unit("x", 1, 1.0), unit) == [], "the invented units below have the real form"
        assert unit["check"]["passed"] is True and unit["check"]["batching"] == "mixed"
        assert unit["rescore"] == [{"sampled": 3}, {"sampled": 4}]
        assert unit["episodes"].keys() == {"g3", "g4"} and unit["role_cpu_ms"]["service"] == 13900
    assert not any(unit.work.exists() for unit in units), "the games are deleted once they are read"
    for unit in units:
        kept = {path.name for path in unit.out.iterdir()}
        assert {"phases.jsonl", "g3-inference-env.json", "g4-inference-env.json"} <= kept


def test_the_check_of_each_new_pair_of_checkpoints_stays_in_the_generations_time(
    make_unit: Callable[..., tu.Unit],
) -> None:
    unit, watch = make_unit("single"), st.PhaseWatch(Path("none"), Path("none"))
    tu.play_units([unit])
    for generation in (3, 4):
        (unit.work / f"play/g{generation}/episodes").mkdir(parents=True)
        (unit.work / f"play/g{generation}/league-run.json").write_text("{}")
        (unit.work / f"play/g{generation}/inference-env.json").write_bytes(
            (REAL / "inference-env.json").read_bytes()
        )
    marks = [("play", "generation", 0.0, 10.0), ("service", "gate_rinv", 10.0, 13.0)]
    marks += [("service", "gate_cross", 13.0, 15.0), ("play", "generation", 10.0, 90.0)]
    watch.spans = [st.Span(*mark) for mark in marks]
    found = tu.read_unit(unit, watch, tu.PlayThread(unit.stage.ctx.config), 0)
    assert found["full_check_seconds"] == found["full_check_of_the_run_seconds"] == 3
    assert found["settings"] == "colab-l4-v3"
    assert found["all_phases"] == {
        "cold": {"play/generation": 10.0},
        "warm": {
            "play/generation": 80.0,
            "service/gate_cross": 2.0,
            "service/gate_rinv": 3.0,
        },
    }


def test_a_phase_that_comes_twice_is_added_up() -> None:
    spans = [st.Span("standing", "build", 0.0, 14.0), st.Span("standing", "build", 20.0, 21.5)]
    assert tu.seconds_by_phase(spans, 0.0, 30.0) == {"standing/build": 15.5}
    assert tu.seconds_by_phase(spans, 14.0, 30.0) == {"standing/build": 1.5}


@pytest.mark.parametrize(
    ("mode", "says"),
    [
        ("refuse", "out of memory"),
        ("die", "the launcher left no record"),
        ("routed", "games were routed to Showdown"),
        ("short", "do not cover every generation"),
        ("unreadable", "could not be read: KeyError: 'r_inv'"),
    ],
)
def test_a_unit_that_fails_says_why(
    make_unit: Callable[..., tu.Unit], mode: str, says: str
) -> None:
    done = tu.play_units([make_unit("single", mode)])
    assert says in done["void"] and done["void"].startswith("single: ")
    if mode in ("routed", "short"):
        none = {"aborted": False, "attempts": [], "left_native": []}
        assert done["units"][0]["attempts"] == [{"generation": g, **none} for g in ("g3", "g4")]


def test_a_failing_unit_stops_the_other_one(make_unit: Callable[..., tu.Unit]) -> None:
    started = time.monotonic()
    done = tu.play_units([make_unit("pair-1", "hang"), make_unit("pair-2", "refuse")])
    assert time.monotonic() - started < 30
    assert "pair-1: stopped, because the other unit failed" in done["void"]
    assert "pair-2: out of memory" in done["void"]


def test_the_time_limit_stops_a_step_that_runs(make_unit: Callable[..., tu.Unit]) -> None:
    done = tu.play_units([make_unit("single", "hang")], deadline=time.monotonic() + 1)
    assert done["void"] == tu.CUT and done["units"] == [{"name": "single", "void": tu.CUT}]


def test_a_unit_that_cannot_be_started_leaves_nothing_running(
    make_unit: Callable[..., tu.Unit], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = make_unit("pair-1", "hang"), make_unit("pair-2")
    begun: list[subprocess.Popen[bytes]] = []
    real = tu.start

    def start(unit: tu.Unit) -> subprocess.Popen[bytes]:
        if begun:
            raise FileNotFoundError("taskset")
        begun.append(real(unit))
        return begun[0]

    monkeypatch.setattr(tu, "start", start)
    with pytest.raises(FileNotFoundError):
        tu.play_units([first, second])
    assert begun[0].returncode is not None


def test_networks_that_are_no_copy_are_refused_before_anything_starts(
    make_unit: Callable[..., tu.Unit],
) -> None:
    unit = make_unit("single")
    (unit.stage.ctx.run_dir / tu.MARKER).unlink()
    with pytest.raises(tu.Refused, match="not the copy"):
        tu.play_units([unit])
    assert not unit.out.exists()


def test_the_command_is_the_speed_tests_on_the_units_processors(
    make_unit: Callable[..., tu.Unit],
) -> None:
    unit = make_unit("pair-1", cpus=(0, 2))
    command = tu.unit_command(unit)
    assert command[:3] == ["taskset", "-c", "0,2"] and "--native-profile" not in command
    assert command[command.index("--arm") + 1] == "native-wave"
    assert command[command.index("--setting") + 1] == "2"
    assert command[-2:] == ["--skip-generations", "0"]
    held = tu.Unit("half", st.Stage(unit.stage.ctx, unit.stage.plan), unit.config)
    assert tu.unit_command(held)[0] == sys.executable
    assert "--native-profile" in tu.unit_command(held)


def test_a_unit_plays_with_its_own_settings_file_and_that_has_to_be_on_record(
    make_unit: Callable[..., tu.Unit],
) -> None:
    made = make_unit("single")
    root, other = made.stage.ctx.root, "config/native-play/colab-l4-4-writers-v3.json"
    (root / other).write_text((ROOT / other).read_text())
    unit = tu.Unit("single", st.Stage(made.stage.ctx, made.stage.plan), made.config, None, other)
    assert tu.unit_command(unit)[-3] == str(root / other)
    [found] = tu.play_units([unit])["units"]
    assert "not recorded that it played with the settings colab-l4-4-writers-v3" in found["void"]
    for name, void in (("colab-l4-v3", True), ("colab-l4-4-writers-v3", False)):
        (unit.out / "native-profile.json").write_text(json.dumps({"name": name}))
        [found] = tu.play_units([unit])["units"]
        assert ("void" in found) is void


def test_the_wait_for_the_last_games_is_read_for_each_generation() -> None:
    spans = [
        st.Span("play", "wave", 0.0, 80.0),
        st.Span("service", "wave", 0.0, 81.0),
        st.Span("play", "writing", 5.0, 96.04),
        st.Span("play", "wave", 200.0, 290.0),
        st.Span("play", "writing", 203.0, 290.0),
    ]
    assert tu.writing_after_the_games(spans) == [16.0, 0.0]
    assert tu.writing_after_the_games(spans[:-1]) == [], "a line was lost"


# ---- what is watched meanwhile ----


def test_the_play_threads_share_is_read_from_the_kernel(tmp_path: Path) -> None:
    config = Path("/x/config.json")
    for pid, words in ((7, b"node\0other"), (8, b"node\0--session\0--config\0/x/config.json\0")):
        (tmp_path / f"{pid}/task/{pid}").mkdir(parents=True)
        (tmp_path / f"{pid}/cmdline").write_bytes(words)
    (tmp_path / "self").mkdir()
    (tmp_path / "9").mkdir()
    stat = tmp_path / "8/task/8/stat"
    stat.write_text("8 (node) R 1 8 8 0 0 0 0 0 0 0 40 10 0 0\n")
    watch = tu.PlayThread(config, tmp_path)
    watch.look()
    assert [ticks for _, ticks in watch.seen] == [50]
    hertz = os.sysconf("SC_CLK_TCK")
    watch.seen = [(0.0, 0), (10.0, 0), (20.0, 6 * hertz), (99.0, 0)]
    assert watch.busy_percent(10, 20) == 60
    assert watch.busy_percent(98, 100) is None
    stat.unlink()
    watch.look()  # it ended
    assert len(watch.seen) == 4


def test_the_gpus_use_and_memory_are_read_each_second(tmp_path: Path) -> None:
    program = tmp_path / "smi"
    program.write_text("#!/bin/sh\necho '10, 900'\necho '[N/A], 5'\necho '50, 1200'\nsleep 60\n")
    program.chmod(0o755)
    watch = tu.GpuWatch(tmp_path / "gpu.csv", [str(program)])
    with watch:
        until = time.monotonic() + 10
        while "1200" not in (tmp_path / "gpu.csv").read_text() and time.monotonic() < until:
            time.sleep(0.05)
    assert watch.figures() == {"mean_percent": 30, "max_percent": 50, "max_memory_mib": 1200}
    with tu.GpuWatch(tmp_path / "none.csv", ["no-such-program"]) as none:
        pass
    assert none.figures() == {}


# ---- the session ----

FIXED, EACH = 40.0, 0.012


def _unit(name: str, games: int, seconds: float, start: float = 0.0, **more: Any) -> dict[str, Any]:
    """A unit whose generation takes `seconds` beside 20 s of shadow check and 5 s of the full start check, which a real
    unit has in its cold generation."""
    return {
        "name": name,
        "games": games,
        "decisions": games * 24,
        "wall_ms": round((seconds + 25) * 1000),
        "cpu_ms": 1,
        "shadow_games": 64,
        "phases": {"wave": {"seconds": seconds}, "shadow": {"seconds": 20.0}},
        "full_check_seconds": 5.0,
        "full_check_of_the_run_seconds": 5.0,
        "window": [start, start + seconds + 25],
        "check": {"passed": True, "environment": "e", "batching": "mixed", "queries": 1},
        "episodes": {g: {f"{n}": f"{g}{n}" for n in range(games)} for g in ("g3", "g4")},
        **more,
    }


def _steps(fixed: float = FIXED, each: float = EACH, beside: float = 1.3) -> dict[str, Any]:
    """What the steps leave when a generation takes `fixed` seconds and `each` second for a decision, and a unit beside
    another one takes `beside` times as long."""

    def seconds(games: int) -> float:
        return fixed + each * games * 24

    half = seconds(384) * beside
    return {
        "single": {"units": [_unit("single", 768, seconds(768))]},
        "pair": {"units": [_unit("pair-1", 384, half), _unit("pair-2", 384, half, 3.0)]},
        "half": {"units": [_unit("half", 384, seconds(384))]},
        "quarter": {"units": [_unit("quarter", 192, seconds(192))]},
    }


class Player:
    """Stands in for the runs: `steps` is what each leaves, and each takes `slower` times its declared time."""

    def __init__(self, steps: dict[str, Any], slower: float = 1) -> None:
        self.steps, self.slower, self.now = steps, slower, 0.0
        self.played: list[str] = []

    def clock(self) -> float:
        return self.now

    def __call__(self, units: Any, deadline: float, clock: Any) -> dict[str, Any]:
        self.played.append(units)
        self.now += self.slower * DECLARED["steps"][units]["expected_minutes"] * 60
        return json.loads(json.dumps(self.steps[units]))  # type: ignore[no-any-return]


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tu.Session]:
    monkeypatch.setattr(tu.Session, "units", lambda _self, step: step)

    def make(player: Player, deadline: float = 90 * 60) -> tu.Session:
        store = st.Store(tmp_path / "results")
        return tu.Session(ROOT, DECLARED, store, deadline=deadline, clock=player.clock, play=player)

    return make


def test_every_step_is_played_once_and_a_second_run_all_plays_nothing(
    session: Callable[..., tu.Session], capsys: pytest.CaptureFixture[str]
) -> None:
    player = Player(_steps())
    one = session(player)
    one.run_all()
    assert player.played == DECLARED["order"] and one.finished
    session(player).run_all()
    assert player.played == DECLARED["order"]
    assert "single: already finished" in capsys.readouterr().out


def test_a_failing_pair_stops_neither_the_other_sizes_nor_the_block(
    session: Callable[..., tu.Session],
) -> None:
    steps = _steps(0, 1038 / 2304 / 24)
    pair = steps["pair"]
    steps["pair"] = {"units": [{"name": "pair-1", "void": "x"}], "void": "pair-1: x"}
    player = Player(steps)
    one = session(player)
    one.run_all()
    result = tu.block(one)
    assert player.played == DECLARED["order"] and result["finished"] is False
    assert result["without_result"]["pair"]["void"] == "pair-1: x"
    assert result["second_unit"] is None and result["same_games"] is None
    assert result["fixed_part"]["decision"] == "4 machines pay"
    text = tu.headline(result)
    assert text.count("not measured.") == 2
    player.steps["pair"] = pair  # Run all once more, and now it works
    one.run_all()
    assert tu.block(one)["without_result"] == {} and one.finished


def test_a_step_that_would_pass_the_limit_is_left_out_and_a_shorter_one_may_still_fit(
    session: Callable[..., tu.Session],
) -> None:
    # 20 minutes for the single unit in place of 15: the later steps are taken to be as much slower
    player = Player(_steps(), slower=4 / 3)
    one = session(player, deadline=52 * 60)
    one.run_all()
    assert player.played == ["single", "pair", "quarter"]
    left = tu.block(one)["without_result"]
    assert list(left) == ["half"] and "left out" in left["half"]["void"]
    assert player.now <= 52 * 60


def test_what_went_wrong_is_not_replaced_by_left_out(session: Callable[..., tu.Session]) -> None:
    steps = {**_steps(), "single": {"units": [], "void": tu.CUT}}
    player = Player(steps)
    one = session(player)
    one.run("single")
    one.deadline = 0
    one.run("single")
    assert tu.block(one)["without_result"]["single"]["void"] == tu.CUT


def test_the_pair_is_repeated_only_when_its_gain_cannot_be_read(
    session: Callable[..., tu.Session],
) -> None:
    # the single unit: 768 * 24 decisions in 286 s; the pair as long as it is near 1.6 times that rate
    seconds = {"at the limit": 286.2 / 1.6 - 25, "clear": 286.2 / 1.35 - 25}
    for name, one_unit in seconds.items():
        steps = _steps()
        steps["pair"] = {"units": [_unit(f"pair-{n}", 384, one_unit) for n in (1, 2)]}
        player = Player(steps)
        one = session(player)
        for path in one.store.directory.glob("*.json"):
            path.unlink()
        one.run_all()
        again = name == "at the limit"
        assert player.played.count("pair") == 1 + again, name
        assert (one.store.load("pair-again") is not None) is again


def _measured(peak: int, answers: str = "a", total: int = 22_000) -> dict[str, Any]:
    return {"peak_mib": peak, "total_mib": total, "answers": answers, "repeats": True}


@pytest.mark.parametrize(
    ("usual", "largest", "first", "fit"),
    [
        (_measured(15_000), _measured(9_000), True, True),
        (_measured(15_000), _measured(12_000), True, False),
        (_measured(15_000), _measured(9_000, "b"), False, False),
        (_measured(10_000), _measured(11_000), False, True),
        ({"answers": "a", "repeats": True}, {"answers": "a", "repeats": True}, True, None),
        ({"answers": "a", "repeats": True}, {"answers": "a", "repeats": False}, False, None),
    ],
)
def test_the_largest_batches_go_first_when_that_needs_less_and_changes_no_answer(
    usual: dict[str, Any], largest: dict[str, Any], first: bool, fit: bool | None
) -> None:
    found = tu.service_reading(usual, largest)
    assert (found["largest_first"], found["two_fit"]) == (first, fit)


def _with_service(one: tu.Session, tmp_path: Path, measure: Callable[..., Any]) -> tu.Session:
    one.root, one.config = tmp_path, CONFIG
    one.installed = st.Installed(tmp_path, tmp_path, tmp_path)
    one.measure = measure
    return one


@pytest.mark.parametrize("peak", [9_000, 12_000])
def test_the_pair_is_played_only_when_two_services_fit(
    session: Callable[..., tu.Session], tmp_path: Path, peak: int
) -> None:
    asked: list[bool] = []

    def measure(_root: Path, _config: Path, _out: Path, *, largest_first: bool, cpu: bool) -> Any:
        asked.append(largest_first)
        assert not cpu
        return _measured(peak if largest_first else 15_000)

    player = Player(_steps())
    one = _with_service(session(player), tmp_path, measure)
    one.run_all()
    one.run_all()
    assert asked == [False, True], "measured once"
    assert one.service()["largest_first"] is True
    result = tu.block(one)
    assert result["service_memory"]["largest"]["peak_mib"] == peak
    if peak == 9_000:
        assert player.played == DECLARED["order"]
    else:
        assert player.played == [step for step in DECLARED["order"] if step != "pair"]
        assert "2 x 12000 MiB" in result["without_result"]["pair"]["void"]


def test_a_check_of_the_service_that_fails_stops_nothing(
    session: Callable[..., tu.Session], tmp_path: Path
) -> None:
    def measure(*_: Any, **__: Any) -> Any:
        raise st.CommandFailed("the service's memory", 1, 2.0, "CUDA out of memory")

    player = Player(_steps())
    one = _with_service(session(player), tmp_path, measure)
    one.run_all()
    assert player.played == DECLARED["order"] and one.service() == {}
    assert "out of memory" in tu.block(one)["service_memory"]["void"]


def test_the_check_runs_the_script_and_keeps_its_log(tmp_path: Path) -> None:
    python = tmp_path / ".tmp/gpu-venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint('said')\n"
        "open(sys.argv[3], 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    python.chmod(0o755)
    active = tmp_path / base.ACTIVE_REGULATION
    active.parent.mkdir(parents=True)
    active.write_text((ROOT / base.ACTIVE_REGULATION).read_text())
    told = {}
    for first, cpu in ((False, False), (True, True)):
        out = tmp_path / f"{first}.json"
        told[first] = tu.measure_service(
            tmp_path, tmp_path / "c.json", out, largest_first=first, cpu=cpu
        )
    assert told[False][:2] == ["-m", "scripts.service_memory"]
    assert "--largest-first" not in told[False] and "--rows" not in told[False]
    assert told[True][-5:] == ["--largest-first", "--device", "cpu", "--rows", "1"]
    assert (tmp_path / st.SERVICE_LOG).read_text().count("said") == 2


def test_the_logs_of_a_step_without_a_result_come_back_with_the_results(
    session: Callable[..., tu.Session], tmp_path: Path
) -> None:
    steps = _steps()
    steps["pair"] = {"units": [{"name": "pair-2", "void": "x"}], "void": "pair-2: x"}
    one = session(Player(steps))
    one.root = tmp_path
    for name in ("pair-2/out/pair-2/launcher.log", "pair-1/gpu-memory.csv"):
        log = tmp_path / f".tmp/speed-test-two-units-{name}"
        log.parent.mkdir(parents=True)
        log.write_text("all of it")
    one.run_all()
    kept = one.store.directory / "void-pair-logs"
    assert sorted(p.name for p in kept.rglob("*") if p.is_file()) == [
        "gpu-memory.csv",
        "launcher.log",
    ]


def test_nothing_is_played_before_the_install(tmp_path: Path) -> None:
    one = tu.Session(ROOT, DECLARED, st.Store(tmp_path))
    with pytest.raises(tu.Refused, match="nothing is installed"):
        one.make_weights()
    one.config = CONFIG
    with pytest.raises(tu.Refused, match="nothing is installed"):
        one.units("single")


def test_the_units_of_a_step_get_a_stage_a_copy_and_a_share_of_the_processors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained: list[st.Stage] = []

    def make_stage(root: Path, name: str, config: Any, plan: Any, _i: Any, *, cpu: bool) -> Any:
        directory = root / f".tmp/speed-test-{name}"
        directory.mkdir(parents=True, exist_ok=True)
        ctx = base.Context(
            root, directory / "out", directory / "config.json", directory / "plan.json",
            directory / "run", root, root, {"A": "b"}, 1, 2,
        )  # fmt: skip
        return st.Stage(ctx, plan, held=not cpu)

    def train(stage: st.Stage) -> dict[str, Any]:
        trained.append(stage)
        _trained(stage.ctx.run_dir)
        return {}

    monkeypatch.setattr(st, "make_stage", make_stage)
    monkeypatch.setattr(st, "train", train)
    (tmp_path / st.PLAN).parent.mkdir(parents=True)
    (tmp_path / st.PLAN).write_text(json.dumps(PLAN))
    installed = st.Installed(tmp_path, tmp_path, tmp_path)
    one = tu.Session(
        tmp_path, DECLARED, st.Store(tmp_path / "r"), installed, CONFIG, regimes="together"
    )
    one.make_weights()
    one.make_weights()
    assert len(trained) == 1, "the networks are made once"
    pair, [half] = one.units("pair"), one.units("half")
    assert [unit.name for unit in pair] == ["pair-1", "pair-2"] and half.name == "half"
    assert pair[0].config == half.config != pair[1].config
    assert half.cpus is None and not set(pair[0].cpus or ()) & set(pair[1].cpus or ())
    assert len({unit.stage.ctx.run_dir for unit in (*pair, half)}) == 3
    for unit in (*pair, half):
        tu.require_copy(unit.stage.ctx.run_dir, unit.config)
        assert unit.stage.ctx.env == {"A": "b", st.REGIMES_ENV: "together"}
    one.store.save(tu.SERVICE, {"reading": {"largest_first": True}})
    assert one.units("half")[0].stage.ctx.env[tu.LARGEST_FIRST_ENV] == "1"
    late = tu.Session(
        tmp_path / "x", DECLARED, one.store, installed, CONFIG, deadline=0, clock=lambda: 1.0
    )
    (tmp_path / "x" / st.PLAN).parent.mkdir(parents=True)
    (tmp_path / "x" / st.PLAN).write_text(json.dumps(PLAN))
    with pytest.raises(tu.Refused, match="making the networks"):
        late.make_weights()
    tu.clean(tmp_path)
    assert not list((tmp_path / ".tmp").rglob("*.safetensors")), "no network outlives the session"


# ---- the reading ----


def _read(session: Callable[..., tu.Session], steps: dict[str, Any]) -> dict[str, Any]:
    one = session(Player(steps))
    for path in one.store.directory.glob("*.json"):
        path.unlink()
    for name, step in steps.items():
        one.store.save(name, step)
    return tu.block(one)


def test_the_line_gives_back_the_seconds_that_do_not_shrink(
    session: Callable[..., tu.Session],
) -> None:
    found = _read(session, _steps(fixed=190, each=468 / 2304 / 24))["fixed_part"]
    assert found["seconds"] == pytest.approx(190 + 5 / 25, abs=0.1)
    assert found["low"] < 180 and found["high"] > 200 and found["on_one_line"] is True
    assert found["sizes"] == [192, 384, 768]
    assert found["checks_with_a_smallest_size"]["192"] == {
        "audit_floor": 0,
        "rescore": 0,
        "shadow": 20.0,
    }
    assert found["full_start_check"] == {"768": 5.0, "384": 5.0, "192": 5.0}


@pytest.mark.parametrize(
    ("fixed", "play", "decision"),
    [
        (0, 1038, "4 machines pay"),
        (190, 468, "4 machines do not pay"),
        (120, 1000, "not decided"),
    ],
)
def test_the_two_cases_are_told_apart_and_between_them_nothing_is_decided(
    session: Callable[..., tu.Session], fixed: float, play: float, decision: str
) -> None:
    found = _read(session, _steps(fixed, play / 2304 / 24))["fixed_part"]
    assert found["decision"] == decision, found
    assert found["width"] < 60 < found["widest_for_a_decision"] == 100


def test_a_range_that_is_too_wide_decides_nothing(session: Callable[..., tu.Session]) -> None:
    steps = _steps(0, 1038 / 2304 / 24)
    wide = steps["quarter"]["units"][0]
    wide["wall_ms"] += 60_000  # the smallest size does not lie on the line of the others
    found = _read(session, steps)["fixed_part"]
    assert found["on_one_line"] is False and found["width"] > 100
    assert found["decision"] == "not decided"
    assert "do not lie on one line" in tu.headline(_read(session, steps))


def test_a_lost_line_of_the_phase_log_decides_nothing(session: Callable[..., tu.Session]) -> None:
    steps = _steps(0, 1038 / 2304 / 24)
    assert _read(session, steps)["fixed_part"]["decision"] == "4 machines pay"
    steps["half"]["bad_phase_lines"] = 1
    result = _read(session, steps)
    assert result["fixed_part"]["decision"] == "not decided"
    assert "Lines of the phase log were lost" in tu.headline(result)


def test_two_sizes_give_a_wider_range_and_one_gives_none(
    session: Callable[..., tu.Session],
) -> None:
    steps = _steps()
    three = _read(session, steps)["fixed_part"]["width"]
    del steps["quarter"]
    assert _read(session, steps)["fixed_part"]["width"] > three
    del steps["half"]
    assert _read(session, steps)["fixed_part"] is None


def test_the_rule_gives_the_known_numbers_of_machines() -> None:
    def allowed(fixed: float, shared: float) -> list[int]:
        return [tu.machines(fixed, shared, other, 10, 8) for other in (120, 183)]

    assert allowed(0, 1038) == [8, 5]
    assert allowed(190, 468) == [1, 1]


@pytest.mark.parametrize(
    ("beside", "reading"),
    [(1.0, 2), (1.4, 1), (2.0, 0)],
)
def test_the_gain_is_read_by_the_limits_set_before_the_run(
    session: Callable[..., tu.Session], beside: float, reading: int
) -> None:
    result = _read(session, _steps(beside=beside, fixed=0))
    found = result["second_unit"]
    assert found["reading"] == DECLARED["gain"]["readings"][reading], found
    assert found["low"] < found["high"] and found["pairs"] == 1
    assert found["reading"] in tu.headline(result)


def test_a_gain_across_a_limit_is_not_read(session: Callable[..., tu.Session]) -> None:
    steps = _steps()
    steps["pair"] = {"units": [_unit(f"pair-{n}", 384, 286.2 / 1.6 - 25) for n in (1, 2)]}
    result = _read(session, steps)
    assert result["second_unit"]["reading"] is None
    assert "the range crosses a limit" in tu.headline(result)


def test_the_same_games_must_leave_the_same_bytes(session: Callable[..., tu.Session]) -> None:
    same = _read(session, _steps())["same_games"]
    assert same == {
        "records_compared": 768,
        "different": 0,
        "every_game_has_a_record": True,
        "checks_passed": True,
        "one_environment": True,
        "units_may_share_a_gpu": True,
    }
    other = _steps()
    other["pair"]["units"][0]["episodes"]["g4"]["7"] = "another"
    unchecked = _steps()
    unchecked["pair"]["units"][1]["check"]["passed"] = False
    fewer = _steps()
    for unit in (fewer["half"]["units"][0], fewer["pair"]["units"][0]):
        del unit["episodes"]["g3"]["7"]
    elsewhere = _steps()
    elsewhere["pair"]["units"][0]["check"]["environment"] = "f"
    for steps in (other, unchecked, fewer, elsewhere):
        result = _read(session, steps)
        assert result["same_games"]["units_may_share_a_gpu"] is False
        assert "Units MAY NOT share a GPU" in tu.headline(result)
        assert "The second one is not played alone" in tu.headline(result)


def test_the_block_is_small_and_says_what_the_networks_are(
    session: Callable[..., tu.Session],
) -> None:
    result = _read(session, _steps())
    count, digest = result["steps"]["half"]["units"][0]["episodes"]["g4"]
    assert count == 384 and len(digest) == 16
    assert digest == result["steps"]["pair"]["units"][0]["episodes"]["g4"][1]
    assert len(json.dumps(result)) < 10_000
    assert "copies serve this measurement only" in result["networks"]
    assert "SMOKE" in tu.headline({**result, "smoke": True})
    empty = _read(session, {})
    assert tu.headline(empty).count("not measured") == 3 and empty["steps"] == {}
