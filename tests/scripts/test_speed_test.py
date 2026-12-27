"""scripts/speed_test.py: the helper of the Colab speed test notebook."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.native_profile import check_seat_shadow, parse_profile
from areneon_ml.loop.native_service import ServiceCommandError, profiled_flags, service_command

from scripts import native_profile as base
from scripts import speed_test as st
from tests.native_ledger_names import native_ledger_name

ROOT = Path(__file__).resolve().parents[2]
PROFILES = (st.NATIVE_PROFILE, st.MORE_THREADS_PROFILE)
FIELDS = (
    "games",
    "native_games",
    "decisions",
    "cpu_ms",
    "wall_ms",
    "shadow_games",
    "shadow_diffs",
    "audit_stride",
    "audit_checked",
    "audit_eligible",
)


def committed(path: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((ROOT / path).read_text())
    return loaded


def record(arm: str, rows: list[tuple[int, ...]]) -> dict[str, Any]:
    return {
        "arm": arm,
        "setting": 2 if arm == st.NATIVE else 4,
        "generations": [dict(zip(FIELDS, row, strict=True)) for row in rows],
        "startup": {"roles": [{"role": "play", "cold_cpu_ms": 9, "warm_cpu_ms": 7}]},
    }


#: One native and one Showdown run of a finished window of seven generations, and the figures its verdict printed.
WINDOW_NATIVE = record(
    st.NATIVE,
    [
        (2304, 1567, 56447, 461030, 447747, 79, 0, 13, 2987, 38596),
        (2304, 1516, 55340, 434450, 393648, 76, 0, 13, 2640, 36335),
        (2304, 1529, 55913, 432970, 386689, 77, 0, 13, 3029, 37300),
        (2304, 1542, 55242, 430360, 387258, 78, 0, 13, 2950, 36765),
        (2304, 1495, 55586, 446760, 401679, 75, 0, 13, 3044, 36244),
        (2304, 1530, 55464, 426050, 383186, 77, 0, 13, 3086, 37252),
        (2304, 1582, 56787, 416470, 373620, 80, 0, 13, 2897, 39069),
    ],
)


# ---- the module and its committed inputs ----


def test_the_helper_imports_only_the_standard_library_and_the_other_helper() -> None:
    tree = ast.parse(Path(st.__file__).read_text())
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules - set(sys.stdlib_module_names) == {"scripts"}


def test_the_plan_is_the_windows_with_fewer_warm_generations() -> None:
    plan, window = committed(st.PLAN), committed(base.BASE_PLAN)
    assert plan["generations"] == {"cold": 1, "warm": 1}
    changed = {k for k in window if plan[k] != window[k]}
    floors = {"min_games", "min_decisions", "min_native_games_per_generation", "shadow_min_games"}
    others = {"generations", "generation_timeout_minutes", "native_threads"}
    assert changed == {*others, *floors}
    assert plan.keys() == window.keys()
    assert {st.SHOWDOWN_PROCESSES, st.MORE_PROCESSES} == set(plan["game_processes"])


@pytest.mark.parametrize("path", PROFILES)
def test_the_plan_plays_what_each_settings_file_says(path: str) -> None:
    plan, profile = committed(st.PLAN), committed(path)
    assert profile["native_threads"] in plan["native_threads"]
    assert profile["writers"] == 3
    for key in ("native_workers", "service_slots", "seat_shadow"):
        assert plan[key] == profile[key], key
    assert profile["audit"].endswith(f",{plan['audit_mode']}")


@pytest.mark.parametrize("path", PROFILES)
def test_the_service_command_is_one_the_training_loop_accepts_with_a_settings_file(
    path: str, tmp_path: Path
) -> None:
    profile = parse_profile(committed(path))
    env = stage(tmp_path).ctx.env
    command = service_command(env, profile.service_slots)
    flags = profiled_flags(command)
    assert {"--worker-bin", "--dex", "--open-dex", "--sheet-config", "--slots"} <= flags.keys()
    at = command.index("--slots")
    with pytest.raises(ServiceCommandError, match="--run-dir"):
        profiled_flags([*command[:at], "--run-dir", "/r", *command[at:]])


def test_a_seat_configuration_shadows_as_the_settings_file_says(tmp_path: Path) -> None:
    path = tmp_path / "seat.json"
    path.write_text(json.dumps(base.damage_aware_stub(committed(st.PLAN))))
    check_seat_shadow(parse_profile(committed(st.NATIVE_PROFILE)), path)


def test_the_config_is_the_public_one_for_the_live_ledger_with_the_low_learning_rate() -> None:
    config, public = committed(st.CONFIG), committed(base.BASE_CONFIG)
    assert config["ppo"] == {**public["ppo"], "learning_rate_micro": 30}
    assert config["model"]["encoder"].pop("options") == {
        "candidate_matchup": True,
        "recent_history": True,
        "history_facts": True,
        "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": "0" * 64},
    }
    # A Pokemon can show nine moves in the active formats; the older file, which runs have used, has eight places.
    assert (
        config["model"]["encoder"].pop("max_moves")
        == public["model"]["encoder"].pop("max_moves") + 1
    )
    assert config["model"] == public["model"] and config["learner"] == public["learner"]
    active = json.loads((ROOT / base.ACTIVE_REGULATION).read_text())
    assert config["sheet_regimes"] == {
        "open_format": active["open_format_id"],
        "closed_share_ppm": 500_000,
        "open_only_generations": 0,
        "closed_sheet_source": "belief",
    }
    backends = config["generation"].pop("backends")
    size = [config["generation"].pop("games")]
    size += [b.pop("games") for b in config["generation"]["baseline_games"]]
    public_size = [public["generation"].pop("games")]
    public_size += [b.pop("games") for b in public["generation"]["baseline_games"]]
    assert config["generation"] == public["generation"]
    assert [3 * n for n in size] == public_size, "a third of the games, in the same mix"
    assert config["experiment_arm"] is True
    assert [b["tier"] for b in backends] == ["provisional"]
    plan = committed(st.PLAN)
    assert size[0] >= plan["min_native_games_per_generation"]
    assert sum(size) >= plan["min_games"]


# ---- the machine ----


GOOD = {"vcpus": 12, "ram_gib": 52.9, "ram_available_gib": 50.0, "disk_free_gib": 180.0, "cpu": "x"}


def test_this_machine_is_read(tmp_path: Path) -> None:
    machine = st.read_machine(tmp_path)
    assert machine["vcpus"] >= 1 and machine["disk_free_gib"] >= 0
    assert 0 < machine["ram_available_gib"] <= machine["ram_gib"]


def test_a_machine_under_a_limit_is_refused_and_every_limit_is_named() -> None:
    assert st.check_machine(GOOD, st.FULL_LIMITS) == []
    small = {"vcpus": 2, "ram_gib": 12.7, "ram_available_gib": 9.0, "disk_free_gib": 5.0}
    with pytest.raises(st.Refused, match=r"vCPUs: this runtime has 2.*memory.*12\.7.*disk.*5\.0"):
        st.check_machine(small, st.FULL_LIMITS)
    for key, value in (
        ("vcpus", 7),
        ("ram_gib", 27.9),
        ("ram_available_gib", 21.9),
        ("disk_free_gib", 39.9),
    ):
        with pytest.raises(st.Refused, match="needs at least"):
            st.check_machine({**GOOD, key: value}, st.FULL_LIMITS)


def test_eight_to_eleven_vcpus_are_accepted_with_a_warning() -> None:
    for vcpus in (8, 11):
        [warning] = st.check_machine({**GOOD, "vcpus": vcpus}, st.FULL_LIMITS)
        assert warning.startswith(f"{vcpus} vCPUs")


def test_a_machine_with_no_gpu_can_only_run_the_smoke() -> None:
    def none(_argv: object) -> str:
        raise OSError("no nvidia-smi")

    assert st.gpu_index(lambda _argv: "CUDA Version: 13.0", smoke_only=False) == "cu130"
    assert st.gpu_index(none, smoke_only=True) == "cpu"
    with pytest.raises(st.Refused, match="no usable GPU"):
        st.gpu_index(none, smoke_only=False)


@pytest.mark.parametrize(("new", "old"), [("v4", "v3"), ("6-threads-v4", "6-threads-v3")])
def test_the_l4_settings_are_the_earlier_ones_with_three_writers(new: str, old: str) -> None:
    found, before = (committed(f"config/native-play/colab-l4-{name}.json") for name in (new, old))
    parse_profile(found)
    assert (found["writers"], before["writers"]) == (3, 2)
    same = {key: before[key] for key in ("name", "basis", "writers")}
    assert found | same == before
    assert {f"config/native-play/colab-l4-{new}.json"} <= set(PROFILES)


def test_a_machine_other_than_the_settings_files_is_named_and_not_refused() -> None:
    profile = committed(st.NATIVE_PROFILE)
    assert st.machine_notes(profile, 12, "NVIDIA L4, 23034\n") == []
    notes = st.machine_notes(profile, 8, "NVIDIA L4, 40960")
    assert len(notes) == 2 and all(profile["name"] in note for note in notes)
    assert "8 vCPUs, not 12" in notes[0] and "40960 MiB" in notes[1]


def test_another_gpu_than_the_settings_files_is_refused() -> None:
    profile = committed(st.NATIVE_PROFILE)
    st.require_gpu(profile, "NVIDIA L4, 23034\n")
    for other in ("NVIDIA A100-SXM4-40GB, 40960", "Tesla T4, 15360", "NVIDIA L40S, 46068"):
        with pytest.raises(st.Refused, match="made for an L4: pick an L4"):
            st.require_gpu(profile, other)


def test_nothing_starts_that_would_pass_the_time_limit() -> None:
    st.require_time(100, 40, "it", lambda: 60)
    with pytest.raises(st.Refused, match="it would pass the time limit"):
        st.require_time(100, 41, "it", lambda: 60)


def test_a_machine_keeps_its_name(tmp_path: Path) -> None:
    first = st.machine_name(tmp_path / "a")
    assert st.machine_name(tmp_path / "a") == first
    assert st.machine_name(tmp_path / "b") != first


def test_the_stolen_time_is_the_eighth_field() -> None:
    assert st.cpu_ticks("cpu  10 0 5 80 1 0 1 3 7 7\ncpu0 1\n") == (3, 100)


def test_waiting_for_a_disk_is_no_work_of_a_processor() -> None:
    assert st.idle_ticks("cpu  10 0 5 70 11 0 1 3 7 7\ncpu0 1\n") == (81, 100)


# ---- the results directory ----


def test_a_value_is_read_back_and_a_broken_or_missing_file_is_none(tmp_path: Path) -> None:
    store = st.Store(tmp_path / "deep" / "er")
    store.save("pair1-native", {"a": 1})
    assert store.load("pair1-native") == {"a": 1}
    assert store.names("pair") == ["pair1-native"]
    (store.directory / "half.json").write_text('{"a":')
    (store.directory / "list.json").write_text("[]")
    assert store.load("half") is None and store.load("list") is None and store.load("no") is None


def test_results_go_to_the_drive_when_allowed_else_to_the_local_disk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused() -> Path:
        raise ValueError("mount failed")

    assert st.results_root(lambda: tmp_path / "drive", tmp_path) == (
        tmp_path / "drive/areneon-speed-test"
    )
    assert st.results_root(None, tmp_path) == tmp_path
    assert st.results_root(refused, tmp_path) == tmp_path
    assert "Drive is not available" in capsys.readouterr().out


def test_the_results_directory_names_the_commit_the_config_and_the_plan(tmp_path: Path) -> None:
    for path in (st.CONFIG, st.PLAN):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("{}")
    before = st.identity(tmp_path, "a" * 40)
    assert before.startswith("a" * 12 + "-")
    (tmp_path / st.PLAN).write_text('{"x":1}')
    assert st.identity(tmp_path, "a" * 40) != before


# ---- the pins and the installation ----


MODULE = "a" * 40


def pinned_ids(**changed: str) -> Callable[[Path, str], str]:
    config = committed(st.CONFIG)
    ids = {
        "HEAD": "c" * 40,
        "HEAD:crates": "7" * 40,
        f"{MODULE}:crates": "7" * 40,
        f"{MODULE}:vendor/ninjask": config["generation"]["backends"][0]["backend_commit"],
        "HEAD:vendor/ninjask": config["generation"]["backends"][0]["backend_commit"],
        "HEAD:vendor/pokemon-showdown": committed(
            f"fixtures/showdown/{config['format_id']}/engine-data.json"
        )["showdown_commit"],
        **changed,
    }
    return lambda _root, spec: ids[spec]


def test_the_committed_files_agree_with_the_pins() -> None:
    pins = st.check_pins(ROOT, "c" * 40, MODULE, pinned_ids())
    backend = committed(st.CONFIG)["generation"]["backends"][0]
    assert re.fullmatch(r"engine-data\S*\.json, schema version \d+", pins["engine_data"])
    assert (pins["ledger"], pins["ninjask"]) == (
        backend["admission_hash"],
        backend["backend_commit"],
    )


def test_the_config_names_the_native_engine_and_the_ledger_of_this_checkout() -> None:
    source = (ROOT / "packages/showdown-bridge/src/ninjask-pin.ts").read_text()
    pinned = re.search(r'PINNED_NINJASK_COMMIT = "([0-9a-f]{40})"', source)
    backend = committed(st.CONFIG)["generation"]["backends"][0]
    form = (
        ROOT
        / "config/backends"
        / native_ledger_name(committed(st.CONFIG)["format_id"], "battle-form")
    )
    header = json.loads(form.read_text().splitlines()[0])["header"]
    assert pinned is not None and backend["backend_commit"] == pinned[1]
    assert backend["admission_hash"] == header["admission_hash"]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("HEAD", "not the pinned commit"),
        ("HEAD:crates", "built from other sources"),
        (f"{MODULE}:vendor/ninjask", "built from other sources"),
        ("HEAD:vendor/ninjask", "another native engine commit"),
        ("HEAD:vendor/pokemon-showdown", "another Showdown commit"),
    ],
)
def test_a_wrong_pin_is_refused(spec: str, message: str) -> None:
    with pytest.raises(st.Refused, match=message):
        st.check_pins(ROOT, "c" * 40, MODULE, pinned_ids(**{spec: "d" * 40}))


def test_a_git_id_is_read_from_the_checkout_and_another_commits_trees_are_fetched(
    tmp_path: Path,
) -> None:
    assert base.HEX40.fullmatch(st.git_id(ROOT, "HEAD:config"))
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(origin)]
    base.shell(["git", "init", "-q", str(origin)])
    base.shell([*git, "config", "uploadpack.allowFilter", "true"])
    base.shell([*git, "config", "uploadpack.allowAnySHA1InWant", "true"])
    for text in ("one", "two"):
        (origin / "crates").mkdir(exist_ok=True)
        (origin / "crates/a").write_text(text)
        base.shell([*git, "add", "crates/a"])
        base.shell([*git, "commit", "-q", "--no-verify", "-m", text])
    first, last = (st.git_id(origin, spec) for spec in ("HEAD~1", "HEAD"))
    base.shell(["git", "clone", "-q", "--depth=1", f"file://{origin}", str(clone)])
    with pytest.raises(st.Refused):
        st.git_id(clone, f"{first}:crates")
    st.fetch_commit(clone, first)
    assert st.git_id(clone, f"{first}:crates") == st.git_id(origin, f"{first}:crates")
    assert st.git_id(clone, "HEAD") == last


def seat_record(tmp: Path) -> Path:
    """A stand-in for the seat's admission record: only its backend commit is read here."""
    path = tmp / "seat-record-stand-in.json"
    path.write_text(json.dumps({"record": {"backend": {"backend_commit": "e" * 40}}}))
    return path


def test_the_seat_record_is_held_to_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b'{"record":{}}'
    asked: list[str] = []

    def opener(url: str) -> io.BytesIO:
        asked.append(url)
        return io.BytesIO(data)

    with pytest.raises(st.Refused, match="pinned SHA-256"):
        st.fetch_seat_record(tmp_path, "o/r", opener)
    monkeypatch.setattr(st, "SEAT_SHA256", hashlib.sha256(data).hexdigest())
    path = st.fetch_seat_record(tmp_path, "o/r", opener)
    assert path.read_bytes() == data
    assert asked[-1] == (f"https://github.com/o/r/releases/download/{st.SEAT_TAG}/seat-record.json")


def test_the_seat_configuration_carries_the_pins_and_the_plans_shadow(tmp_path: Path) -> None:
    pins = st.check_pins(ROOT, "c" * 40, MODULE, pinned_ids())
    seat = st.seat_config(ROOT, seat_record(tmp_path), committed(st.PLAN), pins)
    assert seat["backend_commit"] == "e" * 40
    assert (seat["probe_commit"], seat["showdown_commit"]) == (pins["ninjask"], pins["showdown"])
    assert (seat["shadow_rate_ppm"], seat["shadow_seed"]) == (100000, "1")
    for key in ("mechanics", "ledger", "form_table"):
        assert Path(seat[key]).is_file(), key
    for key in ("pinned", "legality"):
        assert Path(seat[key]["args"][0]).is_file(), key
    step = st.seat_step(ROOT, seat, Path("/node/bin"))
    assert step.argv[2] == "verify"
    assert step.argv[step.argv.index("--record") + 1] == seat["admission"]
    assert step.argv[step.argv.index("--forms") + 1] == seat["form_table"]
    assert (ROOT / step.argv[1]).is_file()


def test_the_installation_runs_once_and_its_second_call_reuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".tmp").mkdir()
    names: list[str] = []
    monkeypatch.setattr(base, "install_node", lambda *_a: Path("/node/bin"))
    monkeypatch.setattr(base, "runtime_requirements", lambda _root: ["r==1"])
    monkeypatch.setattr(base, "torch_requirement", lambda _root: "torch==2")
    monkeypatch.setattr(base, "ledger_form", lambda _root, _hash: Path("/form.jsonl"))
    monkeypatch.setattr(base, "fetch_dataset", lambda *_a: names.append("dataset"))
    monkeypatch.setattr(st, "fetch_seat_record", lambda _root, _repo: seat_record(tmp_path))
    monkeypatch.setattr(st, "read_json", lambda path: json.loads(_text(path)))
    monkeypatch.setattr(base, "format_id", lambda _root: "fmt")
    pins = {"showdown": "a" * 40, "ninjask": "b" * 40, "ledger": "9" * 64, "module": MODULE}

    def run(step: base.Step) -> str:
        names.append(step.name)
        if step.name.startswith("the native module"):
            assert MODULE in step.argv
        return ""

    def install() -> st.Installed:
        return st.install(tmp_path, repo="o/r", index="cpu", pins=pins, run_step=run)

    first = install()
    assert first.node_bin == Path("/node/bin") and first.seat.is_file()
    assert names[-2:] == ["dataset", "the seat's admission record"]
    count = len(names)
    assert install() == first and len(names) == count
    assert "already installed" in capsys.readouterr().out

    # stopped half way: what the first try left is taken away before the second one begins
    (tmp_path / ".tmp/speed-test-installed.json").unlink()
    (tmp_path / ".tmp/gpu-venv").mkdir()
    (tmp_path / ".tmp/other").mkdir()
    assert install() == first and len(names) == 2 * count
    assert not (tmp_path / ".tmp/gpu-venv").exists() and (tmp_path / ".tmp/other").exists()
    assert "stopped half way" in capsys.readouterr().out


def test_a_checkout_with_its_own_installation_is_refused_and_left_alone(tmp_path: Path) -> None:
    (tmp_path / ".tmp/datasets").mkdir(parents=True)
    with pytest.raises(st.Refused, match=r"already holds \.tmp/datasets"):
        st.install(tmp_path, repo="o/r", index="cpu", pins={})
    assert (tmp_path / ".tmp/datasets").is_dir()


def test_the_sheet_source_of_the_checkout_replaces_the_placeholder() -> None:
    asked: list[Any] = []

    def run(argv: list[str], **where: Any) -> str:
        asked.append((argv, where))
        return '{"feature_set":"opponent-sheet/1","feature_set_hash":"5"}'

    config = committed(st.CONFIG)
    found = st.with_sheet_source(ROOT, config, Path("/node/bin"), run)
    option = found["model"]["encoder"]["options"]["opponent_sheet"]
    assert option["feature_set_hash"] == "5" and config == committed(st.CONFIG)
    others = {"candidate_matchup", "recent_history", "history_facts"}
    assert found["model"]["encoder"]["options"].keys() == {"opponent_sheet", *others}
    [(argv, where)] = asked
    assert (ROOT / argv[1]).is_file() and where["env"]["PATH"].startswith("/node/bin:")


def _text(path: Path) -> str:
    """A file of the temporary checkout, or the repository's own plan."""
    return (path if path.is_file() else ROOT / st.PLAN).read_text()


# ---- the smoke and the stages ----


def test_the_smoke_plays_a_handful_of_games_and_only_without_a_gpu_a_tiny_network() -> None:
    config = committed(st.CONFIG)
    gpu, cpu = st.smoke_config(config, cpu=False), st.smoke_config(config, cpu=True)
    assert gpu["generation"]["games"] == 64
    assert [b["games"] for b in gpu["generation"]["baseline_games"]] == [16, 16]
    assert gpu["model"] == config["model"] and gpu["learner"]["device"] == "cuda"
    assert cpu["learner"]["device"] == "cpu" and cpu["model"]["d_model"] == 32
    assert gpu["seeds"]["run_key"] != config["seeds"]["run_key"]
    assert cpu["model"]["encoder"] == config["model"]["encoder"], "the smoke reads the same inputs"
    assert config == committed(st.CONFIG), "the config given is not changed"
    plan = st.smoke_plan(committed(st.PLAN))
    assert plan.keys() == committed(st.PLAN).keys() and plan["repeats"] == 1
    assert plan["min_native_games_per_generation"] <= 64


STAGE_CONFIG = {"sheet_regimes": {"open_format": "openfmt"}}


def stage(tmp: Path, *, cpu: bool = False, plan: dict[str, Any] | None = None) -> st.Stage:
    installed = st.Installed(Path("/node/bin"), tmp / "ledger.jsonl", tmp / "seat.json")
    (tmp / "config/regulation").mkdir(parents=True, exist_ok=True)
    for path in (base.ACTIVE_REGULATION, *PROFILES):
        (tmp / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp / path).write_text((ROOT / path).read_text())
    return st.make_stage(
        tmp,
        "full",
        STAGE_CONFIG,
        plan or committed(st.PLAN),
        installed,
        cpu=cpu,
        run=lambda argv, **_where: " ".join(argv),
    )


def test_a_stage_has_its_own_files_and_the_plans_audit_and_slots(tmp_path: Path) -> None:
    made = stage(tmp_path)
    assert json.loads(made.ctx.config.read_text()) == STAGE_CONFIG
    assert json.loads(made.ctx.plan.read_text()) == made.plan
    assert made.ctx.env["ARENEON_NATIVE_AUDIT"] == "sampled:13"
    service = json.loads(made.ctx.env["ARENEON_WAVE_SERVICE_COMMAND"])
    assert "--run-dir" not in service, "the play adds the run directory"
    assert service[service.index("--slots") + 1] == str(made.plan["service_slots"])
    assert "--device" not in service
    assert service[service.index("--open-dex") + 1].endswith("/data/format/openfmt.json")
    assert service[service.index("--sheet-config") + 1].startswith(str(made.ctx.run_dir.parent))


def test_the_checkpoint_step_is_sized_to_the_machine(tmp_path: Path) -> None:
    def value(flag: str, *, cpu: bool = False) -> str | None:
        argv = st.checkpoint_step(stage(tmp_path, cpu=cpu)).argv
        return argv[argv.index(flag) + 1] if flag in argv else None

    assert value("--load-processes") == value("--load-processes", cpu=True) == "auto"
    # held to the settings file by the loop, except on a machine with no GPU
    assert str(value("--native-profile")).endswith(st.NATIVE_PROFILE)
    assert value("--native-workers") is None
    assert value("--native-profile", cpu=True) is None
    assert value("--native-workers", cpu=True) == "3"
    assert value("--native-threads", cpu=True) == "2"
    assert value("--learner-resident-mb") == "4096"
    assert value("--learner-resident-mb", cpu=True) is None
    step = st.checkpoint_step(stage(tmp_path))
    assert "--native-wave" in step.argv
    assert "ARENEON_WAVE_SERVICE_COMMAND" in step.env, "the loop plays on the runs' own service"
    assert step.argv[step.argv.index("--generations") + 1] == "2"


def test_the_two_checks_of_a_generation_run_at_once_only_when_asked(tmp_path: Path) -> None:
    assert "--parallel-checks" not in st.checkpoint_step(stage(tmp_path)).argv
    for cpu in (False, True):
        asked = replace(stage(tmp_path, cpu=cpu), parallel_checks=True)
        assert st.checkpoint_step(asked).argv.count("--parallel-checks") == 1


def test_the_checks_of_a_generation_are_divided_only_when_asked(tmp_path: Path) -> None:
    assert "--check-processes" not in st.checkpoint_step(stage(tmp_path)).argv
    argv = st.checkpoint_step(replace(stage(tmp_path), check_processes=3)).argv
    assert argv[argv.index("--check-processes") + 1] == "3"


def test_the_training_loop_is_never_started_as_an_unaudited_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unaudited = base.Step("loop", ("python", "--unaudited-experiment", "--node", "node"), "/r", {})
    monkeypatch.setattr(base, "lineage_step", lambda *_a: unaudited)
    argv = st.checkpoint_step(stage(tmp_path)).argv
    assert argv[:4] == ("python", "--node", "node", "--native-wave")
    assert "--unaudited-experiment" not in argv


def test_the_learners_seconds_come_from_the_loops_metrics(tmp_path: Path) -> None:
    (tmp_path / "metrics").mkdir()
    zero = {"generation": 0, "device": "cuda", "counts": {"games": 0}, "phase_ms": {}}
    one = {
        "generation": 1,
        "device": "cuda",
        "counts": {"decisions": 50, "games": 9, "optimiser_steps": 4},
        "phase_ms": {"train": 76115, "load": 2000, "play": 9000},
    }
    (tmp_path / "metrics/g000000.json").write_text(json.dumps(zero))
    (tmp_path / "metrics/g000001.json").write_text(json.dumps(one))
    sheets = {"decisions": 50, "recomputed": 50, "ms": 900}
    cost = {"blocks": 50, "total_ms": 1900}
    two = {
        **one,
        "generation": 2,
        "sheet_blocks": sheets,
        "sheet_cost": cost,
        "learner_passes": {"battle": {"store": "held"}},
        "early_load": {"episodes": 9, "used": 8},
        "learner_shared_parts": True,
        "peak_accelerator_memory_bytes": 5,
        "peak_accelerator_reserved_bytes": 6,
        "device_memory_at_end": {"in_use": 7, "total": 8},
        "tensor_audit": {"mode": "full", "checked": 50, "ms": 150},
    }
    (tmp_path / "metrics/g000002.json").write_text(json.dumps(two))
    (tmp_path / "native").mkdir()
    (tmp_path / "native/g000001.json").write_text('{"rescore": null}')
    (tmp_path / "native/g000002.json").write_text('{"rescore": {"sampled": 256, "differing": 1}}')
    os.utime(tmp_path / "metrics/g000001.json", (1000, 1000))
    os.utime(tmp_path / "metrics/g000002.json", (1100, 1100))
    [facts, second] = st.learner_facts(tmp_path)["generations"]
    assert facts["audit"] is None and second["audit"]["checked"] == 50
    assert facts["passes"] is None and second["passes"] == {"battle": {"store": "held"}}
    assert facts["early_load"] is None and second["early_load"]["used"] == 8
    assert (facts["shared_parts"], second["shared_parts"]) == (False, True)
    assert second["memory"] == {
        "peak_accelerator_memory_bytes": 5,
        "peak_accelerator_reserved_bytes": 6,
        "device_memory_at_end": {"in_use": 7, "total": 8},
    }
    assert facts["sheet_blocks"] is None and second["sheet_blocks"] == sheets
    assert facts["sheet_cost"] is None and second["sheet_cost"] == cost
    assert facts["rescore"] is None and second["rescore"] == {"sampled": 256, "differing": 1}
    assert (second["seconds"]["wall"], second["seconds"]["waiting"]) == (100.0, 12.9)
    assert facts["seconds"] == {"load": 2.0, "play": 9.0, "train": 76.1}
    assert facts["optimiser_steps"] == 4


# ---- one run ----


def generation(**changed: int) -> dict[str, int]:
    row = (2304, 2304, 56000, 100000, 200000, 116, 0, 13, 2900, 38000)
    return {**dict(zip(FIELDS, row, strict=True)), **changed}


def native(**changed: int) -> dict[str, Any]:
    rows = [generation(audit_ms=3000, audit_sheet_ms=8000), generation(**changed)]
    return {"arm": st.NATIVE, "setting": 2, "generations": rows}


def showdown(cpu_ms: int = 1000000) -> dict[str, Any]:
    counts = dict.fromkeys(FIELDS[5:], 0)
    row = generation(native_games=0, cpu_ms=cpu_ms, **counts)
    return {"arm": st.SHOWDOWN, "setting": 4, "generations": [row, row]}


def test_a_good_run_of_either_arm_has_no_problem() -> None:
    plan = committed(st.PLAN)
    assert st.run_problems(plan, native()) == []
    assert st.run_problems(plan, showdown()) == []


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"native_games": 511}, "generation 2: fewer native games"),
        ({"shadow_games": 115}, "shadow checked too few"),
        ({"shadow_diffs": 1}, "shadow found a difference"),
        ({"audit_stride": 0}, "audit mode"),
        ({"audit_checked": 1023}, "too few decisions were audited"),
        ({"cpu_ms": 0}, "no games, decisions, CPU or wall time"),
    ],
)
def test_a_native_run_that_breaks_a_rule_is_named(changed: dict[str, int], message: str) -> None:
    [problem] = st.run_problems(committed(st.PLAN), native(**changed))
    assert message in problem


def test_a_short_or_small_run_is_a_problem() -> None:
    plan = committed(st.PLAN)
    short = {"arm": st.SHOWDOWN, "generations": showdown()["generations"][:1]}
    assert st.run_problems(plan, short) == ["1 generations are not the plan's"]
    small = {**plan, "min_decisions": 10**9}
    assert "below the plan's games or decisions" in st.run_problems(small, showdown())[0]


def test_the_routed_share_is_the_games_showdown_played() -> None:
    assert st.routed_share(native()) == 0
    assert st.routed_share(native(native_games=2304 - 69)) == Fraction(69, 4608)
    assert st.routed_share({"generations": []}) == 0


def test_only_processes_that_name_the_checkout_are_ended(tmp_path: Path) -> None:
    lines = {
        "10": b"node\0/work/areneon/packages/x.ts\0",
        "11": b"node\0/work/areneon-other/x.ts\0",
        "12": b"/work/areneon/.venv/bin/python\0",
        str(os.getpid()): b"python\0/work/areneon/x\0",
        "self": b"/work/areneon/x",
    }
    for pid, line in lines.items():
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "cmdline").write_bytes(line)
    (tmp_path / "13").mkdir()  # ended between the listing and the read
    killed: list[tuple[int, int]] = []
    count = st.stop_leftovers(
        Path("/work/areneon"), tmp_path, lambda pid, sig: killed.append((pid, sig))
    )
    assert count == 2 and sorted(killed) == [(10, signal.SIGKILL), (12, signal.SIGKILL)]


LAUNCHER = """
import json, os, pathlib, sys
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
work = pathlib.Path(args["--work-dir"])
work.mkdir(parents=True, exist_ok=True)
with (work / "phases.jsonl").open("w") as log:
    for phase in ("wave", "generation") * 2:
        log.write(json.dumps({"cpu_ms": 1, "phase": phase, "process": "play", "wall_ms": 2000}) + "\\n")
out = pathlib.Path(args["--out"]) / args["--run-id"]
out.mkdir(parents=True, exist_ok=True)
for name, opened in (("g9", 3), ("g10", 4)):
    play = pathlib.Path(args["--work-dir"]) / "play" / name
    play.mkdir(parents=True)
    seen = {"attempt": 1, "decisions": opened * 1000, "sampled": 10, "max_prior_diff_ppm": 7, "note": "a word"}
    count = {"wave": {"host_stats": {"replays": opened * 100}}, "rescore": seen}
    (play.parent / f"summary-{name}.json").write_text(json.dumps(count))
    (play / "league-run.json").write_text(json.dumps({"regimes": {"open": opened, "closed": 9}}))
print("regimes", os.environ["ARENEON_NATIVE_REGIMES"])
print("launched", args["--arm"], args["--setting"], *sys.argv[-4:])
(out / "native-profile.json").write_text('{"name": "p"}')
mode = sys.argv[1]
if mode == "void":
    (out / "generation-void.json").write_text(json.dumps({"reason": "a rule"}))
elif mode != "silent":
    (out / "generation-run.json").write_text(mode)
sys.exit(3 if mode in ("void", "silent") else 0)
"""


def launch(
    tmp: Path, mode: str, *, held: bool = True, arm: str = st.NATIVE, **extra: Any
) -> dict[str, Any]:
    tmp.mkdir(exist_ok=True)
    script = tmp / "launcher.py"
    script.write_text(LAUNCHER)
    made = stage(tmp)
    ctx = replace(made.ctx, launcher=(sys.executable, str(script), mode))
    done = st.run_arm(st.Stage(ctx, made.plan, held), 1, arm, **extra)
    assert not list((ctx.out / "work").iterdir()), "the run's games are deleted"
    return done


def test_a_launcher_call_gives_its_record_and_the_stolen_time(tmp_path: Path) -> None:
    done = launch(tmp_path, json.dumps(native()))
    assert done["record"] == native() and "void" not in done
    assert 0 <= done["steal_permille"] <= 1000
    assert done["sheets"] == [{"open": 3, "closed": 9}, {"open": 4, "closed": 9}]
    assert done["policy_requests"] == [300, 400]
    seen = {"attempt": 1, "sampled": 10, "max_prior_diff_ppm": 7}
    assert done["rescore"] == [{**seen, "decisions": n} for n in (3000, 4000)]
    assert [list(g) for g in done["phases"]] == [["wave", "generation"]] * 2
    assert done["phases"][1]["wave"]["seconds"] == 2.0 and done["bad_phase_lines"] == 0


def failed_summary(directory: Path, **change: Any) -> Path:
    """What the play script leaves of a generation whose first attempt failed the audit."""
    path = directory / "summary-g4.json"
    first = {"attempt": 1, "canary_failed": True, "classes": [{"game": "a-game"}]}
    second = {"attempt": 2, "canary_failed": False, "classes": []}
    summary = {
        "attempts": [
            first | {"decision": {"kind": "rerun", "attempt": 2}},
            second | {"decision": {"kind": "commit"}},
        ],
        "events": [
            {"kind": "mode", "cause": "canary_failure", "backend_mode": "showdown"},
            {"kind": "taint", "cause": "ledger_revoked"},
        ],
        "shadow": [{"attempt": 2, "differences": [{"battle_id": "a-game"}]}],
        "host_failures": [{"attempt": 1, "message": "words of the host"}],
    }
    path.write_text(json.dumps(summary | change))
    return path


def test_a_failed_attempt_is_told_by_its_rule_and_never_by_a_game(tmp_path: Path) -> None:
    seen = st.attempts_seen(failed_summary(tmp_path))
    clean = {"host_failed": False, "shadow_differences": 0}
    assert seen == {
        "generation": "g4",
        "aborted": False,
        "attempts": [
            {"attempt": 1, "then": "rerun", "canary_failed": True, **clean},
            {"attempt": 2, "then": "commit", "canary_failed": False, **clean}
            | {"shadow_differences": 1},
        ],
        "left_native": ["canary_failure"],
    }
    assert "a-game" not in json.dumps(seen) and "words" not in json.dumps(seen)
    assert st.attempts_seen(failed_summary(tmp_path, aborted=True))["aborted"] is True
    wrong: list[dict[str, Any]] = [{"attempts": [1]}, {"events": [{}]}, {"shadow": 3}]
    for broken in wrong:
        assert "unreadable" in st.attempts_seen(failed_summary(tmp_path, **broken))
    (tmp_path / "summary-g4.json").write_text("half a li")
    found = st.attempts_seen(tmp_path / "summary-g4.json")
    assert found == {"generation": "g4", "unreadable": "JSONDecodeError"}


def test_a_smoke_with_no_gpu_is_not_held_to_the_settings_file(tmp_path: Path) -> None:
    made = stage(tmp_path, cpu=True)
    command = json.loads(made.ctx.env["ARENEON_WAVE_SERVICE_COMMAND"])
    assert command[command.index("--rows") + 1] == "1" and not made.held
    with pytest.raises(ServiceCommandError, match="--device"):
        profiled_flags(command)
    free = launch(tmp_path / "d", "silent", held=False)
    assert "--native-profile" not in free["tail"] and "launched native-wave 2" in free["tail"]


def test_a_launcher_call_can_have_another_setting_and_name(tmp_path: Path) -> None:
    six = launch(tmp_path / "six", "silent", arm=st.SHOWDOWN, processes=6)
    assert "launched showdown 6" in six["tail"]
    done = launch(tmp_path, "silent", profile=st.MORE_THREADS_PROFILE, name="extra")
    assert "launched native-wave 6 --native-profile" in done["tail"]
    assert st.MORE_THREADS_PROFILE in done["tail"]


def test_the_native_arm_is_played_with_both_sheet_regimes_apart_or_together(tmp_path: Path) -> None:
    apart = launch(tmp_path / "a", "silent")
    assert apart["arm"] == st.NATIVE and "regimes apart" in apart["tail"]
    together = launch(tmp_path / "t", "silent", arm=st.TOGETHER)
    assert together["arm"] == st.TOGETHER
    assert "regimes together" in together["tail"] and "launched native-wave 2" in together["tail"]


def test_a_failed_launcher_call_or_a_broken_rule_is_void(tmp_path: Path) -> None:
    void = launch(tmp_path / "a", "void")
    assert void["void"] == "a rule" and void["profile"] == {"name": "p"}
    none = {"aborted": False, "attempts": [], "left_native": []}
    assert void["attempts"] == [{"generation": "g9", **none}, {"generation": "g10", **none}]
    assert re.search(
        rf"launched native-wave 2 --native-profile \S+{st.NATIVE_PROFILE} --skip-generations 2",
        void["tail"],
    )
    assert launch(tmp_path / "b", "silent")["void"] == "the launcher left no record"
    broken = launch(tmp_path / "c", json.dumps(native(shadow_diffs=1)))
    assert "found a difference" in broken["void"] and "record" in broken


# ---- the pairs ----


class Player:
    """Stands in for `run_arm`: hands out the given results per run, else a good record, and moves a clock."""

    def __init__(
        self, scripted: dict[str, list[dict[str, Any]]] | None = None, *, seconds: float = 100
    ) -> None:
        self.scripted = scripted or {}
        self.seconds = seconds
        self.played: list[str] = []
        self.now = 0.0

    def __call__(self, _stage: st.Stage, pair: int, arm: str) -> dict[str, Any]:
        run_id = st.run_name(pair, arm)
        self.played.append(run_id)
        self.now += self.seconds
        waiting = self.scripted.get(run_id)
        if waiting:
            return {"arm": arm, "steal_permille": 0, "sheets": [], **waiting.pop(0)}
        body = showdown() if arm == st.SHOWDOWN else native()
        return {"arm": arm, "steal_permille": 2, "sheets": [], "record": body}

    def play(
        self, made: st.Stage, store: st.Store, host: str, deadline: float = math.inf, **only: Any
    ) -> None:
        only |= {"deadline": deadline, "clock": lambda: self.now}
        st.play_pairs(made, store, host, run=self, **only)


ALL_RUNS = [
    "pair1-native",
    "pair1-showdown",
    "pair1-native-together",
    "pair2-native-together",
    "pair2-showdown",
    "pair2-native",
    "pair3-native",
    "pair3-showdown",
    "pair3-native-together",
]


def test_the_arms_alternate_and_a_rerun_plays_nothing_again(tmp_path: Path) -> None:
    store, player = st.Store(tmp_path / "s"), Player()
    made = stage(tmp_path)
    player.play(made, store, "h1")
    assert player.played == ALL_RUNS
    assert st.is_complete(store, made.plan)
    player.play(made, store, "h2")
    assert player.played == ALL_RUNS, "finished pairs are kept, on another machine too"


def test_every_pair_starts_at_generations_no_other_pair_plays() -> None:
    plan = committed(st.PLAN)
    length = sum(plan["generations"].values())
    played = [
        st.skipped_generations(plan, pair) + index
        for pair in range(1, plan["repeats"] + 1)
        for index in range(length)
    ]
    assert len(set(played)) == len(played) == plan["repeats"] * length


def test_an_interrupted_pair_goes_on_here_and_starts_again_on_another_machine(
    tmp_path: Path,
) -> None:
    class Stopped(Exception):
        pass

    class StopsAfter(Player):
        def __call__(self, made: st.Stage, pair: int, arm: str) -> dict[str, Any]:
            if len(self.played) == 4:
                raise Stopped
            return super().__call__(made, pair, arm)

    made = stage(tmp_path)
    for host, expected in (("h1", ALL_RUNS[4:]), ("h2", ALL_RUNS[3:])):
        store = st.Store(tmp_path / host)
        with pytest.raises(Stopped):
            StopsAfter().play(made, store, "h1")
        assert not st.is_complete(store, made.plan)
        later = Player()
        later.play(made, store, host)
        assert later.played == expected
        hosts = [p["host"] for p in st.pairs_of(store, made.plan)]
        assert hosts == ["h1", host, host]


def test_two_runs_of_two_machines_are_never_a_pair(tmp_path: Path) -> None:
    store = st.Store(tmp_path)
    store.save("pair1-native", {"arm": st.NATIVE, "host": "h1", "record": native()})
    store.save("pair1-showdown", {"arm": st.SHOWDOWN, "host": "h2", "record": showdown()})
    assert st.finished_pair(store, 1) is None
    assert st.arms_to_run(store, 1, "h2") == [st.NATIVE]


def test_a_pair_that_would_pass_the_time_limit_is_left_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # each run takes 100 seconds; the first pair is let in on the reserve, the later ones on the first one's time
    store, player = st.Store(tmp_path / "s"), Player()
    player.now = st.PAIR_SECONDS
    player.play(stage(tmp_path), store, "h", deadline=2 * st.PAIR_SECONDS)
    assert player.played == ALL_RUNS
    slow = Player(seconds=st.PAIR_SECONDS / 2)
    slow.play(stage(tmp_path), st.Store(tmp_path / "slow"), "h", deadline=3.5 * st.PAIR_SECONDS)
    assert slow.played == ALL_RUNS[:6]
    assert "pair 3 is left out" in capsys.readouterr().out
    late = Player()
    late.play(stage(tmp_path), st.Store(tmp_path / "late"), "h", deadline=st.PAIR_SECONDS - 1)
    assert late.played == [], "not even the first pair starts when it may not finish"


def test_one_pair_can_be_played_on_its_own(tmp_path: Path) -> None:
    store, player = st.Store(tmp_path / "s"), Player()
    player.play(stage(tmp_path), store, "h", pairs=[1])
    assert player.played == ALL_RUNS[:3]


def test_the_result_so_far_can_be_shown_after_each_pair_that_was_played(tmp_path: Path) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    shown: list[tuple[int, int]] = []

    def after(pair: int) -> None:
        shown.append((pair, st.summarise(store, made.plan, "c")["ratio"]["warm"]["pairs"]))

    Player().play(made, store, "h", after=after)
    assert shown == [(1, 1), (2, 2), (3, 3)]
    Player().play(made, store, "h", after=after)
    assert len(shown) == 3, "nothing was played"


def test_the_run_with_both_regimes_never_costs_a_pair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name, made = "pair1-native-together", stage(tmp_path)
    spoils: list[dict[str, Any]] = [{"void": "noise", "tail": "log"}]
    spoils.append({"record": native(native_games=2304 - 47)})
    for number, spoiled in enumerate(spoils):
        store = st.Store(tmp_path / str(number))
        Player({name: [spoiled]}).play(made, store, "h")
        result = st.summarise(store, made.plan, "c")
        assert result["ratio"]["warm"]["pairs"] == 3 and st.is_complete(store, made.plan)
        assert len([run for run in result["runs"] if run["arm"] == st.TOGETHER]) == 2
        assert list(result["void"]) == [f"void-{name}-h"]
        elsewhere = Player()
        elsewhere.play(made, store, "other")
        assert elsewhere.played == [], "its pair is another machine's"
        again, shown = Player(), list[int]()
        again.play(made, store, "h", after=shown.append)
        assert again.played == [name] and shown == [1], "made good on the same machine"
    # the pair's native run took 400 seconds, by its record
    store, player = st.Store(tmp_path / "late"), Player()
    player.now = st.PAIR_SECONDS
    player.play(made, store, "h", pairs=[1], deadline=2 * st.PAIR_SECONDS)
    assert player.played == ALL_RUNS[:3]
    tight = Player(seconds=st.PAIR_SECONDS / 2)
    tight.play(made, st.Store(tmp_path / "tight"), "h", pairs=[1], deadline=st.PAIR_SECONDS + 399)
    assert tight.played == ALL_RUNS[:2]
    assert f"{name} is left out" in capsys.readouterr().out


def test_a_second_attempt_starts_only_when_it_can_finish(tmp_path: Path) -> None:
    player = Player({"pair1-native": [{"void": "x"}]}, seconds=st.PAIR_SECONDS)
    with pytest.raises(st.Refused, match="a second attempt at pair1-native would pass"):
        player.play(stage(tmp_path), st.Store(tmp_path), "h", deadline=1.4 * st.PAIR_SECONDS)
    assert player.played == ["pair1-native"]


def test_a_void_run_is_played_once_more_and_kept_as_void(tmp_path: Path) -> None:
    store = st.Store(tmp_path / "s")
    player = Player({"pair1-native": [{"void": "noise", "tail": "log"}]})
    player.play(stage(tmp_path), store, "h")
    assert player.played[:2] == ["pair1-native", "pair1-native"]
    assert st.summarise(store, committed(st.PLAN), "c")["void"] == {
        "void-pair1-native-1-h": "noise"
    }
    twice = Player({"pair1-native": [{"void": "x"}, {"void": "y"}]})
    with pytest.raises(st.Refused, match="void 2 times"):
        twice.play(stage(tmp_path), st.Store(tmp_path / "t"), "h")


def test_more_than_one_percent_of_routed_games_stops_the_test_at_once(tmp_path: Path) -> None:
    routed = {"record": native(native_games=2304 - 47), "void": "whatever else is wrong"}
    player = Player({"pair1-native": [routed]})
    with pytest.raises(st.Refused, match=r"1\.0% of the native arm's games were routed"):
        player.play(stage(tmp_path), st.Store(tmp_path / "s"), "h")
    assert player.played == ["pair1-native"]


class Extra:
    """Stands in for `run_arm` in an extra run."""

    def __init__(self, **done: Any) -> None:
        self.done = {"arm": st.NATIVE, "steal_permille": 0, "sheets": [], **done}
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, _stage: st.Stage, pair: int, arm: str, **extra: Any) -> dict[str, Any]:
        self.calls.append((pair, arm, extra))
        return self.done


def test_an_extra_run_plays_the_first_pairs_games_with_another_setting_once(tmp_path: Path) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    extra = Extra(record={**native(cpu_ms=50000), "setting": 6}, rescore=[{"sampled": 9}])
    st.play_extra(made, store, "h", st.THREADS_RUN, run=extra)
    assert extra.calls == [], "there is no pair to compare it with"
    assert st.thread_figures(store) is None
    Player().play(made, store, "h")
    # the first pair's native run took 400 seconds
    late: dict[str, Any] = {"deadline": 399, "clock": lambda: 0}
    st.play_extra(made, store, "h", st.THREADS_RUN, run=extra, **late)
    st.play_extra(made, store, "other", st.THREADS_RUN, run=extra)
    assert extra.calls == []
    void = Extra(void="noise")
    st.play_extra(made, store, "h", st.THREADS_RUN, run=void)
    assert len(void.calls) == 1 and store.load(st.THREADS_RUN) is None
    for _ in range(2):
        st.play_extra(made, store, "h", st.THREADS_RUN, run=extra)
    asked = {"profile": st.MORE_THREADS_PROFILE, "name": st.THREADS_RUN}
    assert extra.calls == [(1, st.NATIVE, asked)]
    result = st.summarise(store, made.plan, "c")
    assert result["more_threads_rescore"] == [{"sampled": 9}]
    figures = result["native_threads"]
    assert figures["6"]["decisions_per_core_hour"] == 2 * figures["2"]["decisions_per_core_hour"]


def faster_showdown(wall_ms: int) -> dict[str, Any]:
    body = showdown(1200000)
    rows = [{**g, "wall_ms": wall_ms} for g in body["generations"]]
    return {**body, "setting": 6, "generations": rows}


def test_the_clock_compares_the_faster_setting_of_each_arm(tmp_path: Path) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    assert st.clock_figures(store, made.plan) is None
    Player().play(made, store, "h")
    pairs_only = st.summarise(store, made.plan, "c")
    assert pairs_only["clock"]["best_native_over_best_showdown"] == 1.0
    text = st.headline(pairs_only)
    assert "with 2 threads is as fast on the clock as Showdown with 4 processes" in text
    assert "not timed with 6 processes" in text and "not timed with more threads" in text
    more = Extra(record=faster_showdown(100000))
    st.play_extra(made, store, "h", st.PROCESSES_RUN, run=more)
    assert more.calls == [(1, st.SHOWDOWN, {"processes": 6, "name": st.PROCESSES_RUN})]
    six_threads = {**native(), "setting": 6}
    six_threads["generations"] = [{**g, "wall_ms": 160000} for g in six_threads["generations"]]
    st.play_extra(made, store, "h", st.THREADS_RUN, run=Extra(record=six_threads))
    clock = st.summarise(store, made.plan, "c")["clock"]
    assert (clock["best_native_setting"], clock["best_showdown_setting"]) == (6, 6)
    assert clock["best_native_over_best_showdown"] == 0.62
    assert [row["runs"] for row in clock["native"] + clock["showdown"]] == [3, 1, 3, 1]
    lines = st.clock_lines(clock)
    once = "(one run, on the first pair's games)"
    assert [line.endswith(once) for line in lines[1:5]] == [False, True, False, True]
    assert "native, 2 threads: 41,472 games per hour, 0.5 cores busy" in lines[1]
    assert "Showdown, 6 processes: 82,944 games per hour, 12.0 cores busy" in lines[4]
    assert "with 6 threads is SLOWER on the clock: 0.62 times Showdown with 6" in lines[5]
    assert len(lines) == 6


def test_a_missing_showdown_setting_is_said_to_flatter_only_a_faster_native_arm(
    tmp_path: Path,
) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    Player().play(made, store, "h")
    clock = st.clock_figures(store, made.plan)
    assert clock is not None
    faster = "\n".join(st.clock_lines({**clock, "best_native_over_best_showdown": 1.4}))
    slower = "\n".join(st.clock_lines({**clock, "best_native_over_best_showdown": 0.7}))
    assert "FASTER on the clock: 1.4 times" in faster and "flatters the native arm" in faster
    assert "SLOWER" in slower and "it would be faster still" in slower
    assert "flatters" not in slower


def test_the_audits_cost_is_stated_from_the_full_generations_only() -> None:
    full = {"audit": {"mode": "full", "checked": 100, "ms": 300}}
    sampled = {"audit": {"mode": "sampled", "checked": 10, "ms": 9000}}
    note = st.audit_note({"h": {"generations": [full, sampled, {"audit": None}]}, "i": None})
    assert note is not None and "3.0 ms for each decision checked," in note
    assert "added up over the writers" in note
    assert st.audit_note({"h": {"generations": [sampled]}}) is None


def test_the_result_says_how_large_its_generations_were() -> None:
    note = st.size_note(committed(st.CONFIG))
    assert "768 games" in note and "higher or lower" in note


def test_the_result_says_what_the_network_reads_and_what_is_left_out() -> None:
    facts = st.input_facts(committed(st.CONFIG))
    names = ["candidate_matchup", "history_facts", "opponent_sheet", "recent_history"]
    assert facts["encoder_options"] == names
    text = " ".join(facts["notes"])
    assert "not included" in text and "slower" in text and "same in both arms" in text
    every: dict[str, Any] = {"model": {"encoder": {"options": {"candidate_features": {}}}}}
    assert len(st.input_facts(every)["notes"]) == 1
    assert st.input_facts({"model": {"encoder": {}}})["encoder_options"] == []


# ---- where a generation's time goes ----


def test_the_phases_of_a_generation_have_their_seconds_and_the_gpus_use() -> None:
    spans = [
        st.Span("standing", "build", 0, 1),
        st.Span("play", "wave_first_worker", 0, 60),
        st.Span("play", "wave", 0, 100),
        st.Span("play", "writing", 90, 130),
        st.Span("play", "generation", 0, 140),
        st.Span("play", "wave", 200, 210),
        st.Span("play", "generation", 200, 220),
        st.Span("play", "wave", 300, 310),  # a generation that never ended
    ]
    gpu = [(10.0, 80), (70.0, 40), (95.0, 0), (120.0, 10), (215.0, 7)]
    first, second = st.phases_by_generation(spans, gpu, st.PLAY_PHASES)
    assert first == {
        "wave": {"seconds": 100, "gpu_percent": 40},
        "waiting_for_slowest_worker": {"seconds": 40, "gpu_percent": 20},
        "writing": {"seconds": 40, "gpu_percent": 5},
        "generation": {"seconds": 140, "gpu_percent": 32},
    }
    assert second["wave"] == {"seconds": 10, "gpu_percent": None}
    assert second["generation"]["gpu_percent"] == 7
    assert "waiting_for_slowest_worker" not in second
    cpu = [(20.0, 90), (99.0, 70), (130.0, 20)]
    watched, later = st.phases_by_generation(spans, gpu, st.PLAY_PHASES, cpu)
    assert watched["wave"] == {"seconds": 100, "gpu_percent": 40, "cpu_percent": 80}
    assert watched["writing"]["cpu_percent"] == 45
    assert later["wave"]["cpu_percent"] is None


def test_the_processors_are_watched_from_one_reading_to_the_next(tmp_path: Path) -> None:
    watch = st.PhaseWatch(tmp_path / "log", tmp_path / "gpu.csv", ("no-such-sampler",), tmp_path)
    watch._take_processors()  # nothing to read
    for line in (
        "cpu  100 0 0 900 0 0 0 0 0 0",
        "cpu  175 0 0 925 0 0 0 0 0 0",
        "cpu  175 0 0 925 0 0 0 0 0 0",  # no time went by
        "not a line of it",
        "cpu  175 0 0 975 50 0 0 0 0 0",
    ):
        (tmp_path / "stat").write_text(line + "\n")
        watch._take_processors()
    assert [use for _, use in watch.cpu] == [75, 0]


def test_a_gpu_line_that_is_not_a_sample_is_left_out() -> None:
    lines = "2026/12/24 10:00:01.500, 40\n[N/A], 3\n2026/12/24 10:00:02.000, [N/A]\n2026/12/24 10:0"
    [(at, used)] = st.gpu_samples(lines)
    assert used == 40 and datetime.fromtimestamp(at).second == 1


def test_the_phase_log_is_read_while_it_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(st, "POLL_SECONDS", 0.02)
    script = (
        "import datetime as d, time\n"
        "while True:\n"
        " print(d.datetime.now().strftime('%Y/%m/%d %H:%M:%S.%f')[:-3] + ', 50', flush=True)\n"
        " time.sleep(0.02)"
    )
    log = tmp_path / "phases.jsonl"
    log.write_text("an earlier run's\n")
    line = json.dumps({"cpu_ms": 1, "phase": "generation", "process": "play", "wall_ms": 300})
    with st.PhaseWatch(log, tmp_path / "gpu.csv", (sys.executable, "-c", script)) as watch:
        time.sleep(0.6)
        with log.open("a") as handle:
            handle.write(line[:20])
            handle.flush()
            time.sleep(0.1)
            assert watch.spans == []
            handle.write(line[20:] + "\n")
            handle.write('{"phase":\n[1]\n{"process": "play"}\n')
        time.sleep(0.2)
        assert len(watch.spans) == 1 and watch.bad_lines == 3
    [generation] = watch.generations(st.PLAY_PHASES)
    assert 0 <= generation["generation"].pop("cpu_percent") <= 100
    assert generation == {"generation": {"seconds": 0.3, "gpu_percent": 50}}


def test_the_training_loop_is_watched_phase_by_phase(tmp_path: Path) -> None:
    made = stage(tmp_path)

    def loop(step: base.Step) -> str:
        rows = [("loop", "write"), ("loop", "seal"), ("loop", "generation")]  # the untrained pair
        rows += [("play", "wave"), ("play", "native_generation"), ("play", "generation")]
        rows += [("loop", "play"), ("load", "validate"), ("load", "encode")]
        rows += [("loop", "train"), ("loop", "seal"), ("loop", "metrics"), ("loop", "generation")]
        with Path(step.env[st.PHASE_LOG_ENV]).open("a") as log:
            for process, phase in rows:
                row = {"cpu_ms": 1, "phase": phase, "process": process, "wall_ms": 1000}
                log.write(json.dumps(row) + "\n")
        return ""

    facts = st.train(made, loop)
    assert facts["generations"] == []
    assert [list(g) for g in facts["phases"]] == [
        ["play", "train", "seal", "metrics", "generation"]
    ]
    assert [list(g) for g in facts["play_phases"]] == [["wave", "native_generation", "generation"]]
    assert facts["load_seconds"] == [{"validate": 1.0, "encode": 1.0}]
    assert facts["parallel_checks"] is False
    assert st.train(replace(made, parallel_checks=True), loop)["parallel_checks"] is True
    assert facts["check_processes"] == 1
    assert st.train(replace(made, check_processes=3), loop)["check_processes"] == 3


def test_the_summary_averages_the_phases_of_the_warm_generations() -> None:
    def phases(wave: float, gpu: int | None) -> dict[str, dict[str, Any]]:
        whole = {"seconds": 150.0, "gpu_percent": gpu}
        return {"wave": {"seconds": wave, "gpu_percent": gpu}, "generation": whole}

    one = {"record": native(), "phases": [phases(999, 1), phases(100, 60)]}
    two = {"record": native(), "phases": [phases(999, 1), phases(50, None)]}
    lost_a_line = {"record": native(), "phases": [phases(7, 7)]}
    found = st.native_phases([one, two, lost_a_line, {"record": native()}])
    assert found == {
        "wave": {"seconds": 75.0, "gpu_percent": 60},
        "generation": {"seconds": 150.0, "gpu_percent": 60},
        "outside": {"seconds": 50.0, "gpu_percent": None},
    }
    assert st.native_phases([{"record": native()}]) is None

    def busy(percent: int) -> dict[str, Any]:
        warm = {name: {**cost, "cpu_percent": percent} for name, cost in phases(50, 9).items()}
        return {"record": native(), "phases": [phases(999, 1), warm]}

    loads = st.native_phases([one, busy(40), busy(61)])
    assert loads is not None and loads["wave"]["cpu_percent"] == 50  # of those that have one
    assert "cpu_percent" not in loads["outside"]


def test_two_thread_settings_that_are_the_same_for_a_worker_are_refused(tmp_path: Path) -> None:
    def profile(threads: int) -> dict[str, int]:
        return {"native_threads": threads, "native_workers": 3}

    assert [st.threads_per_worker(profile(n)) for n in (2, 4, 6)] == [1, 1, 2]
    with pytest.raises(st.Refused, match="4 engine threads do not give a worker more than 2 do"):
        st.check_threads(profile(2), profile(4))
    st.check_threads(profile(2), profile(6))
    st.check_threads(*(committed(path) for path in PROFILES))
    stage(tmp_path)
    same = json.loads((tmp_path / st.MORE_THREADS_PROFILE).read_text()) | {"native_threads": 4}
    (tmp_path / st.MORE_THREADS_PROFILE).write_text(json.dumps(same))
    installed = st.Installed(Path("/node/bin"), tmp_path / "l", tmp_path / "s")
    with pytest.raises(st.Refused, match="the same setting again"):
        st.make_stage(tmp_path, "full", STAGE_CONFIG, committed(st.PLAN), installed)


def test_the_highest_memory_of_every_worker_process_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def process(pid: str, comm: str, kib: int) -> None:
        (tmp_path / "proc" / pid).mkdir(parents=True, exist_ok=True)
        (tmp_path / "proc" / pid / "comm").write_text(comm + "\n")
        (tmp_path / "proc" / pid / "status").write_text(f"Name:\tx\nVmHWM:\t  {kib} kB\n")

    process("10", "areneon-wave-wo", 2048)
    process("11", "node", 9999)
    (tmp_path / "proc/12").mkdir()  # ended between the listing and the read
    (tmp_path / "proc/self").mkdir()
    process("13", "areneon-wave-wo", 0)
    (tmp_path / "proc/13/status").write_text("State:\tZ (zombie)\n")
    assert st.worker_peaks(tmp_path / "proc") == {"10": 2048}
    monkeypatch.setattr(st, "POLL_SECONDS", 0.01)
    files = (tmp_path / "phases.jsonl", tmp_path / "gpu.csv", ("no-such-sampler",))
    with st.PhaseWatch(*files, tmp_path / "proc") as watch:
        time.sleep(0.1)
        process("14", "areneon-wave-wo", 1024)
        shutil.rmtree(tmp_path / "proc/10")
        time.sleep(0.2)
    assert watch.workers_peak_mib == 3
    with st.PhaseWatch(*files, tmp_path / "proc/11") as nobody:
        time.sleep(0.05)
    assert nobody.workers_peak_mib is None


# ---- the figures ----


def told(regimes: str, sent: list[int], mib: int | None = None, **changed: int) -> dict[str, Any]:
    environment = {st.REGIMES_ENV: regimes}
    use = {"name": "p", "sha256": "5", "machine": {}, "differs": [], "environment": environment}
    found = {"record": native(**changed), "profile": use, "policy_requests": sent}
    return found | {"workers_peak_mib": mib}


def test_both_regimes_at_once_are_compared_pair_by_pair(tmp_path: Path) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    assert st.together_figures(store, made.plan) is None
    better = {"cpu_ms": 50000, "wall_ms": 160000}
    scripted = {
        f"pair{n}-native-together": [told("together", [900, 1000 + n], mib, **better)]
        for n, mib in ((1, 600), (2, 700), (3, 650))
    }
    scripted |= {f"pair{n}-native": [told("apart", [1900, 1800], 450)] for n in (1, 2, 3)}
    Player(scripted).play(made, store, "h")
    result = st.summarise(store, made.plan, "c")
    found = result["both_regimes_together"]
    assert found["games_per_hour"] == {"pairs": 3, "ratio": 1.25, "low": 1.25, "high": 1.25}
    assert found["decisions_per_core_hour"]["ratio"] == 2.0
    assert found["policy_requests"] == {"apart": 1800, "together": 1002}
    assert found["workers_peak_mib"] == {"apart": 450, "together": 700}
    [line] = [x for x in st.headline(result).splitlines() if x.startswith("3. ")]
    assert "1.25 times the games per hour (95% interval 1.25 to 1.25)" in line
    assert "2.0 times the decisions per core-hour" in line and "700 MiB, not 450" in line
    assert result["ratio"]["warm"]["ratio"] == 10.0, "the pairs' ratio stays the default's"
    used = [(run["regimes"], run["policy_requests"]) for run in result["runs"]]
    assert used[0] == ("apart", [1900, 1800]) and used[-3] == ("together", [900, 1001])
    assert used[3] == (None, []), "Showdown has neither"
    assert [(row["pair"], row["together_first"]) for row in found["pairs"]] == [
        (1, False),
        (2, True),
        (3, False),
    ]
    assert {row["games_per_hour"] for row in found["pairs"]} == {1.25}
    assert "pair by pair: 1.25 (together last), 1.25 (together first)" in st.headline(result)
    plain = {
        key: {"pairs": 1, "ratio": 1.0} for key in ("games_per_hour", "decisions_per_core_hour")
    }
    text = st.together_line(
        plain | {"pairs": [], "workers_peak_mib": {"apart": None, "together": None}}
    )
    assert "interval" not in text and "MiB" not in text


@pytest.mark.parametrize(
    ("apart", "together", "reason"),
    [
        (("apart", [9, 8]), ("apart", [5, 4]), "recorded as apart and apart"),
        (("apart", [9, 8]), ("together", [5, 8]), r"\[5, 8\] batches together and \[9, 8\] apart"),
        (("apart", [9]), ("together", [5]), "not fewer in every generation"),
        (("apart", []), ("together", []), "not fewer in every generation"),
    ],
)
def test_regimes_that_were_not_really_played_together_are_not_compared(
    tmp_path: Path, apart: tuple[str, list[int]], together: tuple[str, list[int]], reason: str
) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    scripted = {"pair1-native": [told(*apart)], "pair1-native-together": [told(*together)]}
    Player(scripted).play(made, store, "h", pairs=[1])
    result = st.summarise(store, made.plan, "c")
    found = result["both_regimes_together"]
    assert list(found) == ["refused"] and re.search(reason, found["refused"])
    assert "AT ONCE: not compared. pair 1: the " in st.headline(result)
    assert result["ratio"]["warm"]["ratio"] == 10.0, "the arms are still compared"


def test_the_rates_are_the_window_verdicts() -> None:
    plan = committed(base.BASE_PLAN)
    per_hour = {k: math.floor(v * st.MS_PER_HOUR) for k, v in st.rates(plan, WINDOW_NATIVE).items()}
    assert per_hour == {"warm": 465236, "cold": 440772, "amortised": 465105}
    assert st.cold_fixed(WINDOW_NATIVE, "cpu_ms") == 29365
    assert st.cold_fixed(WINDOW_NATIVE, "wall_ms") == 60774
    assert st.run_problems(plan, WINDOW_NATIVE) == []


def test_the_interval_is_students_t_on_the_logarithms() -> None:
    assert st.interval([]) == {"pairs": 0}
    assert st.interval([5.0]) == {"pairs": 1, "ratio": 5.0}
    same = st.interval([4.0, 4.0, 4.0])
    assert (same["ratio"], same["low"], same["high"]) == (4.0, 4.0, 4.0)
    spread = st.interval([9.0, 10.0, 11.0])
    assert spread["ratio"] == round((9 * 10 * 11) ** (1 / 3), 3)
    # mean of the logs ln(10) - 0.00335, their sd 0.10038, half width 4.303 * 0.10038 / sqrt(3) = 0.2494
    assert (spread["low"], spread["high"]) == (7.767, 12.789)


def test_the_summary_holds_the_ratio_the_arms_and_the_machines(tmp_path: Path) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    Player().play(made, store, "h1")
    store.save("machine-h1", {"vcpus": 12})
    store.save("learner-h1", {"generations": []})
    result = st.summarise(store, made.plan, "c" * 40)
    assert result["ratio"]["warm"]["ratio"] == 10.0 and result["ratio"]["warm"]["pairs"] == 3
    assert result["routed_share_ppm"] == 0 and result["bad_phase_lines"] == 0
    assert result["machines"] == {"h1": {"vcpus": 12}} and "h1" in result["learner"]
    figures = result["arms"][st.NATIVE]
    assert figures["cpu_ms_per_game"] == 43.4 and figures["games_per_hour"] == 41472
    assert figures["cold_decisions_per_core_hour"] == 2016000
    assert figures["decisions_per_core_hour"] == 2016000 and figures["mean_busy_cores"] == 0.5
    assert result["runs"][0]["generations"][0] == [2304, 2304, 56000, 100000, 200000, 3000, 8000]
    assert result["runs"][3]["generations"][0][-2:] == [None, None]
    assert len(base.compact(result)) < 8000, "it is short enough to paste"
    text = st.headline(result)
    lines = text.splitlines()
    assert lines[0].startswith("1. PROCESSOR TIME, decisions per CPU core-hour")
    assert "native 2,016,000, Showdown 201,600. The native arm makes 10.0 times as many" in lines[1]
    assert "does not cover another machine" in lines[2] and lines[3].startswith(
        "2. TIME ON THE CLOCK"
    )
    assert "10.0 times in the cold first generation" in text
    assert "3 of 3 pairs, 95% interval" in text
    assert "not a window verdict" in text


def test_the_native_timers_are_seconds_per_warm_generation_and_never_called_the_whole_cost() -> (
    None
):
    runs = [{"record": native(audit_ms=3000, audit_sheet_ms=8000)}, {"record": native()}]
    timers = st.native_timers(runs)
    assert timers is not None and st.native_timers([]) is None
    assert (timers["audit_digest_seconds"], timers["sheet_rebuild_seconds"]) == (1.5, 4.0)
    assert "the full sheet cost is not measured here" in timers["note"]
    assert "not time on the clock" in timers["note"]


def test_the_settings_files_the_runs_were_held_to_are_named_once() -> None:
    use = {"name": "p", "sha256": "5", "machine": {}, "differs": [], "environment": {}}
    runs = [{"profile": {**use, "service": {"command": []}}}, {"profile": use}, {}]
    assert st.profile_facts(runs) == [use]


def test_the_roles_are_averaged_over_an_arms_runs() -> None:
    run = {"arm": st.NATIVE, "record": WINDOW_NATIVE}
    assert st.arm_figures([run, run])["warm_role_cpu_ms"] == {"play": 7}


def test_the_headline_of_one_pair_and_of_none_claims_no_interval(tmp_path: Path) -> None:
    store, made = st.Store(tmp_path / "s"), stage(tmp_path)
    empty = st.summarise(store, made.plan, "c")
    assert empty["routed_share_ppm"] is None and "no result yet" in st.headline(empty)
    Player().play(made, store, "h", pairs=[1])
    text = st.headline(st.summarise(store, made.plan, "c"))
    assert "1 of 3 pairs, no interval" in text and "does not cover" not in text


# ---- why a step failed ----


#: A loop that fails as the real one does: progress, more output than is kept, its reason last, exit status 5.
FAILING_LOOP = """
import sys
print("generation 1 played", flush=True)
for n in range(200):
    print("noise", n, "x" * 40)
print("areneon_ml.loop: the learner ran out of GPU memory: 9 MiB were its own", file=sys.stderr)
sys.exit(5)
"""
REASON = "areneon_ml.loop: the learner ran out of GPU memory: 9 MiB were its own"


def failing_step(tmp_path: Path) -> base.Step:
    argv = (sys.executable, "-u", "-c", FAILING_LOOP)
    return base.Step("the loop", argv, str(tmp_path), {"A": "b"})


def test_a_failing_command_says_its_exit_status_and_its_last_lines(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "logs/loop.log"
    with pytest.raises(st.CommandFailed) as caught:
        st.logged(log)(failing_step(tmp_path))
    error = caught.value
    assert str(error) == f"{REASON} (exit status 5 of: the loop)", "the reason first"
    assert error.status == 5 and 0 < error.seconds < 60
    assert error.last.endswith(REASON) and len(error.last) <= st.REASON_CHARS
    shown = capfd.readouterr().out
    assert "generation 1 played" in shown and REASON in shown, "the output is shown in the cell"
    assert "generation 1 played" in log.read_text() and REASON in log.read_text()


def test_a_command_that_works_is_shown_and_its_log_is_added_to(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "loop.log"
    program = "import os; print('fine', os.environ['A'], os.getcwd())"
    step = base.Step("fine", (sys.executable, "-c", program), str(tmp_path), {"A": "b"})
    assert st.logged(log)(step) == st.logged(log)(step) == ""
    line = f"fine b {tmp_path}"
    assert capfd.readouterr().out.count(line) == log.read_text().count(line) == 2


def test_a_command_is_shown_while_it_runs_and_a_process_it_leaves_is_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[tuple[float, str]] = []
    monkeypatch.setattr(st, "show", lambda text: shown.append((time.monotonic(), text)))
    left = "import time; time.sleep(8)"
    program = (
        "import subprocess, sys, time\n"
        "print('early', flush=True); time.sleep(1.5)\n"
        f"subprocess.Popen([sys.executable, '-c', {left!r}])\nprint('late')"
    )
    started = time.monotonic()
    st.logged(tmp_path / "x.log")(base.Step("s", (sys.executable, "-c", program)))
    ended = time.monotonic()
    assert ended - started < 6
    assert "early" in shown[0][1] and ended - shown[0][0] > 0.5
    assert "late" in "".join(text for _, text in shown)


def test_a_command_that_is_interrupted_is_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop(_text: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(st, "show", stop)
    program = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
    with pytest.raises(KeyboardInterrupt):
        st.logged(tmp_path / "x.log")(base.Step("s", (sys.executable, "-c", program)))
    pid = int((tmp_path / "x.log").read_text().split()[-1])
    assert not Path(f"/proc/{pid}").exists()


def test_the_training_loops_output_is_kept_beside_its_phase_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = base.Context(
        tmp_path, tmp_path / "full/out", tmp_path / "c", tmp_path / "p", tmp_path / "full/run",
        tmp_path, tmp_path, {}, 1, 2,
    )  # fmt: skip
    (tmp_path / "full").mkdir()
    monkeypatch.setattr(st, "checkpoint_step", lambda _stage: failing_step(tmp_path))
    with pytest.raises(st.CommandFailed, match="ran out of GPU memory"):
        st.train(st.Stage(ctx, {}))
    assert REASON in (tmp_path / "full" / st.TRAINING_LOG).read_text()


def test_what_shows_why_a_step_failed_is_copied_and_nothing_else(tmp_path: Path) -> None:
    root, to = tmp_path / "root", tmp_path / "drive"
    kept = {
        "speed-test-install.log": "i",
        "speed-test-full/training.log": "x" * st.EVIDENCE_BYTES + REASON,
        "speed-test-full/training-phases.jsonl": "p",
        "speed-test-full/training-gpu.csv": "g",
        "speed-test-full/run/metrics/g000001.json": "{}",
        "speed-test-full/out/native-1/launcher.log": "l",
        "speed-test-full/out/native-1/generation-void.json": "{}",
        "speed-test-full/out/native-1/phases.jsonl": "p",
    }
    left = {
        "speed-test-full/run/checkpoints/a.safetensors": "weights",
        "speed-test-full/run/generations/g000001/stream.jsonl": "games",
        "speed-test-full/out/work/native-1/play/g3/episodes/a.json": "a game",
        "speed-test-full/config.json": "{}",
    }
    for name, text in (kept | left).items():
        (root / ".tmp" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / ".tmp" / name).write_text(text)
    beside = tmp_path / "gpu-use.csv"
    beside.write_text("90, 22156")
    names = st.keep_evidence(root, to, also=[beside, tmp_path / "missing"])
    assert names == sorted([*kept, "gpu-use.csv"])
    found = {str(p.relative_to(to)) for p in to.rglob("*") if p.is_file()}
    assert found == set(names)
    assert (to / "speed-test-full/training.log").stat().st_size == st.EVIDENCE_BYTES
    assert (to / "speed-test-full/training.log").read_text().endswith(REASON), "its end is kept"


def test_a_long_reason_keeps_its_beginning_and_its_end() -> None:
    assert st.shortened("a short one") == "a short one"
    said = st.shortened("the loop failed: " + "n" * 9000 + REASON)
    assert said.startswith("the loop failed: ") and said.endswith(REASON)
    assert len(said) <= st.REASON_CHARS + 210


def test_what_a_program_said_earlier_does_not_come_after_its_reason(tmp_path: Path) -> None:
    program = f"import sys; print('playing'); print({REASON!r}, file=sys.stderr); sys.exit(5)"
    with pytest.raises(st.CommandFailed) as caught:
        st.logged(tmp_path / "x.log")(base.Step("s", (sys.executable, "-c", program)))
    assert caught.value.last == f"playing\n{REASON}"


def test_a_command_that_fails_without_a_word_says_so(tmp_path: Path) -> None:
    step = base.Step("s", (sys.executable, "-c", "raise SystemExit(3)"))
    with pytest.raises(st.CommandFailed, match=r"^it wrote nothing \(exit status 3 of: s\)$"):
        st.logged(tmp_path / "x.log")(step)


def phase_log(path: Path, *phases: str) -> None:
    lines = [json.dumps({"process": "loop", "phase": name, "wall_ms": 1}) for name in phases]
    path.write_text("\n".join([json.dumps({"process": "play", "phase": "wave"}), *lines, '{"cut']))


@pytest.mark.parametrize(
    ("phases", "generation", "last"),
    [
        ((), 1, None),
        (("play", "load", "train"), 1, "train"),
        (("play", "load", "train", "write", "seal"), 1, "seal"),
        (("play", "train", "seal", "metrics", "generation_unnamed", "generation"), 1, "seal"),
        (("play_standing", "play_session", "play", "end_loaders", "generation"), 1, "play"),
        (("play", "load", "train", "write", "seal", "play", "load"), 2, "load"),
    ],
)
def test_the_phase_log_says_how_far_the_loop_came(
    tmp_path: Path, phases: tuple[str, ...], generation: int, last: str | None
) -> None:
    phase_log(tmp_path / "x", *phases)
    assert st.loop_reached(tmp_path / "x") == {"generation": generation, "last_phase": last}
    assert st.loop_reached(tmp_path / "none") == {"generation": 1, "last_phase": None}


def test_the_facts_of_a_failed_loop_name_all_that_a_reader_needs(tmp_path: Path) -> None:
    folder = tmp_path / ".tmp/speed-test-full"
    (folder / "run/metrics").mkdir(parents=True)
    came = ("play", "load", "train", "seal", "play", "load", "train")
    phase_log(folder / "training-phases.jsonl", *came)
    memory = {
        "peak_accelerator_memory_bytes": 5,
        "peak_accelerator_reserved_bytes": 7,
        "device_memory_at_end": {"in_use": 8, "total": 9},
    }
    for generation in (0, 1):
        found = {"generation": generation, "phase_ms": {}, **(memory if generation else {})}
        (folder / f"run/metrics/g00000{generation}.json").write_text(json.dumps(found))
    (tmp_path / "gpu.csv").write_text("90, 22156\n[N/A], 5\n12, 10288\n3, [N/A]\n")
    error = st.CommandFailed("the loop", 5, 90, f"in {tmp_path}/.tmp/x\n{REASON}")
    facts = st.failure_facts(tmp_path, "full", tmp_path / "gpu.csv", error)
    assert facts.pop("disk_free_gib") > 0 and facts.pop("ram_available_gib") > 0
    assert facts == {
        "error": "CommandFailed",
        "reason": f"{REASON} (exit status 5 of: the loop)",
        "exit_status": 5,
        "minutes": 1.5,
        "last_output": f"in ./.tmp/x\n{REASON}",
        "training_loop": {"generation": 2, "last_phase": "train"},
        "gpu_memory": {"last_used_mib": 10288, "most_used_mib": 22156},
        "last_whole_generation": {"generation": 1, **memory},
    }


def test_the_facts_of_a_step_that_ran_no_command_are_still_given(tmp_path: Path) -> None:
    facts = st.failure_facts(tmp_path, "full", tmp_path / "none.csv", ValueError("no luck"))
    assert facts["error"] == "ValueError" and facts["reason"] == "no luck"
    assert facts["gpu_memory"] == {} and "exit_status" not in facts and "training_loop" not in facts


def test_the_learner_takes_small_parts_and_the_result_says_what_that_means() -> None:
    assert st.LEARNER_MICRO_BATCH == 64 and "parts of 64 decisions" in st.micro_batch_note()
    assert "not directly comparable" in st.micro_batch_note()


# ---- the learner's memory ----

GPU_FACTS = {
    "micro_batch": 64,
    "minibatch": 256,
    "candidates": 530,
    "store_mib": 4096,
    "fits": True,
    "allocated_mib": 6_000,
    "reserved_mib": 6_500,
    "free_mib": 5_000,
    "total_mib": 23_034,
    "others_mib": 9_000,
}


def test_the_check_runs_the_loops_own_command_with_the_same_arguments() -> None:
    step = base.Step("s", ("python", "-m", "areneon_ml.loop", "run", "--config", "c"))
    found = st.checked_step(step, Path("/x/memory.json")).argv
    assert found == ("python", st.MEMORY_CHECK, "/x/memory.json", "run", "--config", "c")
    assert (ROOT / st.MEMORY_CHECK).is_file()


def test_what_is_left_counts_the_most_the_service_was_ever_seen_to_hold() -> None:
    small = st.memory_verdict(GPU_FACTS)
    assert small["left_mib"] == 23_034 - 10_288 - 6_000 and small["enough"] is True
    more = st.memory_verdict({**GPU_FACTS, "others_mib": 15_000})
    assert more["left_mib"] == 2_034 and more["enough"] is False
    assert "2034 MiB of the card's 23034 left (at least 2048" in st.memory_line(more)
    none = st.memory_verdict({**GPU_FACTS, "fits": False})
    assert (none["left_mib"], none["enough"]) == (0, False)


def test_the_test_starts_only_when_the_size_it_trains_with_leaves_enough(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fits = st.memory_verdict(GPU_FACTS)
    whole = st.memory_verdict({**GPU_FACTS, "micro_batch": 256, "fits": False})
    st.require_memory([fits, whole])
    said = capsys.readouterr().out
    assert "parts of 64: 6000 MiB in use" in said
    assert "parts of 256: the GPU's memory did not suffice" in said
    short = st.memory_verdict({**GPU_FACTS, "allocated_mib": 11_000})
    with pytest.raises(st.Refused, match=r"does not start.*parts of 64: 11000 MiB in use"):
        st.require_memory([short, whole])


def test_without_a_gpu_the_check_says_that_nothing_was_measured(
    capsys: pytest.CaptureFixture[str],
) -> None:
    st.require_memory([st.memory_verdict({"micro_batch": 64, "fits": True})])
    assert "its memory was not measured" in capsys.readouterr().out


def test_the_smokes_training_step_holds_what_the_check_found(tmp_path: Path) -> None:
    ctx = base.Context(
        tmp_path, tmp_path / "s/out", tmp_path / "c", tmp_path / "p", tmp_path / "s/run",
        tmp_path, tmp_path, {}, 1, 2,
    )  # fmt: skip
    (tmp_path / "s").mkdir()
    shutil.copytree(ROOT / "config/native-play", tmp_path / "config/native-play")
    (tmp_path / "config/regulation").mkdir()
    for name in ("active.json", "engine-data.json"):
        shutil.copy(ROOT / "config/regulation" / name, tmp_path / "config/regulation" / name)
    asked: list[tuple[str, ...]] = []

    def loop(step: base.Step) -> str:
        asked.append(step.argv)
        (tmp_path / "s/memory.json").write_text(json.dumps([GPU_FACTS]))
        return ""

    facts = st.train(st.Stage(ctx, {}), loop, check_memory=True)
    assert facts["memory_check"] == [st.memory_verdict(GPU_FACTS)]
    assert st.MEMORY_CHECK in asked[0] and "-m" not in asked[0]
    at = asked[0].index("--learner-micro-batch")
    assert asked[0][at + 1] == "64"
    assert "memory_check" not in st.train(st.Stage(ctx, {}), loop)


def test_the_reason_of_a_node_program_is_its_error_and_not_the_frames_below_it(
    tmp_path: Path,
) -> None:
    frames = "".join(f"    at f{n} (file:///a/long/path/{'x' * 80}.ts:{n}:1)\n" for n in range(40))
    wrote = f"3 of 9 done\n\nPracticeError: a game process failed\n{frames}\nNode.js v24.11.0\n"
    program = f"import sys; sys.stderr.write({wrote!r}); sys.exit(1)"
    with pytest.raises(st.CommandFailed) as caught:
        st.logged(tmp_path / "x.log")(base.Step("the games", (sys.executable, "-c", program)))
    assert str(caught.value).startswith("PracticeError: a game process failed (exit status 1 of")
    assert caught.value.last == "3 of 9 done\n\nPracticeError: a game process failed"
    assert caught.value.name == "the games"
    assert "Node.js v24.11.0" in (tmp_path / "x.log").read_text(), "the log keeps everything"


def test_a_tick_is_called_while_a_command_runs_and_can_end_it(tmp_path: Path) -> None:
    def too_long() -> None:
        raise TimeoutError("the time is up")

    program = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
    with pytest.raises(TimeoutError):
        st.logged(tmp_path / "x.log", too_long)(base.Step("s", (sys.executable, "-c", program)))
    said = (tmp_path / "x.log").read_text().split()
    assert not said or not Path(f"/proc/{said[-1]}").exists()


def test_a_command_that_ignores_the_request_to_end_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_long() -> None:
        if "ready" in log.read_text():
            raise TimeoutError("the time is up")

    log = tmp_path / "x.log"
    monkeypatch.setattr(st, "END_SECONDS", 0.5)
    program = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(30)"
    )
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        st.logged(log, too_long)(base.Step("s", (sys.executable, "-c", program)))
    assert time.monotonic() - started < 15
