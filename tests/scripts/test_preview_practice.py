"""The helper of the Team Preview practice notebook."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.records import policy_id
from areneon_ml.regulation import engine_data_path, engine_data_versions

from scripts import native_profile as base
from scripts import preview_practice as pp
from scripts import speed_test as st

ROOT = Path(__file__).resolve().parents[2]
Json = dict[str, Any]


@pytest.fixture
def run_files(tmp_path: Path) -> tuple[Json, Path, Path]:
    """A run directory and datasets with made-up bytes, and the design that names them."""
    run, datasets = tmp_path / "run", tmp_path / "datasets"
    (run / "checkpoints").mkdir(parents=True)
    pair = {}
    for role in ("preview", "battle"):
        data = f"weights of {role}".encode()
        pair[role] = hashlib.sha256(data).hexdigest()
        (run / pp.checkpoint_name(pair[role])).write_bytes(data)
    (run / "checkpoints/other.safetensors").write_bytes(b"not packed")
    (run / "run-config.json").write_text("{}")
    for name in ("eval-a", "eval-b"):
        (datasets / name).mkdir(parents=True)
        (datasets / name / "manifest.json").write_text('{"data_class": "synthetic"}')
        (datasets / name / "records.jsonl").write_text(name)
    halves = [{"half": h, "dataset_id": f"eval-{h}"} for h in ("a", "b")]
    return {"pair": pair, "halves": halves}, run, datasets


def test_the_file_goes_to_the_runtime_whole_and_holds_only_what_is_needed(
    run_files: tuple[Json, Path, Path], tmp_path: Path
) -> None:
    design, run, datasets = run_files
    hashes = pp.pack(design, run, datasets, tmp_path / "out/pack.zip")
    assert sorted(hashes) == sorted(
        [
            "run-config.json",
            *(pp.checkpoint_name(design["pair"][r]) for r in ("preview", "battle")),
            *(f"datasets/eval-{h}/{f}" for h in "ab" for f in ("manifest.json", "records.jsonl")),
        ]
    )
    to = pp.unpack(design, tmp_path / "out/pack.zip", tmp_path / "files")
    assert (to / "datasets/eval-b/records.jsonl").read_text() == "eval-b"
    assert (to / pp.checkpoint_name(design["pair"]["battle"])).read_bytes() == b"weights of battle"
    assert not (to / "checkpoints/other.safetensors").exists()
    pp.forget(to)
    pp.forget(tmp_path / "out/pack.zip")
    pp.forget(tmp_path / "out/pack.zip")  # a second time is no error
    assert not to.exists() and not (tmp_path / "out/pack.zip").exists()


def test_pack_refuses_a_wrong_network_a_private_folder_and_a_dataset_not_marked_synthetic(
    run_files: tuple[Json, Path, Path], tmp_path: Path
) -> None:
    design, run, datasets = run_files
    out = tmp_path / "pack.zip"
    with pytest.raises(pp.Refused, match="private folder"):
        pp.pack(design, tmp_path / "private-data/run", datasets, out)
    (datasets / "eval-b/manifest.json").write_text('{"data_class": "private"}')
    with pytest.raises(pp.Refused, match="eval-b is not a synthetic"):
        pp.pack(design, run, datasets, out)
    (datasets / "eval-b/manifest.json").write_text('{"data_class": "synthetic"}')
    (run / pp.checkpoint_name(design["pair"]["battle"])).write_bytes(b"changed")
    with pytest.raises(pp.Refused, match="battle checkpoint"):
        pp.pack(design, run, datasets, out)
    assert not out.exists()


def test_a_missing_cut_changed_or_foreign_upload_is_refused_in_plain_words(
    run_files: tuple[Json, Path, Path], tmp_path: Path
) -> None:
    design, run, datasets = run_files
    out, to = tmp_path / "pack.zip", tmp_path / "files"
    with pytest.raises(pp.Refused, match=r"is not in the folder .* pack`"):
        pp.unpack(design, out, to)
    pp.pack(design, run, datasets, out)
    whole = out.read_bytes()
    out.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(pp.Refused, match="cut short"):
        pp.unpack(design, out, to)

    def rewrite(files: dict[str, bytes], listed: dict[str, str]) -> None:
        with zipfile.ZipFile(out, "w") as archive:
            archive.writestr(pp.MANIFEST, json.dumps({"files": listed}))
            for name, data in files.items():
                archive.writestr(name, data)

    digest = hashlib.sha256(b"x").hexdigest()
    rewrite({"a": b"x", "b": b"x"}, {"a": digest})
    with pytest.raises(pp.Refused, match="other files"):
        pp.unpack(design, out, to)
    rewrite({"../a": b"x"}, {"../a": digest})
    with pytest.raises(pp.Refused, match="outside its folder"):
        pp.unpack(design, out, to)
    rewrite({"a": b"y"}, {"a": digest})
    with pytest.raises(pp.Refused, match="does not match its hash"):
        pp.unpack(design, out, to)
    rewrite({"a": b"x"}, {"a": digest})
    with pytest.raises(pp.Refused, match="preview checkpoint is missing"):
        pp.unpack(design, out, to)


def test_the_pack_command_says_what_to_do_next(
    run_files: tuple[Json, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    design, run, datasets = run_files
    monkeypatch.setattr(
        pp,
        "read_json",
        lambda p: design if p.name == "preview-practice.json" else json.loads(p.read_text()),
    )
    argv = [
        "pack",
        "--run-dir",
        str(run),
        "--datasets",
        str(datasets),
        "--out",
        str(tmp_path / "p.zip"),
    ]
    assert pp.main(argv) == 0
    said = capsys.readouterr().out
    assert pp.sha256_file(tmp_path / "p.zip") in said and pp.DRIVE_FOLDER in said
    # Without options it looks where the owner's clone has them.
    monkeypatch.setattr(pp, "ROOT", tmp_path / "clone")
    for name, place in ((pp.RUN_DIR, run), (pp.DATASETS, datasets)):
        shutil.copytree(place, tmp_path / "clone" / name)
    assert pp.main(["pack"]) == 0 and (tmp_path / "clone/.tmp" / pp.PACK_NAME).is_file()
    capsys.readouterr()
    assert pp.main([*argv[:2], str(tmp_path / "none"), *argv[3:]]) == 1
    assert "not packed" in capsys.readouterr().err


def test_the_machine_is_checked_and_filled() -> None:
    machine = {"vcpus": 12, "ram_gib": 52.0, "disk_free_gib": 200.0}
    assert pp.check_machine(machine, pp.FULL_LIMITS) == []
    assert pp.process_count(machine) == 12
    assert pp.process_count({**machine, "ram_gib": 20.0}) == 10
    assert pp.process_count({**machine, "ram_gib": 2.0}) == 1
    assert "takes longer" in pp.check_machine({**machine, "vcpus": 8}, pp.FULL_LIMITS)[0]
    with pytest.raises(pp.Refused, match=r"vCPUs.*memory.*free disk.*Pick an L4"):
        pp.check_machine({"vcpus": 2, "ram_gib": 12, "disk_free_gib": 3}, pp.FULL_LIMITS)
    read = pp.read_machine(ROOT)
    assert read["vcpus"] >= 1 and read["ram_gib"] > 0


def test_a_machine_keeps_its_name(tmp_path: Path) -> None:
    name = pp.machine_name(tmp_path / "name")
    assert pp.machine_name(tmp_path / "name") == name and len(name) == 12


def test_the_older_checkout_is_held_to_the_designs_commits(tmp_path: Path) -> None:
    design = pp.read_json(ROOT / pp.DESIGN)
    calls: list[list[str]] = []

    def run(argv: Sequence[str]) -> str:
        calls.append(list(argv))
        return f"{design['code_commit']}\n{design['showdown_commit']}\n"

    code = tmp_path / "code"
    assert pp.fetch_code(design, code, "https://example.test/x", run) == code
    assert calls[0] == ["git", "init", "-q", str(code)]
    (code / ".git").mkdir()
    calls.clear()
    pp.fetch_code(design, code, "https://example.test/x", run)
    assert calls[0][3] == "fetch"  # an existing one is reused
    with pytest.raises(pp.Refused, match="not at the design's commit"):
        pp.fetch_code({**design, "showdown_commit": "0" * 40}, code, "u", run)


def test_the_install_runs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "install_node", lambda *_a: tmp_path / "node/bin")
    ran: list[str] = []
    code = tmp_path / "code"

    class Noted(pp.Steps):
        def run(self, step: base.Step, _tick: Any = None) -> str:
            ran.append(step.name)
            return ""

    for _ in range(2):
        assert pp.install(code, Noted(tmp_path / "log")) == tmp_path / "node/bin"
    assert (
        len(ran) == len(pp.install_steps(code, tmp_path)) and ran[-1] == "the pinned Showdown build"
    )


def test_the_results_folder_changes_with_the_design_and_the_driver(tmp_path: Path) -> None:
    (tmp_path / pp.DESIGN).parent.mkdir(parents=True)
    run = tmp_path / "packages/team-dataset/src/preview-labels/run.ts"
    run.parent.mkdir(parents=True)
    (tmp_path / pp.SCRIPT).parent.mkdir(parents=True)
    (tmp_path / pp.SCRIPT).write_text('import { x } from "../src/preview-labels/run.ts";')
    names = set()
    for design, driver in (("a", "a"), ("b", "a"), ("a", "b")):
        (tmp_path / pp.DESIGN).write_text(design)
        run.write_text(driver)
        names.add(pp.identity(tmp_path))
    assert len(names) == 3


def test_a_later_session_gets_the_lines_back_and_never_loses_newer_ones(tmp_path: Path) -> None:
    results, local = pp.Results(tmp_path / "drive"), tmp_path / "here/lines.jsonl"
    results.keep(local)  # nothing yet
    results.restore(local)
    assert not local.exists()
    local.write_text("one\n")
    results.keep(local)
    local.write_text("one\ntwo\n")
    results.restore(local)
    assert local.read_text() == "one\ntwo\n"
    local.unlink()
    results.restore(local)
    assert local.read_text() == "one\n"


def test_the_hours_of_every_session_count_towards_the_limit_of_units(tmp_path: Path) -> None:
    results = pp.Results(tmp_path)
    assert pp.minutes_left(results, 10, 5) == 600
    results.record_hours("a", 4, 5)
    results.record_hours("a", 6, 5)  # the same session, later
    results.record_hours("b", 2, 2.5)
    assert results.units() == 35 and len(results.sessions()) == 2
    assert pp.minutes_left(results, 10, 5) == 180
    assert pp.minutes_left(results, 1, 5) == 60
    with pytest.raises(pp.Refused, match="View resources"):
        pp.minutes_left(results, 10, 0)
    results.record_hours("c", 3, 5)
    with pytest.raises(pp.Refused, match="Nothing more is played"):
        pp.minutes_left(results, 10, 5)


def _stage(tmp_path: Path, script: str) -> pp.Stage:
    """A stage whose node is a small Python program."""
    node_bin = tmp_path / "bin"
    node_bin.mkdir()
    node = node_bin / "node"
    node.write_text(f"#!{sys.executable}\n{script}")
    node.chmod(0o755)
    paths: dict[str, Any] = {n: tmp_path / n for n in ("design", "run_dir", "datasets", "out")}
    return pp.Stage(code=tmp_path, node_bin=node_bin, processes=3, machine="a box", **paths)


def test_the_driver_is_started_with_the_stage_and_its_lines_are_kept_as_it_runs(
    tmp_path: Path,
) -> None:
    stage = _stage(
        tmp_path,
        "import json, sys, time\nopen('argv', 'w').write(json.dumps(sys.argv[1:]))\ntime.sleep(1.4)\n",
    )
    ticks: list[int] = []
    assert pp.play(stage, 12.345, lambda: ticks.append(1), _steps(tmp_path), every=0.1)
    assert ticks
    argv = json.loads((tmp_path / "argv").read_text())
    options = dict(zip(argv[1::2], argv[2::2], strict=True))
    assert options["--minutes"] in {"12.35", "12.34"} and options["--processes"] == "3"
    wrapper = Path(options["--python"]).read_text()
    assert "OMP_NUM_THREADS=1" in wrapper and str(tmp_path / ".venv/bin/python") in wrapper


def test_a_stop_is_not_an_end_and_an_error_is_said(tmp_path: Path) -> None:
    ticks: list[int] = []
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert not pp.play(
        _stage(tmp_path / "a", "raise SystemExit(75)"), 1, lambda: ticks.append(1), _steps(tmp_path)
    )
    with pytest.raises(st.CommandFailed, match=r"no luck \(exit status 1 of: games: practice"):
        pp.play(
            _stage(tmp_path / "b", "raise SystemExit('no luck')"),
            1,
            lambda: ticks.append(1),
            _steps(tmp_path),
        )


def _steps(tmp_path: Path) -> pp.Steps:
    return pp.Steps(tmp_path / "logs/session.log")


def _keeper(tmp_path: Path) -> pp.Keeper:
    local = tmp_path / "lines.jsonl"
    local.write_text("one\n")
    keeper = pp.Keeper(pp.Results(tmp_path / "drive"), local, "s", 0.0, 5.0)
    keeper.pause = 0
    return keeper


def _break_copies(monkeypatch: pytest.MonkeyPatch, times: int) -> list[int]:
    """The next `times` copies fail as a full or disconnected Drive does."""
    calls: list[int] = []
    copy = shutil.copyfile

    def copyfile(source: Path, to: Path) -> Any:
        calls.append(1)
        if len(calls) <= times:
            raise OSError(28, "No space left on device")
        return copy(source, to)

    monkeypatch.setattr(shutil, "copyfile", copyfile)
    return calls


def test_a_failed_copy_is_said_and_the_games_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stage, keeper = _stage(tmp_path, "import time\ntime.sleep(1.4)\n"), _keeper(tmp_path)
    _break_copies(monkeypatch, 2)
    assert pp.play_session(stage, 1, keeper, _steps(tmp_path), every=0.1) is None
    assert "No space left" in capsys.readouterr().out
    assert (
        keeper.results.folder / "lines.jsonl"
    ).read_text() == "one\n" and keeper.results.units() > 0


def test_many_failed_copies_in_a_row_stop_the_games_and_the_reason_is_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = "import os, time\nopen('pid', 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    stage, keeper = _stage(tmp_path, script), _keeper(tmp_path)
    calls = _break_copies(monkeypatch, 10_000)
    # The first tick waits until the driver has written its number.
    trouble = pp.play_session(stage, 1, keeper, _steps(tmp_path), every=0.1)
    assert trouble is not None
    assert "15 copies to the results folder failed in a row" in str(trouble)
    assert "the last games could not be copied" in capsys.readouterr().out
    assert len(calls) == pp.MOST_FAILED_COPIES + 10
    assert keeper.local.read_text() == "one\n"  # the local file is untouched
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


def test_a_failed_driver_still_gets_its_last_copy(tmp_path: Path) -> None:
    stage, keeper = _stage(tmp_path, "raise SystemExit(1)"), _keeper(tmp_path)
    trouble = pp.play_session(stage, 1, keeper, _steps(tmp_path))
    assert isinstance(trouble, st.CommandFailed) and trouble.status == 1
    assert (keeper.results.folder / "lines.jsonl").read_text() == "one\n" and len(
        keeper.results.sessions()
    ) == 1


def test_an_interrupted_cell_ends_the_driver_and_makes_the_last_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = "import os, time\nopen('pid', 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    stage, keeper = _stage(tmp_path, script), _keeper(tmp_path)

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(keeper, "tick_while_playing", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pp.play_session(stage, 1, keeper, _steps(tmp_path), every=0.1)
    assert (keeper.results.folder / "lines.jsonl").read_text() == "one\n"
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


def test_the_smoke_passes_only_when_nothing_failed() -> None:
    good = {
        "games": 52,
        "fallbacks": 0,
        "forfeits": 0,
        "incidents": {},
        "hidden_set_check": {"same": 2},
    }
    pp.check_smoke({**good, "gain": {}})
    for change in (
        {"games": 51},
        {"fallbacks": 1},
        {"incidents": {"x": 1}},
        {"hidden_set_check": {"same": 1}},
    ):
        with pytest.raises(pp.Refused, match="did not pass"):
            pp.check_smoke({**good, **change})
    pp.check_smoke({**good, "games": 44, "schedule": []})
    with pytest.raises(pp.Refused, match="did not pass"):
        pp.check_smoke({**good, "schedule": []})


def test_the_smoke_of_a_design_with_a_schedule_drops_choices_too() -> None:
    teams, pair = [f"t{k}" for k in range(4)], {"preview": "p"}
    first = pp.read_json(ROOT / pp.DESIGN)
    second = pp.read_json(ROOT / "config/experiments/preview-practice-schedule.json")
    plain, dropping = (pp.smoke_design(d, teams, "hash", pair)["games"] for d in (first, second))
    stages = dropping.pop("schedule")
    assert dropping == plain
    assert stages == [{"rounds": 1, "choices": 8}, {"rounds": 1, "choices": 4}]


def test_the_smoke_makes_its_own_network_and_teams(tmp_path: Path) -> None:
    design = pp.read_json(ROOT / pp.DESIGN)
    fmt = design["format_id"]
    code = tmp_path / "code"
    (code / "config/training").mkdir(parents=True)
    (code / "config/training/public-gpu16.json").write_text(
        json.dumps({"model": {"encoder": {}}, "generation": {}})
    )
    teams = code / "fixtures/teams" / fmt / "datasets/fixtures-v1"
    teams.mkdir(parents=True)
    records = [
        {"canonical_team_hash": f"t{k}", "paste": "Ability: Illusion" if k == 1 else ""}
        for k in range(6)
    ]
    (teams / "teams-validation.jsonl").write_text("\n".join(map(json.dumps, records)))

    def run(argv: Sequence[str]) -> str:
        if "--role" in argv:
            role = argv[argv.index("--role") + 1]
            return json.dumps({"checkpoint_id": f"id-{role}", "encoder_version": "enc"})
        return "datasethash\n"

    stage = pp.smoke_stage(ROOT, code, tmp_path / "node", tmp_path / "smoke", run)
    made = pp.read_json(stage.design)
    assert [(m["own"], m["foe"], m["seat"]) for m in made["matchups"]] == [
        ("t0", "t2", "p1"),
        ("t3", "t4", "p2"),
    ]
    assert made["pair"]["preview"] == "id-preview" and made["key"] != design["key"]
    assert made["halves"][1]["dataset_hash"] == "datasethash"
    config = pp.read_json(stage.run_dir / "run-config.json")
    assert (
        config["model"]["encoder"]["options"]["candidate_features"]["feature_set_hash"]
        == design["feature_set_hash"]
    )


def test_the_engine_data_table_is_the_records_and_version_1_in_an_older_checkout(
    tmp_path: Path,
) -> None:
    for fmt in engine_data_versions():
        assert pp.engine_data(ROOT, {"format_id": fmt}) == engine_data_path(fmt)
        old = tmp_path / "fixtures/showdown" / fmt / "engine-data.json"
        assert pp.engine_data(tmp_path, {"format_id": fmt}) == old
    with pytest.raises(base.Refused, match="names no engine-data version"):
        pp.engine_data(ROOT, {"format_id": "gen9unlisted"})


def test_the_policy_id_is_computed_as_the_project_does() -> None:
    design = pp.read_json(ROOT / pp.DESIGN)
    pair, features = design["pair"], design["feature_set_hash"]
    mine = pp.sample_policy_id(pair["preview"], pair["battle"], features)
    assert mine == pair["sample_policy_id"]
    assert mine == policy_id(pair["preview"], pair["battle"], features=features)


# ---- what is said and kept when a command fails ----


def test_a_failure_is_told_reason_first_without_this_machines_paths_and_its_log_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = pp.Results(tmp_path / "home/drive/run-1")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    places = {".": tmp_path / "work", "RESULTS": results.folder}
    steps = pp.Steps(tmp_path / "work/session.log", places, results)
    said = f"no room in {tmp_path}/work/x, {results.folder}/y or {tmp_path}/home/z"
    program = f"import sys; print('step 1', flush=True); sys.exit({said!r})"
    with pytest.raises(st.CommandFailed) as caught:
        steps.run(base.Step("node packages", (sys.executable, "-c", program)))
    capsys.readouterr()
    facts = pp.keep_failure("the install", caught.value, steps, pause=0)
    assert list(facts) == ["last_output", "exit_status", "minutes", "step", "log"]
    assert facts["last_output"] == "step 1\nno room in ./x, RESULTS/y or ~/z"
    assert (facts["exit_status"], facts["minutes"], facts["step"]) == (1, 0.0, "node packages")
    log = (results.folder.parent / facts["log"]).read_text()
    assert log.startswith("== node packages\n") and said in log
    pp.print_result({"failure": facts})
    out = capsys.readouterr().out
    assert str(tmp_path) not in out
    words = [
        "no room in",
        "exit status 1",
        "node packages",
        "RESULT JSON BEGIN",
        "last_output",
        "exit_status",
        "minutes",
        "step",
    ]
    places_found = [out.index(words[0])]
    for word in words[1:]:
        places_found.append(out.index(word, places_found[-1]))
    assert places_found == sorted(places_found)


def test_a_log_that_drive_refuses_does_not_hide_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*_args: Any) -> list[str]:
        raise OSError(28, "No space left on device", str(tmp_path))

    monkeypatch.setattr(st, "keep_evidence", refuse)
    steps = pp.Steps(tmp_path / "log", {}, pp.Results(tmp_path / "drive"))
    facts = pp.keep_failure("the games", pp.Refused("why"), steps, pause=0)
    assert facts == {"error": "Refused: why", "step": "the games", "log": None}
    out = capsys.readouterr().out
    assert "Refused: why" in out and "attempt 4 of 4" in out and str(tmp_path) not in out


def test_a_command_that_answers_gives_only_its_answer_and_its_errors_are_logged(
    tmp_path: Path,
) -> None:
    steps = pp.Steps(tmp_path / "log")
    program = "import sys; print('answer'); print('a warning', file=sys.stderr); sys.exit(len(sys.argv) - 2)"
    ask = steps.shell("a question")
    assert ask([sys.executable, "-c", program, "it's $HOME"]) == "answer\n"
    with pytest.raises(st.CommandFailed, match=r"^a warning \(exit status 1 of: a question"):
        ask([sys.executable, "-c", program, "a", "b"])
    assert "a warning" in steps.log.read_text() and "answer" not in steps.log.read_text()


def test_games_finished_before_a_failure_are_kept_and_a_new_machine_goes_on_from_them(
    tmp_path: Path,
) -> None:
    driver = """
import sys
out = sys.argv[sys.argv.index("--out") + 1]
have = open(out, "a+")
have.seek(0)
done = have.read().count("\\n")
for n in range(done, 10):
    have.write(f"line {n}\\n"); have.flush()
    if n == 6 and done == 0:
        have.write("half a li"); have.flush()
        sys.exit("PracticeError: a game process ended (null)")
"""
    stage = _stage(tmp_path, driver)
    results = pp.Results(tmp_path / "drive")

    def session(name: str) -> Exception | None:
        keeper = pp.Keeper(results, stage.out, name, time.monotonic(), 5.0)
        keeper.pause = 0
        return pp.play_session(stage, 1, keeper, _steps(tmp_path))  # it fails before the first copy

    assert "a game process ended" in str(session("one"))
    kept = (results.folder / stage.out.name).read_text()
    assert kept.splitlines()[:7] == [f"line {n}" for n in range(7)]
    stage.out.unlink()  # another machine
    results.restore(stage.out)
    assert stage.out.read_text() == kept


def test_the_finished_units_are_counted_in_the_folder_itself(tmp_path: Path) -> None:
    results = pp.Results(tmp_path / "drive")
    (results.folder / "lines.jsonl").write_text("design\na\nb\nhalf")
    (results.folder / "new.jsonl").write_text("")
    assert pp.kept_units(results) == {"lines.jsonl": 2, "new.jsonl": 0}
    (results.folder / "gone.jsonl").symlink_to(tmp_path / "nothing")
    assert pp.kept_units(results) is None


# ---- the driver in the older checkout ----


def _older_checkout(tmp_path: Path) -> Path:
    """The folders of an older checkout, with the files outside the driver that the driver imports."""
    code = tmp_path / "older"
    for name in pp.driver_files(ROOT).older:
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        (code / name).touch()
    (code / pp.SCRIPT).parent.mkdir(parents=True, exist_ok=True)
    return code


def test_everything_the_driver_imports_is_in_the_older_checkout_after_it_is_placed(
    tmp_path: Path,
) -> None:
    code = _older_checkout(tmp_path)
    stale = code / "packages/team-dataset/src/preview-old/run.ts"
    stale.parent.mkdir()
    stale.touch()
    pp.place_driver(ROOT, code)
    pp.place_driver(ROOT, code)  # Run all again
    assert not stale.exists()
    for path in (p for p in code.rglob("*.ts") if p.read_text()):
        for name in re.findall(r'(?:from|import)\s*\(?"(\.[^"]+)"', path.read_text()):
            assert (path.parent / name).resolve().is_file(), f"{path.name} imports {name}"
    placed = {str(p.relative_to(code)) for p in code.rglob("*.ts") if p.read_text()}
    assert placed == set(pp.driver_files(ROOT).own)
    assert "packages/team-dataset/src/preview-labels/run.ts" in placed


def test_a_driver_that_needs_a_file_the_older_checkout_lacks_is_refused(tmp_path: Path) -> None:
    code = _older_checkout(tmp_path)
    (code / "packages/team-dataset/src/progress-pool.ts").unlink()
    with pytest.raises(pp.Refused, match=r"lacks .*progress-pool\.ts"):
        pp.place_driver(ROOT, code)


def test_the_older_checkout_has_every_name_the_driver_takes_from_it() -> None:
    commit = pp.read_json(ROOT / pp.DESIGN)["code_commit"]

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)

    if git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        pytest.skip("the older commit is not fetched in this checkout")
    asked = 0
    for name in pp.driver_files(ROOT).own:
        source = (ROOT / name).read_text()
        for names, module in re.findall(r'import \{([^}]*)\} from "([^"]+)"', source):
            if module.startswith("node:") or "/preview-" in module or module.startswith("./"):
                continue
            for value in (n.strip() for n in names.split(",")):
                if value.startswith("type "):
                    continue  # types are gone when Node runs it
                asked += 1
                found = git("grep", "-lE", rf"export .*\b{value}\b", commit, "--", "packages")
                assert found.stdout, f"{name} takes {value}, which the older checkout has not"
    assert asked > 20


def test_finished_games_of_an_older_version_are_named_and_left_alone(tmp_path: Path) -> None:
    results = pp.Results(tmp_path / "run-new")
    assert pp.older_runs(results) == []
    (tmp_path / "run-empty").mkdir()
    old = pp.Results(tmp_path / "run-old")
    (old.folder / "lines.jsonl").write_text("design\na\nb\n")
    old.record_hours("s", 2, 5)
    [said] = pp.older_runs(results)
    assert "run-old holds 2 finished units" in said and "10 compute units" in said
    assert "kept and not deleted" in said and "not counted" in said
    assert (old.folder / "lines.jsonl").is_file()
