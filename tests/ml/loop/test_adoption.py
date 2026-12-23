"""The command that says whether a pair may be adopted, as far as its engine goes, on runs the
driver played (the play and the rule's numbers are stand-ins)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.checkpoint.__main__ import main as checkpoint_main
from areneon_ml.checkpoint.binding import (
    ADOPTION_NAME,
    BINDING_NAME,
    binding_bytes,
    record_files,
)
from areneon_ml.checkpoint.record import read_record
from areneon_ml.loop import layout, own_model_check
from areneon_ml.loop.__main__ import main
from areneon_ml.loop.adoption import adoptable, adoption_answer, export_run, native_answer
from areneon_ml.loop.backend_events import append_aborted, read_run_log
from areneon_ml.loop.driver import LoopError, export_provenance
from areneon_ml.loop.native_run import NativeRun
from areneon_ml.loop.own_model_check import drop_check, record_check
from areneon_ml.loop.prune import prune_generation
from areneon_ml.loop.warm_start import WarmStartError, check_clone_record
from areneon_ml.regulation import ACTIVE_FORMAT

from tests.ml.learner.support import edited_config
from tests.ml.loop.support import make_loop, reseal
from tests.ml.loop.test_native_records import natively
from tests.ml.loop.test_native_run import next_event
from tests.ml.loop.test_own_model_check import (
    CONFIG,
    RULE,
    Player,
    declare,
    declared,
    differs,
    play,
    result,
)


@pytest.fixture(autouse=True)
def rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(own_model_check, "load_native_check_rule", lambda: RULE)


def test_a_native_pair_is_adoptable_only_after_the_check_has_passed(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    with pytest.raises(LoopError, match="without a passed check of the engine"):
        adoptable(run)
    record_check(run, result(run))
    # Also a pair from before the pass, and before anything native was played after it.
    assert adoptable(run)["generation"] == 2
    assert adoptable(run, 1)["native"] is True
    play(run, 3)
    assert adoptable(run)["generation"] == 3


def test_a_pair_that_played_nothing_natively_needs_no_check(tmp_path: Path) -> None:
    run = tmp_path / "run"
    make_loop(run).run(1)
    manifest = layout.read_json(layout.generation_dir(run, 1) / layout.MANIFEST)
    answer = adoptable(run)
    assert answer["checkpoints"] == sorted(manifest["checkpoints"].values())
    assert (answer["native"], answer["reasons"], answer["event_log_head"]) == (False, [], None)
    assert adoptable(run, 0)["generation"] == 0


def test_a_recorded_difference_refuses_before_the_driver_has_tainted_anything(
    tmp_path: Path,
) -> None:
    run = declared(tmp_path, 2)
    record_check(run, result(run))
    record_check(run, result(run, differs))
    for generation in (1, 2):
        with pytest.raises(LoopError, match="found a difference"):
            adoptable(run, generation)
    assert adoptable(run, 0)["native"] is False  # the untrained network


def test_an_uncleared_taint_refuses_the_generation_and_what_came_after_it(tmp_path: Path) -> None:
    run = declared(tmp_path, 3)
    record_check(run, result(run))
    adoptable(run)
    with layout.run_lock(run):
        events = read_run_log(run)
        taint = next_event(events, 4, kind="taint", cause="shadow_difference", generations=[2])
        append_aborted(run, [{**taint, "at": events[-1]["at"]}])
    adoptable(run, 1)
    for generation in (2, 3):
        with pytest.raises(LoopError, match="uncleared taint"):
            adoptable(run, generation)


def test_a_native_generation_without_a_tensor_audit_refuses_it_and_what_came_after(
    tmp_path: Path,
) -> None:
    run = declared(tmp_path, 3)
    record_check(run, result(run))
    path = run / "native" / "g000002.json"
    kept = path.read_text()
    audited = json.loads(kept)
    for tensor_audit in (
        {"mode": "off", "checked": 0, "mismatched": 0, "ms": 0},
        {"mode": "sampled", "checked": 0, "mismatched": 0, "ms": 0},
        {"mode": "full", "checked": 9, "mismatched": 1, "ms": 1},
        None,
    ):
        path.write_text(json.dumps({**audited, "tensor_audit": tensor_audit}))
        for generation in (2, 3):
            with pytest.raises(LoopError, match=r"has no tensor audit: 2$"):
                adoptable(run, generation)
    path.unlink()
    with pytest.raises(LoopError, match=r"has no tensor audit: 2$"):
        adoptable(run)
    assert adoptable(run, 1)["generation"] == 1
    path.write_text(kept)
    assert adoptable(run)["generation"] == 3


@pytest.mark.parametrize("wave", [True, False])
def test_an_unaudited_native_generation_names_no_tier_and_starts_no_lineage(
    tmp_path: Path, wave: bool
) -> None:
    loop = make_loop(tmp_path, CONFIG, Player(CONFIG))
    loop.native = NativeRun(ledger={"marker": "ledger"}, routing={}, wave=wave)
    loop.run(1)
    records = layout.generation_dir(tmp_path, 1) / "records"
    for role in ("preview", "battle"):
        raw = json.loads((records / f"{role}.json").read_text())
        with pytest.raises(WarmStartError, match="descends from another checkpoint"):
            check_clone_record(read_record(raw), role)
        del raw["parent"]  # the pair is refused for its engine alone, too
        record = read_record(raw)
        assert record.simulators is not None
        assert [simulator.get("tier") for simulator in record.simulators] == [
            "full" if wave else None
        ]
        if wave:
            check_clone_record(record, role)
            continue
        with pytest.raises(WarmStartError, match="below the full tier"):
            check_clone_record(record, role)


def test_a_provisional_ledger_is_refused_whatever_else_holds(tmp_path: Path) -> None:
    def provisional(raw: dict[str, Any]) -> None:
        natively(raw, tier="provisional")

    run = tmp_path / "run"
    play(run, 1, edited_config(provisional))
    with pytest.raises(LoopError, match="provisional-tier native simulator"):
        adoptable(run)


def test_what_is_not_there_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(LoopError, match="no committed generation"):
        adoptable(tmp_path)
    run = tmp_path / "run"
    make_loop(run).run(1)
    capsys.readouterr()
    for generation in ("2", "-1"):
        assert main(["adoptable", "--run-dir", str(run), "--generation", generation]) != 0
        assert "is not committed" in capsys.readouterr().err
    assert main(["adoptable", "--run-dir", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["adoptable"] is True


def test_a_population_has_no_single_pair(capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parents[3] / "fixtures" / "loop" / ACTIVE_FORMAT
    with pytest.raises(LoopError, match="reads a single lineage"):
        adoptable(root / "population-run")
    assert native_answer(root / "population-run") is None  # so its export is what it was
    # Asked for the origin of a member, it says that this proves nothing of the engine.
    run = root / "population-run"
    record = next((run / "generations").rglob("records/**/battle.json"))
    pair = json.loads(record.read_text())["checkpoint_id"]
    ask = ["classify", "--run-dir", str(run), "--candidate", pair, "--opponent", pair]
    assert checkpoint_main(ask) == 0
    found = json.loads(capsys.readouterr().out)
    assert (found["adoption"], found["adoption_evidence"]) == (None, False)


# -- what is declared is accounted for -------------------------------------------------------------


def test_a_declared_range_nobody_accounted_for_refuses_even_after_a_pass(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    declare(run, 1, 120, 139)
    record_check(run, result(run))
    with pytest.raises(LoopError, match=r"not accounted for .*: 120 to 139"):
        adoptable(run)
    drop_check(run, 120, "never-started", 25300)
    assert adoptable(run)["own_model_check"]["generation"] == 1


# -- the export and what reads it -----------------------------------------------------------------


def files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def classified(capsys: pytest.CaptureFixture[str], run: Path, *source: str) -> dict[str, Any]:
    pair = adoption_answer(run)["checkpoints"]
    capsys.readouterr()
    command = ["classify", *source, "--candidate", *pair, "--opponent", pair[0]]
    assert checkpoint_main(command) == 0, capsys.readouterr().err
    found: dict[str, Any] = json.loads(capsys.readouterr().out)
    return found


def exported(out: Path) -> list[str]:
    return ["--records", str(out / "records"), "--sources", str(out / "sources.json")]


def test_a_showdown_run_exports_what_it_always_did(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    make_loop(run).run(1)
    export_provenance(run, tmp_path / "before")
    assert main(["provenance", "--run-dir", str(run), "--out", str(tmp_path / "now")]) == 0
    assert files(tmp_path / "now") == files(tmp_path / "before")
    assert ADOPTION_NAME not in files(tmp_path / "now")
    assert "adoption" not in json.dumps(classified(capsys, run, "--run-dir", str(run)))
    # An export without an answer cannot be told from an old native one: it proves nothing.
    found = classified(capsys, run, *exported(tmp_path / "now"))
    assert (found["adoption"], found["adoption_evidence"]) == (None, False)
    with pytest.raises(LoopError, match="for a run with natively played games"):
        export_run(run, tmp_path / "x", not_for_adoption=True)


def test_a_native_run_is_exported_as_evidence_only_when_it_is_adoptable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = declared(tmp_path, 2)
    out = tmp_path / "out"
    command = ["provenance", "--run-dir", str(run), "--out", str(out)]
    assert main(command) != 0
    assert "Give --not-for-adoption" in capsys.readouterr().err
    assert not out.exists()
    assert main([*command, "--not-for-adoption"]) == 0
    marked = json.loads((out / ADOPTION_NAME).read_text())
    assert (marked["adoptable"], marked["not_for_adoption"]) == (False, True)
    assert any("without a passed check" in reason for reason in marked["reasons"])
    found = classified(capsys, run, *exported(out))
    assert (found["adoption"], found["adoption_evidence"]) == (marked, False)
    assert classified(capsys, run, "--run-dir", str(run))["adoption_evidence"] is False

    record_check(run, result(run))
    assert main(command) == 0
    found = classified(capsys, run, *exported(out))
    assert (found["adoption"]["adoptable"], found["adoption_evidence"]) == (True, True)
    assert classified(capsys, run, "--run-dir", str(run))["adoption_evidence"] is True
    # A marked export stays marked, also of a pair that may be adopted.
    assert main([*command, "--not-for-adoption"]) == 0
    found = classified(capsys, run, *exported(out))
    assert (found["adoption"]["adoptable"], found["adoption_evidence"]) == (True, False)


def test_a_copy_of_any_run_is_exported_and_marked_only_when_its_pair_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def copied(run: Path, name: str) -> tuple[Path, str]:
        out = tmp_path / name
        command = ["provenance", "--run-dir", str(run), "--out", str(out), "--mark-refused"]
        assert main(command) == 0
        return out, capsys.readouterr().err

    run = declared(tmp_path, 2)
    out, said = copied(run, "refused")
    assert "WARNING: no pair of this run may be adopted" in said
    assert "without a passed check" in said
    assert json.loads((out / ADOPTION_NAME).read_text())["not_for_adoption"] is True
    assert classified(capsys, run, *exported(out))["adoption_evidence"] is False
    record_check(run, result(run))
    out, said = copied(run, "adoptable")
    assert said == ""
    assert classified(capsys, run, *exported(out))["adoption_evidence"] is True

    showdown = tmp_path / "showdown"
    make_loop(showdown).run(1)
    export_provenance(showdown, tmp_path / "before")
    out, said = copied(showdown, "now")
    assert (files(out), said) == (files(tmp_path / "before"), "")


def test_the_answer_cannot_be_taken_out_of_an_export_or_edited(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = declared(tmp_path, 2)
    out = tmp_path / "out"
    export_run(run, out, not_for_adoption=True)
    path = out / ADOPTION_NAME
    text = path.read_text()
    pair = adoption_answer(run)["checkpoints"]
    command = ["independent", *exported(out), "--a", pair[0], "--b", pair[1]]
    for edited, message in (
        (text.replace('"not_for_adoption":true', '"not_for_adoption":false'), "differs"),
        ("no json", "is not JSON"),
        ('{"format":"adoption/2"}', "is not an adoption/1 answer"),
        (None, "missing or differs"),
    ):
        if edited is None:
            path.unlink()
        else:
            path.write_text(edited)
        assert checkpoint_main(command) != 0
        assert message in capsys.readouterr().err


def before_the_field(run: Path) -> None:
    """The run's records as the loop wrote them before they named an engine."""
    for generation in (1, 2):
        for role in ("battle", "preview"):
            path = layout.generation_dir(run, generation) / "records" / f"{role}.json"
            record = json.loads(path.read_text())
            del record["simulators"]
            layout.write_json(path, record)
        reseal(run, generation)


def test_a_native_run_from_before_the_field_is_no_evidence_and_says_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    play(run, 2)
    before_the_field(run)
    assert adoption_answer(run)["reasons"] == ["a native generation names no simulator: 1, 2"]
    with pytest.raises(LoopError, match="exported with its adoption answer"):
        export_provenance(run, tmp_path / "x")
    out = tmp_path / "out"
    export_run(run, out, not_for_adoption=True)
    assert classified(capsys, run, *exported(out))["adoption_evidence"] is False


def test_an_export_from_before_the_answer_is_no_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = declared(tmp_path, 2)
    out = tmp_path / "out"
    export_run(run, out, not_for_adoption=True)
    (out / ADOPTION_NAME).unlink()
    records = record_files(out / "records")
    (out / BINDING_NAME).write_bytes(binding_bytes(records, (out / "sources.json").read_bytes()))
    found = classified(capsys, run, *exported(out))
    assert (found["adoption"], found["adoption_evidence"]) == (None, False)


def test_a_difference_is_not_forgotten_with_its_state_file(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    record_check(run, result(run, differs))
    (run / "native" / own_model_check.STATE).unlink()
    reasons = adoption_answer(run)["reasons"]
    assert any(reason.endswith("found a difference: in the event log") for reason in reasons)
    assert any("cannot be trusted" in reason for reason in reasons)


def test_an_edited_declaration_is_seen(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    record_check(run, result(run))
    adoptable(run)
    path = run / "native" / own_model_check.STATE
    path.write_text(path.read_text().replace("119", "118"))
    with pytest.raises(LoopError, match=r"cannot be trusted: .* the state the event log names"):
        adoptable(run)


@pytest.mark.parametrize("name", ["backend-events.jsonl", "native/own-model-check.json"])
def test_the_checkpoint_commands_refuse_a_broken_run_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    run = declared(tmp_path, 2)
    pair = adoption_answer(run)["checkpoints"]
    path = run / name
    path.write_text(path.read_text().replace('"generation":1', '"generation":0', 1))
    command = ["independent", "--run-dir", str(run), "--a", pair[0], "--b", pair[1]]
    code = checkpoint_main(command)
    said = capsys.readouterr()
    if name.startswith("native"):  # the graph still answers; the engine's part says why not
        assert code == 0
        assert json.loads(said.out)["adoption_evidence"] is False
        assert "cannot be trusted" in said.out
    else:
        assert code != 0
        assert said.err.startswith("areneon_ml.checkpoint: ")


def test_a_pruned_run_and_a_slim_copy_get_no_answer(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    record_check(run, result(run))
    adoptable(run)
    # Pruning leaves the newest generation whole, a slim copy does not: neither proves its records.
    for generation, named in ((0, "g000000"), (2, "g000002")):
        assert prune_generation(layout.generation_dir(run, generation)) > 0
        with pytest.raises(layout.RunDirError, match=f"{named}: its files differ"):
            adoptable(run, 1)
        with pytest.raises(layout.RunDirError, match=f"{named}: its files differ"):
            export_run(run, tmp_path / "out", mark_refused=True)
        assert not (tmp_path / "out").exists()
