"""The command that says whether a pair may be adopted, as far as its engine goes, on runs the
driver played (the play and the rule's numbers are stand-ins)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.checkpoint.provenance import ProvenanceError
from areneon_ml.loop import layout, own_model_check
from areneon_ml.loop.__main__ import main
from areneon_ml.loop.adoption import adoptable
from areneon_ml.loop.backend_events import append_aborted, read_run_log
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.own_model_check import record_check
from areneon_ml.regulation import ACTIVE_FORMAT

from tests.ml.learner.support import edited_config
from tests.ml.loop.support import make_loop
from tests.ml.loop.test_native_records import natively
from tests.ml.loop.test_native_run import next_event
from tests.ml.loop.test_own_model_check import RULE, declared, differs, play, result


@pytest.fixture(autouse=True)
def rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(own_model_check, "load_native_check_rule", lambda: RULE)


def test_a_native_pair_is_adoptable_only_after_the_check_has_passed(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    with pytest.raises(ProvenanceError, match="without a passed check of the engine"):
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
    assert adoptable(run) == {
        "generation": 1,
        "checkpoints": sorted(manifest["checkpoints"].values()),
        "native": False,
        "adoptable": True,
    }
    assert adoptable(run, 0)["generation"] == 0


def test_a_recorded_difference_refuses_before_the_driver_has_tainted_anything(
    tmp_path: Path,
) -> None:
    run = declared(tmp_path, 2)
    record_check(run, result(run))
    record_check(run, result(run, differs))
    for generation in (1, 2):
        with pytest.raises(LoopError, match="found a difference: not adoptable"):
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
        with pytest.raises(ProvenanceError, match="uncleared taint"):
            adoptable(run, generation)


def test_a_provisional_ledger_is_refused_whatever_else_holds(tmp_path: Path) -> None:
    def provisional(raw: dict[str, Any]) -> None:
        natively(raw, tier="provisional")

    run = tmp_path / "run"
    play(run, 1, edited_config(provisional))
    with pytest.raises(ProvenanceError, match="provisional-tier native simulator"):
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


def test_a_population_has_no_single_pair() -> None:
    root = Path(__file__).resolve().parents[3] / "fixtures" / "loop" / ACTIVE_FORMAT
    with pytest.raises(LoopError, match="reads a single lineage"):
        adoptable(root / "population-run")
