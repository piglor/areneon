"""The check of a run's native engine with the run's own model: declared, recorded, and enforced by
the driver at its deadline. The play is a stand-in, and so are the rule's numbers (a check from
generation 1 on, due by the end of generation 2)."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_admission import fresh_seed
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_contracts.native_check_result import (
    NativeCheckResultError,
    native_check_result_text,
)
from areneon_ml.learner.config import RunConfig
from areneon_ml.loop import layout, own_model_check
from areneon_ml.loop.__main__ import main
from areneon_ml.loop.backend_events import append_aborted, read_run_log
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_check_rule import load_native_check_rule
from areneon_ml.loop.native_run import NativeRun, recover_aborted
from areneon_ml.loop.own_model_check import (
    OwnModelCheckError,
    declare_check,
    drop_check,
    mode_event,
    open_declaration,
    record_check,
    unaccounted,
)
from areneon_ml.loop.pair_identity import PairIdentityError, pair_identity
from areneon_ml.loop.play import NodePlayer, PlayError, PlayRequest
from areneon_ml.loop.prune import prune_generation
from areneon_ml.loop.switch_backend import SwitchError, switch_backend
from areneon_ml.private.owner_session import OwnerSessionError

from tests.ml.learner.support import edited_config
from tests.ml.loop.support import make_loop
from tests.ml.loop.test_native_records import BACKEND, Counts, natively
from tests.ml.loop.test_native_run import NativePlayer as Standing
from tests.ml.loop.test_native_run import next_event
from tests.ml.loop.test_private_class import PrivatePlayer
from tests.ml.private.test_private_root import root

RULE: dict[str, Any] = {
    "schema_version": 1,
    "max_refused_block_ppm": 10_000,
    "check_2": {
        "min_generation": 1,
        "deadline_generation": 2,
        "min_steps": 100,
        "min_class_steps": 5,
        "max_extra_steps": 50,
        "max_differences": 0,
    },
    "battle_ranges": {"check_2": {"first": 100, "last": 199}},
}
SAMPLE = (
    Path(__file__).resolve().parents[3]
    / "fixtures/contracts/v1/native-check-result/valid/closed-only.json"
)


@pytest.fixture(autouse=True)
def rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(own_model_check, "load_native_check_rule", lambda: RULE)


class Player(Counts, Standing):
    """Answers like the play script and plays every game where the run's standing says."""

    def __init__(self, config: RunConfig) -> None:
        super().__init__([0] * 9)
        self.config = config

    def play(self, request: PlayRequest) -> None:
        assert request.native is not None
        events = json.loads(request.native.state_path.read_text())["events"]
        modes = [event["backend_mode"] for event in events if event["kind"] == "mode"]
        native = not modes or modes[-1] == "native"
        self.native_games[request.generation - 1] = 2 if native else 0
        super().play(request)
        summary = layout.read_json(request.native.summary_path)
        summary["tensor_audit"] = {"mode": "full", "checked": 9, "mismatched": 0, "ms": 1}
        layout.write_json(request.native.summary_path, summary)

    def revocation(self, state_path: Path, result: Path, at: int) -> dict[str, Any]:
        """Like the Node side: the ledger event and a taint of what was committed."""
        state = json.loads(state_path.read_text())
        entities = {e["id"] for e in json.loads(result.read_text())["differing_entities"]}
        generation = state["last_committed"] + 1
        events: list[dict[str, Any]] = list(state["events"])
        add = {"at": at, "cause": "check_difference"}
        events.append(next_event(events, generation, kind="ledger", admission_hash="d" * 64, **add))
        hit = [c["generation"] for c in state["committed"] if entities & set(c["entities"])]
        if hit:
            events.append(next_event(events, generation, kind="taint", generations=hit, **add))
        new = events[len(state["events"]) :]
        return {"aborted": True, "events": new, "ledger_delta": {"marker": "delta"}}


CONFIG = edited_config(natively)


def play(run: Path, generations: int, config: RunConfig = CONFIG) -> list[str]:
    """Play on to a generation; per generation played, where its games were."""
    player = Player(config)
    loop = make_loop(run, config, player)
    loop.native = NativeRun(ledger={"marker": "ledger"}, routing={"routing_format": 2}, wave=True)
    before = layout.latest_complete(run) if run.exists() else None
    loop.run(generations)
    first = 0 if before is None else before.generation
    return ["native" if n else "showdown" for n in player.native_games[first:generations]]


def causes(run: Path) -> list[str]:
    return [e["cause"] for e in read_run_log(run) if e["kind"] == "mode"]


def result(
    run: Path,
    edit: Callable[[dict[str, Any]], None] | None = None,
    *,
    allow_private: bool = False,
) -> Path:
    """The campaign's file for the run's generation 1 on battles 100 to 119."""
    identity = pair_identity(run, 1, None, allow_private=allow_private)
    record = layout.read_json(layout.generation_dir(run, 1) / "records" / "battle.json")
    found: dict[str, Any] = json.loads(SAMPLE.read_text())
    found["engine"] = {
        **{key: BACKEND[key] for key in ("backend_commit", "backend_format", "admission_hash")},
        "showdown_commit": record["manifest"]["showdown_commit"],
    }
    found["checkpoint"] = {
        "generation": 1,
        **identity["checkpoints"],
        **{key: identity[key] for key in ("policy_id", "run_config_hash", "encoder_version")},
    }
    found["corpus"] |= {
        "first_index": 100,
        "declared_last_index": 119,
        "last_index": 119,
        "rule_hash": sha256_hex(jcs(RULE)),
        "campaign_seed": fresh_seed(str(BACKEND["backend_commit"]), 1),
    }
    found["closed"] = {"battles": 20, "steps": 200}
    found["classes"] = [{"id": "redirection", "steps": 9}]
    found["unplayable"] = []
    if edit is not None:
        edit(found)
    path = run.parent / "result.json"
    path.write_text(native_check_result_text(found), encoding="utf-8")
    return path


def differs(found: dict[str, Any]) -> None:
    found["differing_battles"] = 1
    found["differences"] = [
        {"index": 104, "step": 3, "mode": "natural", "kind": "state", "seat": None}
    ]
    found["differing_entities"] = [{"id": "species:x", "battles": 1, "first_index": 104}]


def declare(run: Path, generation: int, first: int, last: int) -> dict[str, Any]:
    """With the campaign the sample result names."""
    return declare_check(
        run, generation, (first, last), campaign_commit="9" * 40, team_dataset_hash="c" * 64
    )


def declared(tmp_path: Path, generations: int = 1) -> Path:
    run = tmp_path / "run"
    play(run, generations)
    declare(run, 1, 100, 119)
    return run


# -- the deadline --------------------------------------------------------------------------------


def test_a_pass_in_time_keeps_the_run_native_and_goes_into_its_records(tmp_path: Path) -> None:
    run = declared(tmp_path)
    out = record_check(run, result(run))
    assert (out["found"], out["overdue"]) == ("pass", False)
    assert play(run, 4) == ["native"] * 3
    assert causes(run) == []
    first, last = (
        layout.read_json(layout.generation_dir(run, g) / "records" / "battle.json") for g in (1, 4)
    )
    assert "own_model_check" not in first["simulators"][0]
    check = last["simulators"][0]["own_model_check"]
    assert (check["result_hash"], check["generation"]) == (out["result_hash"], 1)
    assert (check["battles"], check["steps"]) == (20, 200)


def test_a_pass_is_recorded_after_the_games_of_its_generation_were_deleted(tmp_path: Path) -> None:
    run = declared(tmp_path, 2)
    passed = result(run)
    assert prune_generation(layout.generation_dir(run, 1)) > 0
    with pytest.raises(PairIdentityError):
        pair_identity(run, 1, None)
    assert record_check(run, passed)["found"] == "pass"
    # Any other file that is gone still counts.
    (layout.generation_dir(run, 1) / "records" / "preview.json").unlink()
    with pytest.raises(PairIdentityError):
        pair_identity(run, 1, None, allow_pruned=True)


def test_without_a_result_the_run_goes_to_showdown_after_the_deadline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    assert play(run, 4) == ["native", "native", "showdown", "showdown"]
    assert causes(run) == ["check_overdue"]
    assert capsys.readouterr().err.count("is overdue") == 1


def test_a_resume_across_the_deadline_does_the_same(tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert play(run, 2) == ["native", "native"]
    assert causes(run) == []
    assert play(run, 3) == ["showdown"]
    assert play(run, 4) == ["showdown"]
    assert causes(run) == ["check_overdue"]


def test_a_late_pass_lets_the_owner_switch_back_and_nobody_else(tmp_path: Path) -> None:
    run = declared(tmp_path, 3)
    with pytest.raises(SwitchError, match="no pass is recorded"):
        switch_backend(run, "native", 25152)
    assert record_check(run, result(run))["overdue"] is True
    assert play(run, 4) == ["showdown"]  # a pass alone changes nothing
    with pytest.raises(SwitchError, match="give --journal"):
        switch_backend(run, "native", None)
    switch_backend(run, "native", 25152)
    assert play(run, 6) == ["native", "native"]
    assert causes(run) == ["check_overdue", "owner_decision"]


def test_a_run_that_was_on_showdown_at_the_deadline_needs_a_pass_too(tmp_path: Path) -> None:
    run = tmp_path / "run"
    play(run, 1)
    switch_backend(run, "showdown", None)
    assert play(run, 3) == ["showdown", "showdown"]
    assert causes(run) == ["operator_off", "check_overdue"]
    with pytest.raises(SwitchError, match="no pass is recorded"):
        switch_backend(run, "native", 25152)


def test_a_revocation_during_the_run_does_not_void_a_pass(tmp_path: Path) -> None:
    run = declared(tmp_path)
    # The stand-in's generation 1 revised the ledger: the result names the one the run began with.
    assert any(event["kind"] == "ledger" for event in read_run_log(run))
    assert record_check(run, result(run))["found"] == "pass"


# -- a difference --------------------------------------------------------------------------------


def test_a_difference_moves_the_run_to_showdown_for_good(tmp_path: Path) -> None:
    run = declared(tmp_path)
    assert record_check(run, result(run, differs))["found"] == "difference"
    assert causes(run) == ["check_difference"]
    assert play(run, 4) == ["showdown"] * 3
    assert causes(run) == ["check_difference"]  # not overdue on top of it
    with pytest.raises(SwitchError, match="stays on Showdown"):
        switch_backend(run, "native", 25152)
    with pytest.raises(OwnModelCheckError, match="no later result lifts it"):
        record_check(run, result(run))


def test_the_driver_revokes_and_taints_what_the_difference_named_once(tmp_path: Path) -> None:
    run = declared(tmp_path)
    record_check(run, result(run, differs))
    play(run, 2)
    logged = [(e["kind"], e["cause"]) for e in read_run_log(run)][-3:]
    assert logged == [(kind, "check_difference") for kind in ("mode", "ledger", "taint")]
    assert read_run_log(run)[-1]["generations"] == [1]  # the last committed one held it too
    before = read_run_log(run)
    play(run, 3)
    assert read_run_log(run) == before
    delta = json.loads((run / "native" / "ledger-delta.json").read_text())
    assert delta == {"after_seq": len(before), "delta": {"marker": "delta"}}


def test_a_crash_after_the_revocation_was_worked_out_is_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = declared(tmp_path)
    record_check(run, result(run, differs))
    from_driver = "areneon_ml.loop.driver.recover_aborted"
    calls: list[int] = []

    def crash(run_dir: Path) -> int:
        calls.append(1)
        return (
            recover_aborted(run_dir) if len(calls) == 1 else 1 // 0
        )  # the second is the revocation's

    with monkeypatch.context() as patch:
        patch.setattr(from_driver, crash)
        with pytest.raises(ZeroDivisionError):
            play(run, 2)
    play(run, 2)
    kinds = [e["kind"] for e in read_run_log(run) if e["cause"] == "check_difference"]
    assert kinds == ["mode", "ledger", "taint"]


def test_a_recorded_result_that_was_changed_or_lost_stops_the_run(tmp_path: Path) -> None:
    run = declared(tmp_path)
    record_check(run, result(run, differs))
    kept = run / "native" / own_model_check.RESULT
    kept.write_text(kept.read_text().replace('"step":3', '"step":4'))
    with pytest.raises(LoopError, match="is not the recorded result"):
        play(run, 2)
    kept.unlink()
    with pytest.raises(LoopError, match="cannot be read"):
        play(run, 2)


def test_a_play_side_that_cannot_revoke_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = declared(tmp_path)
    record_check(run, result(run, differs))
    monkeypatch.setattr(Player, "revocation", None)
    with pytest.raises(LoopError, match="cannot revoke"):
        play(run, 2)


def test_a_difference_counts_in_a_campaign_that_was_cut_short(tmp_path: Path) -> None:
    run = declared(tmp_path)

    def short(found: dict[str, Any]) -> None:
        differs(found)
        found["closed"]["steps"] = 20
        found["classes"] = [{"id": "redirection", "steps": 0}]

    assert record_check(run, result(run, short))["found"] == "difference"


def test_a_later_difference_beats_a_recorded_pass(tmp_path: Path) -> None:
    run = declared(tmp_path)
    record_check(run, result(run))
    assert record_check(run, result(run, differs))["found"] == "difference"
    assert play(run, 2) == ["showdown"]


def crash_at(monkeypatch: pytest.MonkeyPatch, name: str, call: int) -> list[int]:
    """The ``call``-th use of a function of the module ends the process, as far as it goes."""
    real, calls = getattr(own_model_check, name), []

    def crash(*given: Any) -> Any:
        calls.append(1)
        return real(*given) if len(calls) != call else 1 // 0

    monkeypatch.setattr(own_model_check, name, crash)
    return calls


def test_a_crash_before_the_result_is_logged_leaves_it_unrecorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = declared(tmp_path)
    with monkeypatch.context() as patch:
        crash_at(patch, "append_aborted", 1)
        with pytest.raises(ZeroDivisionError):
            record_check(run, result(run, differs))
    assert play(run, 2) == ["native"]
    assert outcomes(run) == [None]
    record_check(run, result(run, differs))
    assert play(run, 3) == ["showdown"]


@pytest.mark.parametrize(("name", "call"), [("settle", 2), ("append_aborted", 2)])
def test_a_crash_after_the_result_is_logged_is_completed_by_the_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, call: int
) -> None:
    run = declared(tmp_path)
    with monkeypatch.context() as patch:
        crash_at(patch, name, call)
        with pytest.raises(ZeroDivisionError):
            record_check(run, result(run, differs))
    assert causes(run) == []
    assert play(run, 2) == ["showdown"]
    assert causes(run) == ["check_difference"]
    assert outcomes(run) == ["difference"]


@pytest.mark.parametrize(
    ("part", "key", "value"),
    [
        ("engine", "backend_commit", "4" * 40),
        ("engine", "showdown_commit", "4" * 40),
        ("engine", "admission_hash", "4" * 64),
        ("engine", "backend_format", 2),
        ("checkpoint", "battle", "4" * 64),
        ("checkpoint", "run_config_hash", "4" * 64),
        ("checkpoint", "encoder_version", "enc1:" + "4" * 64),
        ("checkpoint", "sheet_hash", "4" * 64),
    ],
)
def test_a_result_for_something_else_is_refused(
    tmp_path: Path, part: str, key: str, value: Any
) -> None:
    run = declared(tmp_path)
    # Even one that found a difference: it says nothing about this run.
    for also in (None, differs):

        def edit(found: dict[str, Any], also: Any = also) -> None:
            found[part][key] = value
            if also is not None:
                also(found)

        with pytest.raises(OwnModelCheckError, match=rf"not of this run: {part}\.{key}"):
            record_check(run, result(run, edit))
    assert causes(run) == []


def edits(**corpus: Any) -> Callable[[dict[str, Any]], None]:
    return lambda found: found["corpus"].update(corpus)


@pytest.mark.parametrize(
    ("edit", "refusal"),
    [
        (edits(rule_hash="4" * 64), "no declaration"),
        (edits(campaign_commit="4" * 40), "no declaration"),
        (edits(campaign_seed="4" * 64), "no declaration"),
        (edits(team_dataset_hash="4" * 64), "no declaration"),
        (edits(first_index=101, declared_last_index=120, last_index=120), "no declaration"),
        (lambda f: f["closed"].update(steps=99), "99 compared steps, fewer than 100"),
        (lambda f: f["classes"][0].update(steps=4), "4 steps of class redirection"),
    ],
)
def test_a_result_that_is_no_pass_is_refused_and_changes_nothing(
    tmp_path: Path, edit: Callable[[dict[str, Any]], None], refusal: str
) -> None:
    run = declared(tmp_path)
    with pytest.raises(OwnModelCheckError, match=refusal):
        record_check(run, result(run, edit))
    assert play(run, 3)[-1] == "showdown"  # it counted as none


def test_added_battles_stay_within_the_steps_and_the_range_of_the_rule(tmp_path: Path) -> None:
    run = declared(tmp_path)

    def added(battles: int, steps: int) -> Callable[[dict[str, Any]], None]:
        def edit(found: dict[str, Any]) -> None:
            found["corpus"] |= {"last_index": 119 + battles, "extra_steps": steps}
            found["closed"] = {"battles": 20 + battles, "steps": 200 + steps}

        return edit

    with pytest.raises(OwnModelCheckError, match="51 steps were added, more than 50"):
        record_check(run, result(run, added(5, 51)))
    with pytest.raises(OwnModelCheckError, match="leave the range"):
        record_check(run, result(run, added(81, 50)))
    assert record_check(run, result(run, added(5, 50)))["found"] == "pass"


@pytest.mark.parametrize(
    ("blocks", "missed"),
    [
        ((0, 0), "the model reads the opponent sheet and read none"),
        ((1_000, 11), "11 of 1000 sheet blocks were refused"),
        ((1_000, 10), None),
    ],
)
def test_a_model_that_reads_the_sheet_is_held_to_its_blocks(
    blocks: tuple[int, int], missed: str | None
) -> None:
    found = json.loads(SAMPLE.read_text())
    found["closed"]["steps"], found["classes"] = 200, []
    found["checkpoint"]["sheet_hash"] = "8" * 64
    found["sheet_blocks"] = {"read": blocks[0], "refused": blocks[1]}
    assert own_model_check.shortfalls(found, RULE) == ([] if missed is None else [missed])


def test_a_broken_file_is_refused(tmp_path: Path) -> None:
    run = declared(tmp_path)
    path = result(run)
    path.write_text(path.read_text()[:-20], encoding="utf-8")
    with pytest.raises(NativeCheckResultError):
        record_check(run, path)


def test_the_same_result_twice_is_one_and_another_pass_is_refused(tmp_path: Path) -> None:
    run = declared(tmp_path)
    assert record_check(run, result(run)) == record_check(run, result(run))
    with pytest.raises(OwnModelCheckError, match="another pass"):
        record_check(run, result(run, lambda f: f["closed"].update(steps=201)))


# -- the declaration -----------------------------------------------------------------------------


def test_a_declaration_names_a_committed_model_and_battles_of_its_own(tmp_path: Path) -> None:
    run = tmp_path / "run"
    play(run, 1)
    for generation, first, last, message in (
        (0, 100, 119, "generation 1 or later"),
        (2, 100, 119, "is not committed"),
        (1, 99, 119, "lie in 100 to 199"),
        (1, 100, 200, "lie in 100 to 199"),
        (1, 119, 100, "lie in 100 to 199"),
    ):
        with pytest.raises(OwnModelCheckError, match=message):
            declare(run, generation, first, last)
    declare(run, 1, 100, 119)
    with pytest.raises(OwnModelCheckError, match="battles up to 119 were declared before"):
        declare(run, 1, 110, 130)
    declare(run, 1, 120, 139)  # a second try on fresh battles
    record_check(run, result(run))
    with pytest.raises(OwnModelCheckError, match="a pass is recorded already"):
        declare(run, 1, 140, 159)


def full_tier_arm(raw: dict[str, Any]) -> None:
    natively(raw)
    raw["experiment_arm"] = True


@pytest.mark.parametrize(
    "edit",
    [
        lambda _raw: None,
        lambda raw: natively(raw, tier="provisional"),
        full_tier_arm,
    ],
)
def test_runs_that_need_no_check_are_left_alone(
    tmp_path: Path, edit: Callable[[dict[str, Any]], None]
) -> None:
    config = edited_config(edit)
    run = tmp_path / "run"
    if config.raw["generation"].get("backends"):
        assert play(run, 4, config) == ["native"] * 4
        assert causes(run) == []
    else:
        make_loop(run, config).run(1)
    with pytest.raises(OwnModelCheckError, match="needs no check"):
        declare(run, 1, 100, 119)
    with pytest.raises(OwnModelCheckError, match="holds no run"):
        declare(tmp_path / "absent", 1, 100, 119)


@pytest.mark.parametrize("change", ["edited", "removed", "put there", "no json", "other shape"])
def test_a_state_the_log_does_not_name_stops_the_run_and_is_never_read_as_no_result(
    tmp_path: Path, change: str
) -> None:
    run = declared(tmp_path)
    path = run / "native" / own_model_check.STATE
    message = "is not the state the event log names"
    if change == "edited":
        path.write_text(path.read_text().replace('"last_index":119', '"last_index":118'))
    elif change == "removed":
        path.unlink()
        message = "is missing or cannot be read"
    elif change == "put there":
        run = tmp_path / "other"
        play(run, 1)
        (run / "native" / own_model_check.STATE).write_bytes(path.read_bytes())
    elif change == "no json":
        path.write_text("{")
        message = "is missing or cannot be read"
    else:
        with layout.run_lock(run):
            own_model_check._write(run, {"format": "other"}, "recorded", 1.0)
        message = "own-model-check/1 record"
    with pytest.raises(LoopError, match=message):
        play(run, 2)
    with pytest.raises(OwnModelCheckError, match=message):
        declare(run, 1, 140, 159)


def outcomes(run: Path) -> list[Any]:
    state = json.loads((run / "native" / own_model_check.STATE).read_text())
    return [entry["outcome"] and entry["outcome"]["found"] for entry in state["declared"]]


def test_every_declared_range_is_accounted_for(tmp_path: Path) -> None:
    run = declared(tmp_path)
    assert (outcomes(run), unaccounted(run)) == ([None], ["100 to 119"])
    # A campaign that ran and was too short says so itself.
    with pytest.raises(OwnModelCheckError, match="fewer than 100"):
        record_check(run, result(run, lambda f: f["closed"].update(steps=99)))
    assert (outcomes(run), unaccounted(run)) == (["short"], [])
    declare(run, 1, 120, 139)
    for first, message in ((130, "no declared range starts"), (100, "accounted for already")):
        with pytest.raises(OwnModelCheckError, match=message):
            drop_check(run, first, "crashed", 25300, first)
    for last, message in ((None, "how far"), (119, "lies in 120 to 199"), (200, "lies in 120")):
        with pytest.raises(OwnModelCheckError, match=message):
            drop_check(run, 120, "crashed", 25300, last)
    with pytest.raises(OwnModelCheckError, match="unless it never started"):
        drop_check(run, 120, "never-started", 25300, 125)
    dropped = {"found": "dropped", "why": "crashed", "journal": 25300, "last_index": 145}
    assert drop_check(run, 120, "crashed", 25300, 145)["outcome"] == dropped
    with pytest.raises(OwnModelCheckError, match="battles up to 145 were declared before"):
        declare(run, 1, 140, 159)
    declare(run, 1, 146, 159)
    assert unaccounted(run) == ["146 to 159"]
    # The first campaign was finished after all.
    record_check(run, result(run))
    assert outcomes(run) == ["pass", "dropped", None]


def test_the_open_declaration_of_a_generation_is_read_beside_the_driver(tmp_path: Path) -> None:
    run = tmp_path / "run"
    play(run, 1)
    with pytest.raises(OwnModelCheckError, match="no open declaration names generation 1"):
        open_declaration(run, 1)
    declare(run, 1, 100, 119)
    with layout.run_lock(run):  # the driver's
        found = open_declaration(run, 1)
    assert (found["first_index"], found["last_index"], found["outcome"]) == (100, 119, None)
    with pytest.raises(OwnModelCheckError, match="generation 2"):
        open_declaration(run, 2)
    drop_check(run, 100, "never-started", 25300, None)
    with pytest.raises(OwnModelCheckError, match="no open declaration"):
        open_declaration(run, 1)


def test_a_dropped_range_can_still_find_a_difference_but_never_pass(tmp_path: Path) -> None:
    run = declared(tmp_path)
    drop_check(run, 100, "stopped", 25300, 110)
    with pytest.raises(OwnModelCheckError, match="this range was dropped"):
        record_check(run, result(run))
    record_check(run, result(run, differs))
    assert outcomes(run) == ["difference"]


def test_another_try_starts_above_the_battles_that_were_added(tmp_path: Path) -> None:
    run = declared(tmp_path)

    def added(found: dict[str, Any]) -> None:
        found["corpus"] |= {"last_index": 129, "extra_steps": 20}
        found["closed"] = {"battles": 30, "steps": 99}

    with pytest.raises(OwnModelCheckError, match="fewer than 100"):
        record_check(run, result(run, added))
    with pytest.raises(OwnModelCheckError, match="battles up to 129 were declared before"):
        declare(run, 1, 120, 139)
    declare(run, 1, 130, 149)


@pytest.mark.parametrize(
    ("commit", "dataset", "message"),
    [("9" * 39, "c" * 64, "40 lowercase"), ("9" * 40, "C" * 64, "64 lowercase")],
)
def test_a_declaration_names_its_campaign_in_full(
    tmp_path: Path, commit: str, dataset: str, message: str
) -> None:
    run = tmp_path / "run"
    play(run, 1)
    with pytest.raises(OwnModelCheckError, match=message):
        declare_check(run, 1, (100, 119), campaign_commit=commit, team_dataset_hash=dataset)


def test_a_missing_generation_cannot_be_named_by_a_result(tmp_path: Path) -> None:
    run = declared(tmp_path)
    path = result(run, lambda found: found["checkpoint"].update(generation=7))
    with pytest.raises(OwnModelCheckError, match="generation 7 cannot be read"):
        record_check(run, path)


def test_the_events_continue_whatever_the_log_holds(tmp_path: Path) -> None:
    run = declared(tmp_path)
    with layout.run_lock(run):
        events = read_run_log(run)
        later = events[-1]["at"] + 100
        halt = mode_event(events, 1, "showdown", "canary_failure", later)
        append_aborted(run, [halt])
    record_check(run, result(run, differs), now=lambda: 1.0)  # the clock went back
    assert [event["at"] for event in read_run_log(run)][-3:] == [later] * 3


def test_the_commands_print_what_they_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    play(run, 1)
    capsys.readouterr()
    where = ["--run-dir", str(run)]
    campaign = ["--campaign-commit", "9" * 40, "--team-dataset-hash", "c" * 64]
    declare = ["declare-check", *where, *campaign, "--generation", "1", "--first-index", "100"]
    assert main([*declare, "--last-index", "119"]) == 0
    assert json.loads(capsys.readouterr().out)["last_index"] == 119
    assert main(["record-check", *where, "--result", str(result(run))]) == 0
    assert json.loads(capsys.readouterr().out)["found"] == "pass"
    assert main([*declare, "--last-index", "119"]) != 0
    assert "recorded already" in capsys.readouterr().err


def test_the_play_side_asks_the_bridge_and_refuses_another_answer(tmp_path: Path) -> None:
    node = tmp_path / "node"
    node.write_text(f"#!{sys.executable}\nimport sys\nprint(open(sys.argv[3]).read())\n")
    node.chmod(0o755)
    player = NodePlayer(
        repo=tmp_path,
        node=str(node),
        node_flags=(),
        worker_python="",
        run_dir=tmp_path,
        config_path=tmp_path,
        engine_data=tmp_path,
        encoder_version="",
    )
    state = tmp_path / "state.json"
    state.write_text('{"aborted": true, "events": []}')
    assert player.revocation(state, tmp_path, 5)["events"] == []
    for other in ("[]", '{"aborted": false}'):
        state.write_text(other)
        with pytest.raises(PlayError, match="did not print a revocation"):
            player.revocation(state, tmp_path, 5)


def test_the_committed_rule_asks_for_generation_30_and_ends_at_50() -> None:
    rule = load_native_check_rule()
    assert (rule["check_2"]["min_generation"], rule["check_2"]["deadline_generation"]) == (30, 50)
    assert set(RULE["check_2"]) == set(rule["check_2"])
    assert set(RULE["battle_ranges"]["check_2"]) == set(rule["battle_ranges"]["check_2"])


# -- a run on the owner's teams ------------------------------------------------------------------


class RealTeamsPlayer(PrivatePlayer, Player):
    """The same with the private class."""


def on_the_owners_teams(raw: dict[str, Any]) -> None:
    natively(raw)
    named = {"data_class": "private", "snapshot_hash": "a" * 64, "pool_commitment": "b" * 64}
    raw |= {"lineage_id": "private-x", "private_pool": named | {"share_permille": 100}}
    raw["team_dataset"] = {"path": "data", "dataset_hash": "d" * 64}


def test_the_owner_records_a_pass_of_their_run_and_an_agent_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tests.ml.loop.test_own_model_check.Player", RealTeamsPlayer)
    run = root(tmp_path, name="run")
    play(run, 1, edited_config(on_the_owners_teams))
    declare(run, 1, 100, 119)
    with pytest.raises(PairIdentityError, match="synthetic, public-lineage"):
        pair_identity(run, 1, None)
    file = result(run, allow_private=True)
    monkeypatch.setenv("CLAUDECODE", "1")
    with pytest.raises(OwnerSessionError, match="agent"):
        record_check(run, file)
    assert own_model_check.unaccounted(run)
    monkeypatch.setattr(own_model_check, "assert_owner_start", lambda *_: None)
    assert record_check(run, file)["found"] == "pass"
