"""The start of a run on the owner's teams: their permit, its place, the engines, and its stops."""

from __future__ import annotations

import json
import shutil
import stat
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.loop import run_limits as rl
from areneon_ml.loop import watchdog
from areneon_ml.private import engine_comparison, start_permit
from areneon_ml.private.owner_session import OwnerSessionError, assert_owner_session

from scripts import sheet_experiment as experiment
from scripts import start_run
from tests.ml.loop import test_run_limits, test_watchdog
from tests.ml.loop.test_run_limits import CONFIG, LEDGER, codes, limits, write
from tests.ml.private import test_start_permit as permit
from tests.ml.private.test_owner_session import session
from tests.scripts import test_production_run as production

# The fixtures of these files.
public_start = test_run_limits.start
run_dir = permit.run_dir
host = test_watchdog.host
declared_root = production.root

RAW: dict[str, Any] = CONFIG | permit.RAW
RAW |= {"generation": CONFIG["generation"] | permit.RAW["generation"], "lineage_id": "private-a"}
RAW["team_dataset"] = {"path": "data", "dataset_hash": "d" * 64}
GOOD = {
    "battles": 10_000,
    "steps": 9,
    "differing_battles": 0,
    "teams": {"compared": 4, "not_admitted": 0},
}


def compared(run_dir: Path, start: rl.Start, **report: Any) -> None:
    teams = start_permit.teams_sha256(RAW, run_dir)
    of = engine_comparison.facts(RAW, teams, start.head, LEDGER)
    write(run_dir / engine_comparison.FILE, engine_comparison.record(of, GOOD | report))


@pytest.fixture
def start(run_dir: Path, public_start: rl.Start, monkeypatch: pytest.MonkeyPatch) -> rl.Start:
    """A start with everything it needs."""
    monkeypatch.setattr(permit, "RAW", RAW)
    permit.teams_file(run_dir).write_text("stand-in")
    permit.give(run_dir)
    made = replace(
        public_start,
        limits=limits(public_start.repo, real_teams=True),
        config=write(run_dir / "config.json", RAW),
        run_dir=run_dir,
    )
    compared(run_dir, made)
    return made


def test_the_owners_run_starts_with_all_it_needs(start: rl.Start) -> None:
    rl.preflight(start)
    assert start.limits.hash != limits(start.repo).hash


def test_the_limits_say_which_kind_of_run_it_is(start: rl.Start) -> None:
    assert codes(replace(start, limits=limits(start.repo))) == ("private_run",)
    changes: tuple[dict[str, Any], ...] = (
        {"private_pool": None},
        {"private_pool": None, "public_teams": {}},
    )
    for change in changes:
        write(start.config, RAW | change)
        assert codes(start) == ("real_teams_other",)


def test_without_a_permit_nothing_starts_in_the_owners_terminal_either(
    start: rl.Start, run_dir: Path
) -> None:
    permit.permit_file(run_dir).unlink()
    with pytest.raises(rl.PreflightError, match="no start permit") as caught:
        rl.preflight(start)
    assert caught.value.codes == ("owner_start",)


def test_an_agents_session_is_refused_with_everything_there(
    start: rl.Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rl, "teams_sha256", lambda *_: pytest.fail("read the team file"))
    assert codes(replace(start, environ={"CLAUDECODE": "1"})) == ("owner_start",)


def test_an_agents_permit_does_not_reach_past_the_last_round_of_the_yes(
    start: rl.Start, run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("areneon_ml.private.session_limits.card_names", lambda: ["NVIDIA L4"])
    permit.give(run_dir, limits={"gpu": "L4", "last_round": start.generations})
    rl.preflight(start)
    permit.give(run_dir, limits={"gpu": "L4", "last_round": start.generations - 1})
    assert codes(start) == ("owner_start",)


def test_a_place_that_is_not_private_is_refused(start: rl.Start, run_dir: Path) -> None:
    elsewhere = write(start.repo / "elsewhere.json", RAW)
    assert codes(replace(start, config=elsewhere)) == ("private_place",)
    assert codes(replace(start, run_dir=None)) == ("private_place",)
    run_dir.chmod(0o755)
    assert codes(start) == ("private_place",)


@pytest.mark.parametrize("report", [{"battles": 9_999}, {"differing_battles": 1}])
def test_a_short_or_failed_comparison_is_none(
    start: rl.Start, run_dir: Path, report: dict[str, Any]
) -> None:
    compared(run_dir, start, **report)
    assert codes(start) == ("engines_not_compared",)


def test_a_comparison_of_something_else_is_none(start: rl.Start, run_dir: Path) -> None:
    file = run_dir / engine_comparison.FILE
    good = json.loads(file.read_text())
    for name in ("run_config_hash", "training_teams_sha256", "commit", "ledger_hash", "format"):
        write(file, good | {name: "x"})
        assert codes(start) == ("engines_not_compared",), name
    for text in ("[]", "{", json.dumps(good | {"battles": True})):
        file.write_text(text)
        assert codes(start) == ("engines_not_compared",)
    file.unlink()
    assert codes(start) == ("engines_not_compared",)


def test_a_comparison_keeps_numbers_only() -> None:
    kept = engine_comparison.record({}, GOOD | {"first_differences": ["Pikachu"]})
    assert "Pikachu" not in str(kept)
    with pytest.raises(ValueError, match="whole numbers"):
        engine_comparison.record({}, GOOD | {"steps": "Pikachu"})


def test_a_config_that_does_not_say_its_teams_is_refused(start: rl.Start, run_dir: Path) -> None:
    raw = RAW | {"team_dataset": {"path": "data"}}
    write(start.config, raw)
    permit.give(run_dir, run_config_hash=sha256_hex(jcs(raw)))
    assert codes(start) == ("config_unreadable",)


# ---- after a stop ----


def stopped(run_dir: Path) -> Path:
    write(run_dir / "run-config.json", RAW)
    folder = run_dir.with_name("run.watch")
    write(folder / "stop.json", {"format": "run-stop/1", "cause": "forfeits"})
    return folder


def accept(run_dir: Path) -> int:
    return start_run.main(["--accept-stop", "1", "--run-dir", str(run_dir)])


def test_a_stop_before_the_run_began_waits_for_its_config(
    start: rl.Start,
    run_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "areneon_ml.private.start_permit.assert_owner_session",
        lambda *_, **__: (_ for _ in ()).throw(OwnerSessionError("not_a_terminal")),
    )
    folder = stopped(run_dir)
    (run_dir / "run-config.json").unlink()
    permit.give(run_dir, accepts_stop=1)
    assert accept(run_dir) == 2
    assert "--config" in capsys.readouterr().err
    assert (folder / "stop.json").exists()
    start_run.accept_stop(start.repo, run_dir, 1, start.config)
    assert json.loads((folder / "accepted-stop-1.json").read_text())[rl.BY_OWNER] is True
    rl.preflight(start)


def test_a_stop_is_accepted_with_the_owners_permit_for_it(
    start: rl.Start,
    run_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "areneon_ml.private.start_permit.assert_owner_session",
        lambda *_, **__: (_ for _ in ()).throw(OwnerSessionError("not_a_terminal")),
    )
    folder = stopped(run_dir)
    assert accept(run_dir) == 2
    assert "does not accept this stop" in capsys.readouterr().err
    assert (folder / "stop.json").exists()
    permit.give(run_dir, accepts_stop=2)
    assert accept(run_dir) == 2
    permit.give(run_dir, accepts_stop=1)
    assert accept(run_dir) == 0
    kept = json.loads((folder / "accepted-stop-1.json").read_text())
    assert kept == {"format": "run-stop/1", "cause": "forfeits", rl.BY_OWNER: True}
    rl.preflight(start)


def test_an_agent_accepts_no_stop(
    start: rl.Start, run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")
    folder = stopped(run_dir)
    permit.give(run_dir, accepts_stop=1)
    assert accept(run_dir) == 2
    assert (folder / "stop.json").exists()


def test_a_stop_renamed_by_hand_is_not_accepted(start: rl.Start, run_dir: Path) -> None:
    folder = stopped(run_dir)
    (folder / "stop.json").rename(folder / "accepted-stop-1.json")
    assert codes(start) == ("stop_without_owner",)
    (folder / "accepted-stop-1.json").write_text("{")
    assert codes(start) == ("stop_without_owner",)


# ---- the watchdog's own words ----


def test_the_watchdog_of_such_a_run_repeats_no_word_of_it(
    host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(watchdog, "preflight", lambda _: None)
    limits(host, collapse_generations=[9], max_unpushed_generations=9, real_teams=True)
    test_watchdog.faults(host, (1, 0))
    assert test_watchdog.start(host, "--forfeit-at", "0") == 0
    log, state = test_watchdog.watched(host)
    assert "a helper hangs" not in log + json.dumps(state) + "".join(capsys.readouterr())
    assert watchdog.KEPT_BACK in log
    for path in (host / "run.watch", *(host / "run.watch").iterdir()):
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0, path.name


def test_a_run_that_no_bucket_takes_plays_on_with_the_limits_of_its_declaration(
    host: Path, declared_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More generations than a public run may have that no push confirmed."""
    path = production.mixed(declared_root, production.REAL)
    # The committed declaration is what the permit takes this very config by.
    assert start_permit.is_production(json.loads(path.read_text()))
    declared = json.loads(path.with_name(f"limits-{path.stem}.json").read_text())
    public = experiment.limits("a", 1, declared["max_generations"], 1)
    few = public["max_unpushed_generations"]
    monkeypatch.setattr(watchdog, "preflight", lambda _: None)
    play = ("--forfeit-at", "0", "--generations", str(few + 2))
    for unpushed, code in ((declared["max_unpushed_generations"], 0), (few, watchdog.EXIT_STOPPED)):
        limits(host, collapse_generations=[9], max_unpushed_generations=unpushed, real_teams=True)
        assert test_watchdog.start(host, *play) == code
        log, _ = test_watchdog.watched(host)
        assert ("backlog" in log) == (code != 0)
        if code == 0:
            assert (host / f"run/generations/g{few + 2:06d}").is_dir()
            shutil.rmtree(host / "run")
            shutil.rmtree(host / "run.watch")
    assert "bring its files home" in log
    assert "run-archive" not in log


def test_the_owners_terminal_accepts_a_stop_too(
    start: rl.Start, run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = session()
    monkeypatch.setattr(
        "areneon_ml.private.start_permit.assert_owner_session",
        lambda *_, **__: assert_owner_session(owner),
    )
    stopped(run_dir)
    assert accept(run_dir) == 0
