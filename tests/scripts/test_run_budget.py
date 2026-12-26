"""scripts/run_budget.py: the money and the hours of a whole experiment, on all its machines."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from scripts import run_budget as rb
from scripts import run_status, start_run

ROOT = Path(__file__).resolve().parents[2]
NOW = 2_000_000_000.0
#: Made up, as every amount here: the real ones are in a file that git never sees.
LIMITS: dict[str, Any] = {
    "format": "experiment-budget/1",
    "note": "made up, and long enough to be a random text",
    "usd": 77,
    "hours": 130,
    "ask_above_usd": 44,
    "warn_permille": 900,
    "games": 2304,
    "generations": 40,
    "seeds": 2,
}
FIRST, OTHER = "sheet-experiment-control-a", "sheet-experiment-sheet-a"
DECLARED: dict[str, Any] = {
    "generations": 40,
    "run_config_hashes": {FIRST: "a", OTHER: "b"},
    "max_hours": {FIRST: 30, OTHER: 30},
    "limits": {FIRST: {"max_hours": 30, "kl_ppm": 5}, OTHER: {"max_hours": 30, "kl_ppm": 5}},
    "start_settings": {"--native-play": "a-card"},
    "order": {"first": FIRST, "alone_up_to": 12},
    "budget": {
        "limits_hash": hashlib.sha256(json.dumps(LIMITS).encode()).hexdigest(),
        "price": 0.5,
        "trial_machine": {"id": 1, "hours": 4.0},
    },
}


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A machine that was set up ten hours ago, after a trial on another one."""
    set_up(tmp_path, 10)
    write(tmp_path / rb.BUDGET, LIMITS)
    write(tmp_path / rb.DECLARATION, DECLARED)
    write(tmp_path / "limits.json", {"kl_ppm": 5, "max_hours": 30})
    return tmp_path


def set_up(root: Path, hours: float) -> int:
    made = root / ".git/description"
    made.parent.mkdir(exist_ok=True)
    made.touch()
    os.utime(made, (NOW - hours * 3600, NOW - hours * 3600))
    return int(NOW - hours * 3600)


def started(root: Path, key: str = FIRST, booted: float | None = None) -> tuple[str, str]:
    declared = json.loads((root / rb.DECLARATION).read_text())
    run = root / run_status.RUNS / key
    return rb.check_start(root, declared, key, root / "limits.json", run, NOW, booted)


def played(root: Path, key: str, generation: int, **state: Any) -> Path:
    (root / run_status.RUNS / key / f"generations/g{generation:06d}").mkdir(parents=True)
    known = {"used_seconds": 0, "started": {}}
    return write(root / run_status.RUNS / f"{key}.watch/watch.json", known | state)


def test_the_limits_are_in_a_file_that_git_never_sees() -> None:
    assert rb.BUDGET.startswith(".tmp/")
    assert ".tmp/" in (ROOT / ".gitignore").read_text().splitlines()


@pytest.mark.parametrize(
    "change",
    [
        {"format": "other/1"},
        {"usd": None},
        {"usd": 0},
        {"usd": True},
        {"hours": "130"},
        {"hours": float("inf")},
        {"ask_above_usd": 78},  # above the whole
        {"warn_permille": 1001},
        {"seeds": 1.5},
        {"games": -1},
        {"more": 1},
        {"note": None},
        {"note": "short: the amounts could be guessed"[:31]},
    ],
)
def test_limits_that_are_missing_or_malformed_are_refused_without_a_value(
    root: Path, change: dict[str, Any]
) -> None:
    write(root / rb.BUDGET, LIMITS | change)
    with pytest.raises(rb.OverBudget, match="is not an experiment-budget/1 file") as refused:
        started(root)
    assert not any(str(value) in str(refused.value) for value in (77, 78, 130, 44))
    for text in ("{", "[]", "[" * 100_000):
        (root / rb.BUDGET).write_text(text)
        with pytest.raises(rb.OverBudget, match="is not an experiment-budget/1 file"):
            started(root)
    (root / rb.BUDGET).unlink()
    with pytest.raises(rb.OverBudget, match=r"is not here.*private.*copy it"):
        started(root)


def test_a_declaration_without_the_hash_of_its_limits_is_refused(root: Path) -> None:
    declared = json.loads(json.dumps(DECLARED))
    del declared["budget"]["limits_hash"]
    write(root / rb.DECLARATION, declared)
    with pytest.raises(rb.OverBudget, match="not the ones the declaration was written with"):
        started(root)


def test_other_limits_than_the_declared_ones_are_refused(root: Path) -> None:
    write(root / rb.BUDGET, LIMITS | {"hours": 131})
    with pytest.raises(rb.OverBudget, match="not the ones the declaration was written with"):
        started(root)


def test_a_start_that_fits_says_so_without_an_amount_and_tells_the_watchdog(root: Path) -> None:
    said, words = started(root)
    # Ten hours here since the setup, four on the trial's machine; the run may take thirty.
    assert "budget: 10% used" in said
    assert "at most 30.0 h more" in said
    assert said.count("%") == 1  # two shares beside hours would tell the whole
    assert not any(amount in said for amount in ("77", "130", "44", "USD"))
    assert json.loads(words) == {
        "before_hours": 4.0,
        "hours": 130.0,
        "since_unix": int(NOW - 36_000),
        "warn_permille": 900,
    }


@pytest.mark.parametrize(("hours", "fits"), [(96.0, True), (96.1, False)])
def test_idle_hours_count_and_a_run_that_does_not_fit_is_refused(
    root: Path, hours: float, fits: bool
) -> None:
    set_up(root, hours)
    if fits:
        assert "at most 30.0 h more" in started(root)[0]
        return
    with pytest.raises(rb.OverBudget, match=r"30\.0 h more, which is more than is left"):
        started(root)


def test_the_hours_before_the_setup_count_when_the_machine_ran(root: Path) -> None:
    assert "18% used" in started(root, booted=NOW - 72_000)[0]


def test_the_trial_counts_once_on_its_own_machine(root: Path) -> None:
    declared = json.loads(json.dumps(DECLARED))
    declared["budget"]["trial_machine"]["id"] = set_up(root, 10)
    write(root / rb.DECLARATION, declared)
    assert "budget: 7% used" in started(root)[0]


def test_a_dear_machine_reaches_the_money_before_the_hours(root: Path) -> None:
    declared = json.loads(json.dumps(DECLARED))
    declared["budget"]["price"] = 2.5
    write(root / rb.DECLARATION, declared)
    with pytest.raises(rb.OverBudget, match="more than is left"):
        started(root)


def test_a_run_that_goes_on_needs_only_the_rest_of_its_hours(root: Path) -> None:
    set_up(root, 120)
    played(root, FIRST, 38, used_seconds=26 * 3600)
    assert "at most 4.0 h more" in started(root)[0]


def test_a_finished_run_needs_none(root: Path) -> None:
    set_up(root, 200)
    played(root, FIRST, 40, used_seconds=26 * 3600)
    assert "at most 0.0 h more" in started(root)[0]


def test_a_run_from_another_machine_needs_the_hours_of_that_machine(root: Path) -> None:
    state = played(root, FIRST, 5, used_seconds=3600)
    pulled = json.loads(state.read_text())
    del pulled["started"]
    state.write_text(json.dumps(pulled))
    with pytest.raises(rb.OverBudget, match="sheet_experiment elsewhere --hours"):
        started(root)
    rb.write_elsewhere(root, 50.0)
    assert "46% used" in started(root)[0]


@pytest.mark.parametrize("text", ["{", "[]", '{"hours": -1}', '{"hours": "x"}', "{}"])
def test_hours_that_cannot_be_read_are_not_taken_for_none(root: Path, text: str) -> None:
    (root / rb.ELSEWHERE).write_text(text)
    with pytest.raises(rb.OverBudget, match="hours of the other machines cannot be read"):
        started(root)


@pytest.mark.parametrize("generation", [None, 11, 12])
def test_the_first_run_is_alone_up_to_its_generation(root: Path, generation: int | None) -> None:
    if generation is not None:
        played(root, FIRST, generation)
    if generation == 12:
        assert "at most 30.0 h more" in started(root, OTHER)[0]
        return
    with pytest.raises(rb.OverBudget, match=f"{FIRST} plays alone up to generation 12"):
        started(root, OTHER)


def test_a_later_run_goes_on_on_a_machine_that_never_had_the_first(root: Path) -> None:
    played(root, OTHER, 5, used_seconds=3600)
    rb.write_elsewhere(root, 50.0)
    assert "at most 29.0 h more" in started(root, OTHER)[0]


def test_the_hours_can_be_written_down_before_the_inputs_are_there(tmp_path: Path) -> None:
    rb.write_elsewhere(tmp_path, 50.0)
    assert json.loads((tmp_path / rb.ELSEWHERE).read_text()) == {"hours": 50.0}


def test_no_other_run_starts_beside_an_open_stop_of_the_first(root: Path) -> None:
    played(root, FIRST, 12)
    stop = write(root / run_status.RUNS / f"{FIRST}.watch/stop.json", {"cause": "collapse"})
    with pytest.raises(rb.OverBudget, match=f"{FIRST} has an open stop"):
        started(root, OTHER)
    stop.rename(stop.with_name("accepted-stop-1.json"))
    started(root, OTHER)


@pytest.mark.parametrize("going", [False, True])
@pytest.mark.parametrize(("stopped", "key"), [(FIRST, OTHER), (OTHER, FIRST)])
def test_an_open_stop_of_any_run_holds_every_other_one_back(
    root: Path, stopped: str, key: str, going: bool
) -> None:
    played(root, stopped, 12)
    if going:  # also one that has begun long ago
        played(root, key, 13)
    stop = write(root / run_status.RUNS / f"{stopped}.watch/stop.json", {"cause": "disk"})
    with pytest.raises(rb.OverBudget, match=f"{stopped} has an open stop") as refused:
        started(root, key)
    # Two runs can stop together: the way out accepts this stop without a start of its run.
    way = f"scripts.start_run --accept-stop 1 --run-dir {root / run_status.RUNS / stopped}"
    assert str(refused.value).endswith(way)
    (root / run_status.RUNS / f"{stopped}.watch/accepted-stop-1.json").write_text("{}")
    with pytest.raises(rb.OverBudget, match=" --accept-stop 2 "):
        started(root, key)
    started(root, stopped)  # its own stop is for the watchdog and --accept-stop
    stop.rename(stop.with_name("accepted-stop-2.json"))
    started(root, key)


def test_the_trials_hours_are_paid_at_the_trials_price(root: Path) -> None:
    declared = json.loads(json.dumps(DECLARED))
    declared["budget"] |= {"price": 1.0, "trial_machine": {"id": 1, "hours": 4.0, "price": 6.0}}
    write(root / rb.DECLARATION, declared)
    # 24 of the 77 USD went to the trial: 53 h at 1 USD are left, and the trial's own 4.
    assert "24% used" in started(root)[0]


@pytest.mark.parametrize(
    "value", [{"max_hours": 31, "kl_ppm": 5}, {"max_hours": 30, "kl_ppm": 6}, {"max_hours": 30}, {}]
)
def test_only_the_limits_that_were_declared_count(root: Path, value: object) -> None:
    write(root / "limits.json", value)
    with pytest.raises(rb.OverBudget, match="not the limits file that was written with"):
        started(root)


def test_a_declaration_without_a_budget_or_a_machine_without_a_setup_is_refused(root: Path) -> None:
    (root / ".git/description").unlink()
    with pytest.raises(rb.OverBudget, match="since when this machine is rented"):
        started(root)
    write(root / rb.DECLARATION, {k: v for k, v in DECLARED.items() if k != "budget"})
    with pytest.raises(rb.OverBudget, match="names no budget"):
        started(root)


def test_the_starter_refuses_before_it_accepts_a_stop_and_hands_the_budget_on(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(start_run, "check_experiment", lambda *_: None)
    monkeypatch.setattr("time.time", lambda: NOW)
    monkeypatch.setattr(run_status, "boot_time", lambda: None)
    monkeypatch.chdir(ROOT)
    write(root / ".tmp/run-host/installed.json", {"node_bin": "/n", "native": {}})
    write(root / "config/native-play/a-card.json", {})
    native = {"backends": [{"kind": "battle-native"}]}
    run = {"format_id": "f", "seeds": {"run_key": FIRST}, "generation": native}
    config = write(root / "run.json", run)
    seen: list[Mapping[str, str]] = []

    def start(argv: Sequence[str], env: Mapping[str, str]) -> int:
        seen.append(env)
        return 0

    words = ["--config", str(config), "--limits", str(root / "limits.json")]
    placed = [*words, "--run-dir", str(root / run_status.RUNS / FIRST)]
    assert start_run.main(placed, root=root, start=start) == 0
    assert json.loads(seen[0][rb.ENV])["before_hours"] == 4.0
    assert "budget: 10% used" in capsys.readouterr().err
    assert start_run.main(words, root=root, start=start) == 2
    assert "needs --limits and --run-dir" in capsys.readouterr().err
    set_up(root, 129)
    stop = write(root / run_status.RUNS / f"{FIRST}.watch/stop.json", {"cause": "disk"})
    assert start_run.main([*placed, "--accept-stop", "1"], root=root, start=start) == 2
    assert "refused: " in capsys.readouterr().err
    assert (stop.exists(), len(seen)) == (True, 1)


def test_the_status_says_how_much_of_the_budget_is_used(root: Path) -> None:
    def said() -> str:
        return "\n".join(run_status.report(root, 0.5, NOW, lambda _: False)[0])

    assert "budget: 10% used" in said()
    assert "WARNING" not in said()
    set_up(root, 113)
    assert "WARNING: budget: 90% used" in said()
    (root / rb.ELSEWHERE).write_text("{")
    assert "budget: not known: " in said()
    (root / rb.ELSEWHERE).unlink()
    (root / rb.DECLARATION).unlink()
    assert "budget" not in said()
