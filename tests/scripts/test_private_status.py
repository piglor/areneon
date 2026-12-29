"""scripts/private_status.py: whatever a run's files say, only numbers and known words come out."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import metrics, watchdog

from scripts import private_status as ps

CANARY = "Secretnickname @ Choice Scarf"
STATE: dict[str, Any] = {
    "exit_code": None,
    "heartbeat_unix": 90,
    "last_fault": {"code": 1, "generation": 2, "said": CANARY, "try": 1, "unix": 80},
    "go_on": CANARY,
    "pid": 5,
    "plateau": {"results": [[50, 520_000]], "done": 50, "missed": 0},
    "push_silent": CANARY,
    "refused_games": {"wrong_list": 1, "refused_choice": 0, CANARY: 1},
    "stops": 1,
    "tries": {"count": 1},
    "used_seconds": 3600.5,
}


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def run(tmp_path: Path) -> Path:
    made = tmp_path / "run"
    write(tmp_path / "run.watch/watch.json", STATE)
    for g in range(1, 8):
        games = {"games": [{"team": CANARY}] * 3, "forfeits": 1}
        write(made / f"generations/g{g:06d}/generation.json", games)
        write(made / f"metrics/g{g:06d}.json", {"phase_ms": {"play": 7, "train": 2, CANARY: 1}})
    return made


def test_it_shows_the_numbers_of_a_run(run: Path) -> None:
    found = ps.report(run, 100, lambda pid: pid == 5)
    assert (found["standing"], found["generation"], found["used_seconds"]) == ("RUNNING", 7, 3600)
    assert (found["silent_seconds"], found["stop_cause"]) == (10, None)
    assert found["last_fault"] == {"code": 1, "generation": 2, "try": 1, "unix": 80}
    assert found["strength"] == [[50, 520_000]]
    assert [one["generation"] for one in found["last_generations"]] == [3, 4, 5, 6, 7]
    assert found["last_generations"][0] == {
        "generation": 3,
        "games": 3,
        "forfeits": 1,
        "phase_ms": {"play": 7, "write": None, "load": None, "train": 2, "seal": None},
    }
    assert ps.PHASES == metrics.PHASES


def test_it_shows_what_the_sheet_cost_a_generation(run: Path) -> None:
    schema = Path(ps.__file__).parents[1] / "packages/schema/contracts/v1/run-metrics.schema.json"
    assert list(ps.SHEET_COST) == json.loads(schema.read_text())["$defs"]["SheetCost"]["required"]
    cost = {name: index for index, name in enumerate(ps.SHEET_COST)}
    file = run / "metrics/g000007.json"
    write(file, {"phase_ms": {}, "sheet_cost": cost | {CANARY: 1}})
    found = ps.report(run, 100, lambda _: False)["last_generations"]
    assert found[-1]["sheet_cost"] == cost
    assert "sheet_cost" not in found[-2]  # not measured, or the networks read no sheet
    for bad in (CANARY, [CANARY], poisoned(cost)):
        write(file, {"sheet_cost": bad})
        shown = ps.report(run, 100, lambda _: False)["last_generations"][-1]
        assert shown["sheet_cost"] == dict.fromkeys(ps.SHEET_COST)


def poisoned(value: Any) -> Any:
    """The same with the canary for every value, and then for every number."""
    if isinstance(value, dict):
        return {key: poisoned(one) for key, one in value.items()}
    return [poisoned(one) for one in value] if isinstance(value, list) else CANARY


def test_no_word_of_the_run_comes_out(run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(run.with_name("run.watch") / "stop.json", {"cause": CANARY})
    for state in (STATE, poisoned(STATE) | {"heartbeat_unix": 1}, {"plateau": [CANARY]}, [CANARY]):
        write(run.with_name("run.watch") / "watch.json", state)
        assert ps.main(["--run-dir", str(run)]) == 0
        said = capsys.readouterr().out
        assert json.loads(said)["stop_cause"] == "other"
        assert "Secret" not in said
    write(run / "generations/g000007/generation.json", {"games": CANARY, "forfeits": CANARY})
    write(run / "metrics/g000007.json", {"phase_ms": CANARY})
    ps.main(["--run-dir", str(run)])
    assert "Secret" not in capsys.readouterr().out


def test_a_run_that_is_not_there_has_no_numbers(tmp_path: Path) -> None:
    found = ps.report(tmp_path / "none", 100, lambda _: False)
    assert (found["standing"], found["generation"], found["stops"]) == ("NOT RUNNING", 0, None)


def test_every_cause_of_a_stop_is_known(run: Path) -> None:
    """The watchdog's own description names them, and so does its code."""
    text = Path(watchdog.__file__).read_text()
    named = set(re.findall(r'Stop\("([a-z_]+)"', text)) | set(re.findall(r'cause = "(\w+)"', text))
    described = str(watchdog.__doc__).partition("With ``--prune-keep")[0]
    named |= set(re.findall(r"``([a-z_]+)``", described))
    assert named - {"watch", "limits"} <= ps.CAUSES
    write(run.with_name("run.watch") / "stop.json", {"cause": "forfeits"})
    assert ps.report(run, 100, lambda _: False)["stop_cause"] == "forfeits"
