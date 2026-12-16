"""``python -m areneon_ml.loop.native_standing``: the standing file a native play call is handed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from areneon_ml.loop import layout, native_standing
from areneon_ml.loop.native_run import HISTORY
from areneon_ml.loop.routed_id import routed_policy_id_of

from tests.ml.loop.test_backend_ledger import LEARNED, PIN, SAMPLES, config, ledger, write


def files(tmp_path: Path, *, declared: bool = True, pin: str | None = PIN) -> list[str]:
    led = ledger(tier="full", mix=[LEARNED]) if declared else ledger()
    path = tmp_path / "config.json"
    if declared:
        path.write_text(json.dumps(config(led, arm=False).raw))
    else:
        path.write_text((SAMPLES / "training-run-config/valid/tiny.json").read_text())
    data = tmp_path / "engine-data.json"
    data.write_text(json.dumps({} if pin is None else {"showdown_commit": pin}))
    return [
        *("--config", str(path)),
        *("--engine-data", str(data)),
        *("--backend-ledger", str(write(tmp_path, led))),
        *("--run-dir", str(tmp_path / "run")),
        *("--state-out", str(tmp_path / "state.json")),
    ]


def test_it_writes_the_standing_the_driver_would_hand_the_play_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    assert native_standing.main([*args, "--generation", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"state": str(tmp_path / "state.json")}
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["last_committed"] == 0
    assert state["events"] == []
    assert state["committed"] == []
    assert state["routing"]["routing_format"] == 2
    assert "threads" not in state
    assert "writers" not in state
    assert (
        state["ledger"]["backend"]["backend_commit"]
        == ledger(tier="full", mix=[LEARNED])["backend"]["backend_commit"]
    )


def test_threads_and_writers_go_into_the_file_for_the_script_to_read(tmp_path: Path) -> None:
    args = files(tmp_path)
    code = native_standing.main([*args, "--generation", "3", "--threads", "6", "--writers", "4"])
    assert code == 0
    state = json.loads((tmp_path / "state.json").read_text())
    assert (state["threads"], state["writers"], state["last_committed"]) == (6, 4, 0)


@pytest.mark.parametrize(
    "extra",
    [
        ["--generation", "0"],
        ["--generation", "1", "--threads", "0"],
        ["--generation", "1", "--writers", "0"],
    ],
)
def test_it_refuses_a_number_below_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    assert native_standing.main([*files(tmp_path), *extra]) == 2
    assert "must be at least 1" in capsys.readouterr().err
    assert not (tmp_path / "state.json").exists()


def test_it_refuses_a_run_without_a_native_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert native_standing.main([*files(tmp_path, declared=False), "--generation", "1"]) == 2
    assert "declares no native battle backend" in capsys.readouterr().err


def test_it_refuses_an_engine_data_table_with_no_pin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert native_standing.main([*files(tmp_path, pin=None), "--generation", "1"]) == 2
    assert "showdown_commit" in capsys.readouterr().err


def test_it_refuses_a_ledger_that_is_not_the_one_the_config_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    other = ledger(tier="full", mix=[LEARNED])
    other["tier"] = "provisional"
    (tmp_path / "other").mkdir()
    args[args.index("--backend-ledger") + 1] = str(write(tmp_path / "other", other))
    assert native_standing.main([*args, "--generation", "1"]) == 2
    assert "backend ledger" in capsys.readouterr().err


def test_a_config_it_cannot_read_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    (tmp_path / "config.json").write_text("{")
    assert native_standing.main([*args, "--generation", "1"]) == 2
    assert "native-standing:" in capsys.readouterr().err


def test_the_routed_id_is_the_one_the_throughput_harness_computes() -> None:
    # The TS twin, `routedPolicyIdOf` in the harness's loop-play.ts, pins this vector.
    assert routed_policy_id_of("policy:" + "1" * 64) == (
        "policy:c48f51e5a15f69624aa9cf529d6072112f8aec5ba34cd7a8a078e175047bc9c7"
    )


def test_window_generations_after_the_committed_ones_get_the_fresh_play_standing(
    tmp_path: Path,
) -> None:
    # The throughput window numbers its generations after the run's last committed one
    # and builds one standing per request, as a fresh play of that generation does.
    args = files(tmp_path)
    run = tmp_path / "run"
    for generation in (1, 2, 3):
        layout.generation_dir(run, generation).mkdir(parents=True)
    layout.write_json(
        layout.generation_dir(run, 2) / HISTORY, {"generation": 2, "entities": [{"entity": "e"}]}
    )
    first = 3 + 1
    states = []
    for generation in range(first, first + 7):
        assert native_standing.main([*args, "--generation", str(generation), "--threads", "2"]) == 0
        states.append(json.loads((tmp_path / "state.json").read_text()))
    for generation, state in zip(range(first, first + 7), states, strict=True):
        history_max = max((entry["generation"] for entry in state["committed"]), default=0)
        events_max = max((event["generation"] for event in state["events"]), default=0)
        committed = max(history_max, events_max - 1, state["last_committed"])
        # the attempt machine's rule: a generation is played only after the last committed one
        assert generation > committed
        assert state["last_committed"] == 3
        assert state["committed"] == [{"generation": 2, "entities": [{"entity": "e"}]}]
        assert state == states[0]
    # a standing for generation 1 (the shared one once used) does not see the run's history
    assert native_standing.main([*args, "--generation", "1"]) == 0
    stale = json.loads((tmp_path / "state.json").read_text())
    assert stale["last_committed"] == 0
    assert stale["committed"] == []
