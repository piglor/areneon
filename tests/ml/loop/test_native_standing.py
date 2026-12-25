"""``python -m areneon_ml.loop.native_standing``: the standing file a native play call is handed."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout, native_run, native_standing
from areneon_ml.loop.backend_ledger import load_backend_ledger
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_run import HISTORY
from areneon_ml.loop.routed_id import routed_policy_id_of
from areneon_ml.regulation import active_format_sample

from tests.ml.loop.test_backend_ledger import LEARNED, PIN, SAMPLES, config, ledger, write


def files(tmp_path: Path, *, declared: bool = True, pin: str | None = PIN) -> list[str]:
    led = ledger(tier="full", mix=[LEARNED]) if declared else ledger()
    path = tmp_path / "config.json"
    if declared:
        path.write_text(json.dumps(config(led, arm=False).raw))
    else:
        path.write_text(
            json.dumps(
                active_format_sample(
                    json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
                )
            )
        )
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


# -- the root ledger is read, canonically checked and hashed once per run ------------------------


def arg(args: list[str], name: str) -> Path:
    return Path(args[args.index(name) + 1])


def without_state_out(args: list[str]) -> list[str]:
    at = args.index("--state-out")
    return [*args[:at], *args[at + 2 :]]


def open_builder(args: list[str]) -> native_standing.StandingBuilder:
    return native_standing.StandingBuilder.open(
        arg(args, "--config"),
        arg(args, "--engine-data"),
        arg(args, "--backend-ledger"),
        arg(args, "--run-dir"),
    )


def committed_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    for generation in (1, 2):
        layout.generation_dir(run, generation).mkdir(parents=True)
    layout.write_json(
        layout.generation_dir(run, 2) / HISTORY, {"generation": 2, "entities": [{"entity": "e"}]}
    )


class Counter:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0

        def counted(config: Any, path: Path, pin: str, text: str | None = None) -> dict[str, Any]:
            self.calls += 1
            return load_backend_ledger(config, path, pin, text)

        monkeypatch.setattr(native_standing, "load_backend_ledger", counted)


def test_the_standing_bytes_are_the_same_with_the_run_held_root_as_fresh(tmp_path: Path) -> None:
    args = files(tmp_path)
    committed_run(tmp_path)
    builder = open_builder(args)
    for generation in (3, 4, 5):
        held = tmp_path / f"held-{generation}.json"
        builder.build(generation, held, threads=2, writers=None)
        fresh_args = [*args]
        fresh_args[fresh_args.index("--state-out") + 1] = str(tmp_path / "fresh.json")
        assert (
            native_standing.main([*fresh_args, "--generation", str(generation), "--threads", "2"])
            == 0
        )
        assert held.read_bytes() == (tmp_path / "fresh.json").read_bytes()


def test_the_root_is_loaded_and_checked_once_for_all_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = files(tmp_path)
    committed_run(tmp_path)
    counter = Counter(monkeypatch)
    builder = open_builder(args)
    for generation in (3, 4, 5, 6):
        builder.build(generation, tmp_path / f"s{generation}.json", threads=None, writers=None)
    assert counter.calls == 1


def test_the_root_is_encoded_once_for_all_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = files(tmp_path)
    committed_run(tmp_path)
    whole = []

    def counted(value: Any) -> bytes:
        whole.append(isinstance(value, dict) and ("ledger" in value or "backend" in value))
        return jcs(value)

    monkeypatch.setattr(native_run, "jcs", counted)
    builder = open_builder(args)
    for generation in (3, 4, 5, 6):
        out = tmp_path / f"s{generation}.json"
        builder.build(generation, out, threads=None, writers=None)
        assert out.read_bytes() == jcs(json.loads(out.read_bytes())) + b"\n"
    assert sum(whole) == 1


def test_a_resume_after_a_kill_rebuilds_and_verifies_the_root_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = files(tmp_path)
    committed_run(tmp_path)
    counter = Counter(monkeypatch)
    open_builder(args).build(3, tmp_path / "a.json", threads=None, writers=None)
    # the process was killed: a new one holds nothing, so it verifies again
    open_builder(args).build(3, tmp_path / "b.json", threads=None, writers=None)
    assert counter.calls == 2
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_a_changed_ledger_is_refused_and_never_reused(tmp_path: Path) -> None:
    args = files(tmp_path)
    committed_run(tmp_path)
    ledger_path = arg(args, "--backend-ledger")
    original = ledger_path.read_text()
    builder = open_builder(args)
    builder.build(3, tmp_path / "a.json", threads=None, writers=None)
    other = ledger(tier="full", mix=[LEARNED])
    other["tier"] = "provisional"
    (tmp_path / "other").mkdir()
    ledger_path.write_text(write(tmp_path / "other", other).read_text())
    with pytest.raises(LoopError, match="backend ledger"):
        builder.build(4, tmp_path / "b.json", threads=None, writers=None)
    assert not (tmp_path / "b.json").exists()
    ledger_path.write_text(original)
    builder.build(4, tmp_path / "c.json", threads=None, writers=None)
    assert (tmp_path / "c.json").exists()


def test_a_changed_admission_hash_of_the_config_is_refused(tmp_path: Path) -> None:
    args = files(tmp_path)
    cache = native_standing.RootCache()
    cfg = read_run_config(json.loads(arg(args, "--config").read_text()))
    path = arg(args, "--backend-ledger")
    first = cache.load(cfg, path, PIN)
    assert cache.load(cfg, path, PIN) is first
    cfg.raw["generation"]["backends"][0]["admission_hash"] = "0" * 64
    with pytest.raises(LoopError, match="admission_hash"):
        cache.load(cfg, path, PIN)


def test_a_changed_pin_is_refused(tmp_path: Path) -> None:
    args = files(tmp_path)
    cache = native_standing.RootCache()
    cfg = read_run_config(json.loads(arg(args, "--config").read_text()))
    cache.load(cfg, arg(args, "--backend-ledger"), PIN)
    with pytest.raises(LoopError, match="backend ledger"):
        cache.load(cfg, arg(args, "--backend-ledger"), "f" * 40)


def test_serve_answers_each_request_from_the_held_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    committed_run(tmp_path)
    counter = Counter(monkeypatch)
    out = [tmp_path / "s3.json", tmp_path / "s4.json"]
    requests = [
        {"generation": 3, "state_out": str(out[0]), "threads": 2},
        {"generation": 0, "state_out": str(tmp_path / "bad.json")},
        {"generation": 4, "state_out": str(out[1]), "threads": 2, "writers": 3},
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(json.dumps(r) + "\n" for r in requests)))
    serve_args = [
        a for a in args if a != "--state-out" and a != args[args.index("--state-out") + 1]
    ]
    assert native_standing.main([*serve_args, "--serve"]) == 0
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert replies[0] == {"state": str(out[0])}
    assert "error" in replies[1]
    assert replies[2] == {"state": str(out[1])}
    assert json.loads(out[1].read_text())["writers"] == 3
    assert counter.calls == 1
    assert not (tmp_path / "bad.json").exists()


def test_serve_refuses_a_bad_line_with_a_sentence_and_keeps_answering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    good = tmp_path / "good.json"
    lines = [
        "\n",
        "not json\n",
        json.dumps({"state_out": str(good)}) + "\n",
        json.dumps({"generation": 1, "state_out": str(good), "threads": 0}) + "\n",
        json.dumps({"generation": 1, "state_out": str(good), "writers": True}) + "\n",
        json.dumps({"generation": 1, "state_out": str(good)}) + "\n",
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(lines)))
    serve_args = [
        a for a in args if a != "--state-out" and a != args[args.index("--state-out") + 1]
    ]
    assert native_standing.main([*serve_args, "--serve"]) == 0
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert ["error" in reply for reply in replies] == [True, True, True, True, False]
    assert all(r["error"].startswith("native-standing: ") for r in replies if "error" in r)
    assert good.exists()


def test_a_run_without_generation_or_output_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    assert native_standing.main([*args]) == 2
    assert "--generation and --state-out are required" in capsys.readouterr().err


def test_a_ledger_that_cannot_be_read_is_refused_with_a_sentence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = files(tmp_path)
    arg(args, "--backend-ledger").unlink()
    assert native_standing.main([*args, "--generation", "1"]) == 2
    assert "native-standing:" in capsys.readouterr().err
