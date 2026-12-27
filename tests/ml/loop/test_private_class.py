"""A run on public or own teams beside the generated ones: private as a whole, start to end."""

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import LearnerDataError
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import EXIT_REFUSED, main
from areneon_ml.loop.driver import Loop, LoopError
from areneon_ml.loop.play import PlayRequest
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from tests.ml.learner.support import tiny_config
from tests.ml.loop.support import FakePlayer, Killed, killer, make_loop, manifests
from tests.ml.model.support import SAMPLES


def _public_teams() -> RunConfig:
    """The tiny config with the ``public_teams`` part of its own sample."""
    named = json.loads((SAMPLES / "training-run-config/valid/public-teams.json").read_text())
    raw = json.loads(json.dumps(tiny_config().raw))
    raw |= {field: named[field] for field in ("team_dataset", "public_teams")}
    return read_run_config(raw)


class PrivatePlayer(FakePlayer):
    """What the simulator side of such a run writes: the same games, with the private class."""

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        out = request.out_dir
        lines = [json.loads(line) for line in (out / "stream.jsonl").read_text().splitlines()]
        for line in lines:
            line["observation"]["data_class"] = "private"
        text = "".join(jcs(line).decode() + "\n" for line in lines)
        (out / "stream.jsonl").write_text(text, encoding="utf-8")
        training_set: dict[str, Any] = layout.read_json(out / "training-set.json")
        training_set |= {"data_class": "private", "stream_sha256": sha256_hex(text.encode())}
        layout.write_json(out / "training-set.json", training_set)
        summary = layout.read_json(out / "generation.json")
        summary["training_set_hash"] = sha256_hex(jcs(training_set))
        layout.write_json(out / "generation.json", summary)


def _loop(run_dir: Path, **change: Any) -> Loop:
    config = _public_teams()
    return make_loop(run_dir, config, PrivatePlayer(config=config), **change)


def test_the_class_of_a_run_is_what_its_config_names() -> None:
    assert tiny_config().data_class == "synthetic"
    assert _public_teams().data_class == "private"


def test_such_a_run_is_private_to_its_checkpoints_and_goes_on_after_a_stop_unchanged(
    tmp_path: Path,
) -> None:
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    _loop(whole).run(2)
    with pytest.raises(Killed):
        _loop(stopped, on_stage=killer(2, "played")).run(2)
    assert _loop(stopped).run(2).resumed_from == 1
    assert manifests(stopped) == manifests(whole)
    for number in (0, 1, 2):
        for role in ("preview", "battle"):
            record = layout.read_json(
                layout.generation_dir(whole, number) / "records" / f"{role}.json"
            )
            assert record["data_class"] == "private"


def test_the_command_refuses_the_native_engine_for_such_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = json.loads(json.dumps(_public_teams().raw))
    full = json.loads((SAMPLES / "training-run-config/valid/native-backend-full.json").read_text())
    raw["generation"]["backends"] = full["generation"]["backends"]
    config = tmp_path / "config.json"
    config.write_text(json.dumps(raw))
    code = main(
        [
            *("run", "--config", str(config), "--run-dir", str(tmp_path / "run")),
            *("--engine-data", str(engine_data_path(ACTIVE_FORMAT)), "--generations", "1"),
        ]
    )
    assert code == EXIT_REFUSED
    assert "plays generated teams only" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_a_set_of_the_other_class_is_refused(tmp_path: Path) -> None:
    config = _public_teams()
    with pytest.raises((LoopError, LearnerDataError), match="reads private TrainingSets only"):
        make_loop(tmp_path / "a", config, FakePlayer(config=config)).run(1)
    with pytest.raises((LoopError, LearnerDataError), match="refuses a private TrainingSet"):
        make_loop(tmp_path / "b", tiny_config(), PrivatePlayer()).run(1)
