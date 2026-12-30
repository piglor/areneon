from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.checkpoint.files import pack_safetensors

from scripts.compare_rounds import compare, main

START = {"w": torch.tensor([0.0, 0.0])}


def a_run(where: Path, weights: list[dict[str, torch.Tensor]], **changed: Any) -> Path:
    """A run whose round k ends with ``weights[k]`` in both networks; ``changed`` is of round 1."""
    (where / "checkpoints").mkdir(parents=True)
    for number, tensors in enumerate(weights):
        name = str(sorted((key, t.tolist()) for key, t in tensors.items())).encode().hex()
        (where / "checkpoints" / f"{name}.safetensors").write_bytes(pack_safetensors(tensors, {}))
        facts = {
            "checkpoints": {"battle": name, "preview": name},
            "learner_state_hash": f"state of {name}",
            "training_set_hash": None if number == 0 else f"games {number}",
            "run_config_hash": "c",
        }
        folder = where / "generations" / f"g{number:06d}"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(facts | (changed if number == 1 else {})))
    return where


def moved(*values: float) -> dict[str, torch.Tensor]:
    return {"w": torch.tensor([float(v) for v in values])}


def test_equal_runs_are_equal_in_every_byte(tmp_path: Path) -> None:
    rounds = [START, moved(1, 1), moved(2, 1)]
    found = compare(a_run(tmp_path / "a", rounds), a_run(tmp_path / "b", rounds))
    assert found["verdict"] == "equal"
    assert [(r["round"], r["verdict"]) for r in found["rounds"]] == [(1, "equal"), (2, "equal")]


@pytest.mark.parametrize("fact", ["learner_state_hash", "training_set_hash"])
def test_one_other_hash_is_different(tmp_path: Path, fact: str) -> None:
    """Equal weights with another optimiser state, or after other games, are not equal rounds."""
    rounds = [START, moved(1, 1), moved(2, 1)]
    other = a_run(tmp_path / "b", rounds, **{fact: "other"})
    found = compare(a_run(tmp_path / "a", rounds), other, rounding=1.0)
    assert found["rounds"][0]["verdict"] == "different"
    assert found["rounds"][0]["other"] == [fact]
    assert found["verdict"] == "different"


def test_a_small_change_of_the_weights_counts_as_rounding_only_when_a_limit_is_given(
    tmp_path: Path,
) -> None:
    a = a_run(tmp_path / "a", [START, moved(3, 4)])
    b = a_run(tmp_path / "b", [START, moved(3, 4.005)])
    plain = compare(a, b)["rounds"][0]
    assert plain["verdict"] == "different"
    assert plain["weights_apart"]["battle"] == pytest.approx(0.001, rel=1e-3)
    assert compare(a, b, rounding=0.01)["verdict"] == "within_rounding"
    assert compare(a, b, rounding=0.0001)["verdict"] == "different"


def test_runs_that_began_apart_are_not_compared(tmp_path: Path) -> None:
    a = a_run(tmp_path / "a", [START, moved(1, 1)])
    with pytest.raises(SystemExit, match="began with other weights"):
        compare(a, a_run(tmp_path / "b", [moved(9, 9), moved(1, 1)]))
    with pytest.raises(SystemExit, match="no round"):
        compare(a, a_run(tmp_path / "c", [START]))


def test_the_command_prints_the_verdict_and_the_seconds_and_fails_on_a_difference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = a_run(tmp_path / "a", [START, moved(1, 1)])
    b = a_run(tmp_path / "b", [START, moved(1, 2)])
    usage = {
        "a": [{"train": {"seconds": 60.0, "gpu_percent": 90}, "seal": {"seconds": 5.0}}],
        "b": [{"train": {"seconds": 45.0, "gpu_percent": 95}}],
    }
    for name, rows in usage.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(rows))
    seconds = ["--usage", str(tmp_path / "a.json"), str(tmp_path / "b.json")]
    assert main([str(a), str(a), "--least", "1", *seconds]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["usage"] == [
        {
            "seal": {"before": {"seconds": 5.0}, "after": None},
            "train": {"before": usage["a"][0]["train"], "after": usage["b"][0]["train"]},
        }
    ]
    assert main([str(a), str(b), "--least", "1"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "different"


def test_weights_that_are_no_numbers_are_never_within_rounding(tmp_path: Path) -> None:
    a = a_run(tmp_path / "a", [START, moved(3, 4)])
    b = a_run(tmp_path / "b", [START, moved(3, 4.005)])
    broken = a_run(tmp_path / "c", [START, moved(float("nan"), 4)])
    ours, theirs = (run / "generations/g000001/manifest.json" for run in (b, broken))
    facts, nan = json.loads(ours.read_text()), json.loads(theirs.read_text())["checkpoints"]
    facts["checkpoints"]["preview"] = nan["preview"]  # the Battle network is within the limit
    ours.write_text(json.dumps(facts))
    for file in (broken / "checkpoints").iterdir():
        (b / "checkpoints" / file.name).write_bytes(file.read_bytes())
    assert compare(a, b, rounding=0.01)["verdict"] == "different"


def test_a_run_that_stopped_early_is_no_proof(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rounds = [START, moved(1, 1), moved(2, 1), moved(2, 2)]
    a, b = a_run(tmp_path / "a", rounds), a_run(tmp_path / "b", rounds[:3])
    for one, other in ((a, b), (b, a)):
        assert main([str(one), str(other)]) == 1
        found = json.loads(capsys.readouterr().out)
        assert (found["verdict"], found["only_one_run"]) == ("not_all_rounds", [3])


def test_too_few_rounds_are_no_proof(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = a_run(tmp_path / "a", [START, moved(1, 1)])
    assert main([str(a), str(a)]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "too_few_rounds"
