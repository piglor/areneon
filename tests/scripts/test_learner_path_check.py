"""The learner path check on a tiny run: both paths agree and repeat, and the run is unchanged."""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner import graphs
from areneon_ml.learner.trainer import Learner
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_path_check as check
from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_anchor import anchored
from tests.ml.learner.test_cuda_graphs import EagerBackend
from tests.ml.loop.support import make_loop
from tests.ml.model.support import game


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    found = tmp_path_factory.mktemp("run")
    make_loop(found).run(1)
    return found


def arguments(run_dir: Path, sizes: str = "4") -> list[str]:
    table = str(engine_data_path(ACTIVE_FORMAT))
    return ["--run-dir", str(run_dir), "--engine-data", table, "--micro-batches", sizes]


@pytest.fixture(autouse=True)
def _signals() -> Iterator[None]:
    before = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, before)


def settings(ran: list[dict[str, Any]]) -> list[tuple[str, int]]:
    return [(found["path"], found["micro_batch"]) for found in ran]


def test_the_two_paths_agree_and_each_repeats_itself(
    run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    facts = check.main([*arguments(run_dir, "8,4"), "--resident-mb", "64"])
    said = capsys.readouterr()
    assert json.loads(said.out.splitlines()[-1]) == facts
    assert "all games, shared at" in said.err
    assert {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()} == before
    for found in facts["agreement"].values():
        assert found["shared"]["gradient_apart"] < 1e-4
        assert found["shared"]["loss_apart"] < 1e-4
        assert len(found["shared"]["worst_parameters"]) == 5
    widest, narrowest = facts["agreement"]["widest"], facts["agreement"]["narrowest"]
    assert widest["candidates"][1] > narrowest["candidates"][0]
    assert facts["repeat"] == {"step": True, "update_shared": True, "update_today": True}
    assert facts["graphs"] == {"used": False, "reason": "cuda_graphs needs a CUDA device"}
    tried = facts["screening"]["ran"]
    assert settings(tried) == [("today", 4), ("shared", 4), ("shared", 8), ("today", 8)]
    assert tried[0]["weights_apart"] == 0
    assert all(t["weights_apart"] < 0.5 for t in tried)
    ran = facts["finals"]["ran"]
    assert [found["path"] for found in ran] == ["today", "shared", "shared", "today"]
    assert all(len(found["seconds"]) == 2 for found in ran)
    assert ran[1]["passes"]["battle"]["store"] == "held"
    assert facts["not_repeatable"] == []
    assert facts["left_out"] == []
    assert facts["complete"]


def test_today_is_tried_with_graphs_where_it_can_have_them(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graphs, "backend_for", lambda device: EagerBackend())
    facts = check.main(arguments(run_dir))
    assert facts["graphs"] == {"used": True}
    assert settings(facts["screening"]["ran"]) == [("today", 4), ("shared", 4), ("graphs", 4)]
    assert facts["screening"]["ran"][2]["weights_apart"] == 0


@pytest.mark.parametrize(
    ("graphs_take", "rival"), [(1.0, "graphs"), (9.0, "today"), (None, "today")]
)
def test_the_finals_take_the_fastest_setting_of_today_whichever_it_is(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, graphs_take: float | None, rival: str
) -> None:
    monkeypatch.setattr(graphs, "backend_for", lambda device: EagerBackend())
    take = {"today": 5.0, "shared": 3.0, "graphs": graphs_take}

    def timed(setting: check.Setting, games: Any, path: str, warm: Any = ()) -> Any:
        if take[path] is None:
            raise torch.OutOfMemoryError("CUDA out of memory")
        facts = {"path": path, "micro_batch": setting.micro_batch, "seconds": [9.0, take[path]]}
        return facts, check.weights(setting.learner(Learner)) + 1

    monkeypatch.setattr(check, "update", timed)
    facts = check.main(arguments(run_dir))
    paths = [found["path"] for found in facts["finals"]["ran"]]
    assert paths == [rival, "shared", "shared", rival]
    assert facts["repeat"][f"update_{rival}"]


def test_a_setting_that_does_not_fit_the_memory_is_an_answer(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = check.update

    def short(setting: check.Setting, *args: Any, **more: Any) -> Any:
        if setting.micro_batch == 8:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(setting, *args, **more)

    monkeypatch.setattr(check, "update", short)
    facts = check.main(arguments(run_dir, "4,8"))
    lost = [found for found in facts["screening"]["ran"] if found["micro_batch"] == 8]
    assert [found["out_of_memory"] for found in lost] == [True, True]
    assert {size for _, size in settings(facts["finals"]["ran"])} == {4}
    assert facts["complete"]


def test_what_does_not_fit_the_time_is_named(run_dir: Path) -> None:
    facts = check.main([*arguments(run_dir), "--seconds", "0.000001"])
    assert facts["left_out"] == ["screening today at 4", "screening shared at 4"]
    assert not facts["complete"]
    assert facts["repeat"] == {"step": True}


def test_sizes_are_left_out_before_the_finals_are(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timed(setting: check.Setting, games: Any, path: str, warm: Any = ()) -> Any:
        seconds = [600.0, 500.0]
        facts = {"path": path, "micro_batch": setting.micro_batch, "seconds": seconds}
        return facts, check.weights(setting.learner(Learner)) + 1

    monkeypatch.setattr(check, "update", timed)
    # the four finals are forecast at 4 x 4 x 1100 = 17600 s
    facts = check.main([*arguments(run_dir, "4,8"), "--seconds", "17000"])
    assert facts["left_out"] == ["screening shared at 8", "screening today at 8"]
    assert settings(facts["screening"]["ran"]) == [("today", 4), ("shared", 4)]
    assert len(facts["finals"]["ran"]) == 4


def test_a_final_that_does_not_fit_the_time_is_named(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check.Clock, "fits", fits := Fits())
    facts = check.main(arguments(run_dir))
    assert len(facts["finals"]["ran"]) == 3
    assert fits.asked[-1].startswith("all games, today")


class Fits:
    """Everything fits but the last of the finals."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, name: str, needs: float) -> bool:
        self.asked.append(name)
        return len(self.asked) < 6


def test_what_was_measured_is_printed_when_the_program_is_ended(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check, "screen", lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    with pytest.raises(SystemExit, match="ended from outside"):
        check.main(arguments(run_dir))
    facts = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert facts["repeat"] == {"step": True}
    assert not facts["complete"]


@pytest.mark.parametrize("text", ["0,64", "many"])
def test_sizes_are_positive_numbers(tmp_path: Path, text: str) -> None:
    with pytest.raises(SystemExit):
        check.main(arguments(tmp_path, text))


def test_a_difference_would_be_seen(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = PolicyNetwork._shared_logits
    monkeypatch.setattr(PolicyNetwork, "_shared_logits", lambda *a: real(*a) * 1.01)
    facts = check.main(arguments(run_dir))
    found = facts["agreement"]["widest"]
    assert found["shared"]["gradient_apart"] > 100 * found["other_micro_batch"]["gradient_apart"]


def test_a_generation_without_battle_decisions_ends_with_a_reason() -> None:
    setting = check.Setting(tiny_config(), game(), torch.device("cpu"), 4, None)
    with pytest.raises(SystemExit, match="no Battle decision"):
        check.first_step(setting, [], "today")


def test_a_run_with_an_anchor_is_refused(tmp_path: Path) -> None:
    (tmp_path / "run-config.json").write_text(json.dumps(anchored().raw))
    with pytest.raises(SystemExit, match="warm start or an anchor"):
        check.main(arguments(tmp_path))
