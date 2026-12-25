"""The learner path check on a tiny run: both paths agree and repeat, and the run is unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from areneon_ml.learner import graphs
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


def arguments(run_dir: Path) -> list[str]:
    table = str(engine_data_path(ACTIVE_FORMAT))
    return ["--run-dir", str(run_dir), "--engine-data", table, "--micro-batch", "4"]


def test_the_two_paths_agree_and_each_repeats_itself(
    run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    facts = check.main([*arguments(run_dir), "--resident-mb", "64"])
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == facts
    assert {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()} == before
    for found in facts["agreement"].values():
        assert found["shared"]["gradient_apart"] < 1e-4
        assert found["shared"]["loss_apart"] < 1e-4
        assert len(found["shared"]["worst_parameters"]) == 5
    widest, narrowest = facts["agreement"]["widest"], facts["agreement"]["narrowest"]
    assert widest["candidates"][1] > narrowest["candidates"][0]
    assert facts["repeat"] == {"step": True, "update_shared": True, "update_today": True}
    ran = facts["updates"]["ran"]
    assert facts["updates"]["graphs"] == {
        "used": False,
        "reason": "cuda_graphs needs a CUDA device",
    }
    assert all(len(u["seconds"]) == 2 for u in ran)
    assert [u["path"] for u in ran] == ["today", "shared", "shared", "today", "today"]
    assert [u["micro_batch"] for u in ran] == [4, 4, 4, 4, 2]
    assert ran[1]["passes"]["battle"]["store"] == "held"
    assert facts["updates"]["apart_shared"] < 0.5
    assert facts["not_repeatable"] == []


def test_the_fastest_setting_of_today_is_timed_where_it_can_run(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graphs, "backend_for", lambda device: EagerBackend())
    facts = check.main(arguments(run_dir))
    assert facts["updates"]["graphs"] == {"used": True}
    paths = [u["path"] for u in facts["updates"]["ran"]]
    assert paths == ["today", "graphs", "shared", "shared", "graphs", "today", "today"]
    assert facts["repeat"]["update_graphs"]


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
