"""``--learner-shared-parts`` in a run: recorded, and not changed silently when the run goes on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.driver import ConfigRefusedError, Loop
from areneon_ml.loop.metrics import read_run_metrics

from tests.ml.learner.support import tiny_config
from tests.ml.loop.support import Killed, killer, make_loop


def loop(run_dir: Path, shared: bool, switch: bool = False) -> Loop:
    found = make_loop(run_dir)
    found.learner_shared_parts, found.switch_learner_path = shared, switch
    return found


def recorded(run_dir: Path, generation: int) -> Any:
    raw = json.loads((run_dir / "metrics" / f"g{generation:06d}.json").read_text())
    return read_run_metrics(raw, tiny_config(), generation).get("learner_shared_parts")


@pytest.mark.parametrize("first", [False, True])
def test_a_run_that_goes_on_keeps_its_path_unless_told_to_change(
    tmp_path: Path, first: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    loop(tmp_path, first).run(1)
    assert recorded(tmp_path, 1) is (True if first else None)
    with pytest.raises(ConfigRefusedError, match="--switch-learner-path"):
        loop(tmp_path, not first).run(2)
    loop(tmp_path, first).run(2)
    capsys.readouterr()
    loop(tmp_path, not first, switch=True).run(3)
    assert "changed from generation 3 on" in capsys.readouterr().err
    assert recorded(tmp_path, 3) is (None if first else True)


@pytest.mark.parametrize("shared", [False, True])
def test_a_run_stopped_between_commit_and_metrics_still_knows_its_path(
    tmp_path: Path, shared: bool
) -> None:
    stopped = loop(tmp_path, shared)
    stopped._on_stage = killer(1, "committed")
    with pytest.raises(Killed):
        stopped.run(2)
    assert not (tmp_path / "metrics/g000001.json").exists()
    with pytest.raises(ConfigRefusedError, match="--switch-learner-path"):
        loop(tmp_path, not shared).run(2)
    loop(tmp_path, shared).run(2)
    assert recorded(tmp_path, 2) is (True if shared else None)


def test_generation_zero_was_not_trained_and_binds_nothing(tmp_path: Path) -> None:
    loop(tmp_path, False).run(0)
    loop(tmp_path, True).run(1)
    assert recorded(tmp_path, 1) is True


def test_it_is_refused_together_with_cuda_graphs(tmp_path: Path) -> None:
    both = loop(tmp_path, True)
    both.learner_cuda_graphs, both.learner_micro_batch = True, 4
    with pytest.raises(ConfigRefusedError, match="exclude each other"):
        both.run(1)


def test_ready_slot_actions_leave_the_checkpoints_and_need_their_store(tmp_path: Path) -> None:
    made = {}
    for ready in (False, True):
        one = loop(tmp_path / str(ready), True)
        one.learner_resident_mb, one.learner_ready_actions = 256, ready
        made[ready] = one.run(2).as_dict(one.frozen)
    assert made[False]["checkpoints"] == made[True]["checkpoints"]
    for shared, room in ((False, 256), (True, None)):
        one = loop(tmp_path / "refused", shared)
        one.learner_resident_mb, one.learner_ready_actions = room, True
        with pytest.raises(ConfigRefusedError, match="--learner-ready-actions needs"):
            one.run(1)
