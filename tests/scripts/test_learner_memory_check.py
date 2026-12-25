"""scripts/learner_memory_check.py: the loop's own command, with the learner's largest minibatch at its end."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.trainer import Learner
from areneon_ml.loop import __main__ as module
from areneon_ml.loop import driver, layout
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_memory_check as check
from tests.ml.learner.support import tiny_config
from tests.ml.learner.test_trainer import trajs
from tests.ml.loop.support import FakePlayer
from tests.ml.native_play.support import pool


@pytest.fixture(autouse=True)
def loop_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(vars(driver), "Learner", Learner)
    monkeypatch.setattr(module, "NodePlayer", lambda **_kwargs: FakePlayer())


def run(
    tmp_path: Path, generations: int = 2, *more: str, **ppo: Any
) -> tuple[int, list[dict[str, Any]]]:
    config, out = tmp_path / "config.json", tmp_path / "memory.json"
    config.write_text(json.dumps(tiny_config(**ppo).raw))
    argv = [str(out), "run", "--config", str(config), "--run-dir", str(tmp_path / "run")]
    argv += [
        "--engine-data",
        str(engine_data_path(ACTIVE_FORMAT)),
        "--generations",
        str(generations),
    ]
    done = check.main([*argv, "--worker-python", "x", "--learner-micro-batch", "4", *more])
    return done, json.loads(out.read_text())


def test_the_widest_decision_has_every_pair_once_and_every_action_of_a_slot() -> None:
    """The learner's shared parts compute each different action of a slot once: repeated ones would need less memory."""
    query = next(t for t in trajs(tiny_config()) if t.role == "battle").steps[0].query
    before = query.cand_cat.clone()
    query = dataclasses.replace(query, cand_num=torch.rand(*query.cand_cat.shape[:2], 3))
    wide = check.widened(query, check.MOST_CANDIDATES)
    fields = (wide.cand_cat, wide.cand_tok, wide.cand_num)
    actions = torch.cat([field.double() for field in fields if field is not None], -1)
    assert wide.cand_num is not None and wide.pending.shape[0] == actions.shape[0] == 530
    assert [len(torch.unique(actions[:, slot], dim=0)) for slot in (0, 1)] == [26, 26]
    assert len(torch.unique(actions.flatten(1), dim=0)) == 530
    assert torch.equal(wide.mon_cat, query.mon_cat), "the Pokemon are as they were"
    assert torch.equal(query.cand_cat, before), "the played decision is not changed"


def test_any_other_width_keeps_what_is_there_or_adds_different_actions() -> None:
    """The service's batches are also narrower than a played decision, and one is wider than any turn."""
    battle, preview = (next(q for q in pool() if q.kind == kind) for kind in ("battle", "preview"))
    own = int(battle.pending.shape[0])
    for width in (1, own - 1, own):
        assert torch.equal(check.widened(battle, width).cand_cat, battle.cand_cat[:width])
    for width in (own + 1, 530, 1024):
        wide = check.widened(battle, width)
        assert wide.cand_cat.shape[0] == wide.cand_tok.shape[0] == wide.pending.shape[0] == width
        assert len(torch.unique(wide.cand_cat.flatten(1), dim=0)) == min(width, 530)
    # Team Preview has no shared parts, and its candidates are no actions: they are repeated.
    many = check.widened(preview, 1024)
    assert torch.equal(many.cand_cat, preview.cand_cat[torch.arange(1024) % 360])


def test_with_shared_parts_the_network_computes_every_action_of_the_widest_minibatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    computed: list[int] = []
    real = PolicyNetwork._slot_part

    def part(self: PolicyNetwork, s: int, cat: torch.Tensor, *rest: Any) -> torch.Tensor:
        if torch.is_grad_enabled():
            computed.append(cat.shape[0])
        return real(self, s, cat, *rest)

    monkeypatch.setattr(PolicyNetwork, "_slot_part", part)
    done, facts = run(tmp_path, 2, "--learner-shared-parts")
    assert done == 0 and all(found["fits"] for found in facts)
    assert max(computed) == 26 * tiny_config().ppo.minibatch_size


def test_a_minibatch_is_as_wide_as_a_turn_can_be() -> None:
    assert check.MOST_CANDIDATES == 530
    found = check.widest_minibatch(trajs(tiny_config()), 70)
    assert len(found) == 70 and {len(t.steps) for t in found} == {1}
    assert {int(t.steps[0].query.pending.shape[0]) for t in found} == {530}


def test_the_loop_runs_to_its_end_and_leaves_what_each_size_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    updates: list[tuple[int, int | None, int]] = []
    real = Learner.train

    def train(self: Learner, found: Sequence[Any], *rest: Any) -> Any:
        widest = max(int(s.query.pending.shape[0]) for t in found for s in t.steps)
        updates.append((self.generation, self.micro_batch, widest))
        return real(self, found, *rest)

    monkeypatch.setattr(Learner, "train", train)
    done, facts = run(tmp_path)
    assert done == 0
    assert [found["micro_batch"] for found in facts] == [64, 128, 256]
    assert all(found["fits"] and found["decisions_per_second"] > 0 for found in facts)
    assert all(found["store_mib"] == 0 for found in facts), "there is no GPU here"
    assert [size for _, size, _ in updates] == [4, 64, 64, 128, 128, 256, 256, 4]
    assert [wide == 530 for _, _, wide in updates] == [False, *[False, True] * 3, False]
    assert updates[0][0] == 0 and updates[-1][0] == 1, "the generation is counted once"
    metrics = json.loads((tmp_path / "run/metrics/g000001.json").read_text())
    passes = metrics["learner_passes"]["battle"]
    assert metrics["learner_micro_batch"] == 4
    assert passes["width_max"] == updates[0][2] < 530, "the run's own minibatches, not the check's"
    newest = layout.latest_complete(tmp_path / "run")
    assert newest is not None and newest.generation == 2


def test_a_run_that_was_checked_can_be_gone_on_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The state it stores names its own update's learning rate, which climbs, and not that of a measured one."""
    schedule = {"kind": "linear", "final_micro": 900, "generations": 9}
    player = FakePlayer(config=tiny_config(learning_rate_schedule=schedule))
    monkeypatch.setattr(module, "NodePlayer", lambda **_kwargs: player)
    for generations in (1, 2):
        done, _ = run(tmp_path, generations, learning_rate_schedule=schedule)
        newest = layout.latest_complete(tmp_path / "run")
        assert done == 0 and newest is not None and newest.generation == generations


def test_a_size_that_does_not_fit_is_an_answer_and_the_next_one_is_tried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Learner.train

    def train(self: Learner, found: Sequence[Any], *rest: Any) -> Any:
        if self.micro_batch == 128:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(self, found, *rest)

    monkeypatch.setattr(Learner, "train", train)
    done, facts = run(tmp_path)
    assert done == 0 and [found["fits"] for found in facts] == [True, False, True]


def test_the_gpus_figures_are_the_learners_peaks_and_what_others_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = check.MIB
    learner = check.Checked.__new__(check.Checked)
    learner.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (4_000 * mib, 23_000 * mib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 8_000 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 7_000 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 8_500 * mib)
    assert learner.gpu_facts() == {
        "allocated_mib": 7_000,
        "reserved_mib": 8_500,
        "free_mib": 4_000,
        "total_mib": 23_000,
        "others_mib": 11_000,
    }
