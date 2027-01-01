"""``ppo.rounds_behind``: the games of a round were played by the pair one round older than the one
that learns, and each decision counts by ``w = min(1, learns / played)``, the two probabilities of
the played choice. With the same pair (every weight 1) every value is the one without it, to the
bit."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import pytest
import torch
from areneon_ml.learner import graphs, trainer
from areneon_ml.learner.ppo import (
    LossWeights,
    PolicyTerms,
    Targets,
    gae,
    normalise,
    ppo_loss,
    terminal_rewards,
)
from areneon_ml.learner.trainer import Learner, LearnerError

from tests.ml.learner.support import learner, networks, tiny_config
from tests.ml.learner.test_cuda_graphs import EagerBackend, same_state
from tests.ml.learner.test_preview_bootstrap import captured_tables
from tests.ml.learner.test_trainer import trajs, weights_id


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def test_the_weighted_advantages_by_hand() -> None:
    rewards, values = terminal_rewards(3, 1.0), torch.tensor([0.5, 0.25, 0.75])
    weights = torch.tensor([0.5, 0.25, 0.8])
    advantages, returns = gae(rewards, values, 1.0, 0.5, weights)
    last = 1.0 - 0.75
    middle = (0.75 - 0.25) + 0.5 * 0.8 * last
    first = (0.25 - 0.5) + 0.5 * 0.25 * middle
    assert advantages.tolist() == pytest.approx([first, middle, last])
    assert returns.tolist() == pytest.approx(
        [0.5 + 0.5 * first, 0.25 + 0.25 * middle, 0.75 + 0.8 * last]
    )


def test_weights_of_one_are_the_formula_without_weights_to_the_bit() -> None:
    draw = torch.Generator().manual_seed(7)
    for steps in (1, 2, 9, 40):
        values = torch.rand(steps, generator=draw)
        rewards, ones = terminal_rewards(steps, 1.0), torch.ones(steps)
        for plain, weighted in zip(
            gae(rewards, values, 0.97, 0.8), gae(rewards, values, 0.97, 0.8, ones), strict=True
        ):
            assert same_bits(plain, weighted)
        old, new = -torch.rand(steps, generator=draw), -torch.rand(steps, generator=draw)
        terms, parts = PolicyTerms(new, values), LossWeights(0.2, 0.5, 0.01)
        targets = Targets(old, torch.randn(steps, generator=draw), rewards)
        before = ppo_loss(terms, values, targets, parts)
        after = ppo_loss(terms, values, replace(targets, weight=ones), parts)
        assert all(same_bits(v, vars(after)[k]) for k, v in vars(before).items())


def test_a_weight_scales_a_decisions_policy_loss_and_nothing_else() -> None:
    terms = PolicyTerms(torch.zeros(2), torch.ones(2))
    targets = Targets(torch.zeros(2), torch.tensor([1.0, 3.0]), torch.zeros(2))
    parts = LossWeights(0.2, 0.5, 0.01)
    plain = ppo_loss(terms, torch.ones(2), targets, parts)
    found = ppo_loss(terms, torch.ones(2), replace(targets, weight=torch.tensor([0.5, 0.1])), parts)
    assert float(found.policy) == pytest.approx(-(0.5 * 1.0 + 0.1 * 3.0) / 2)
    for name in ("value", "entropy", "clip_fraction", "approx_kl"):
        assert torch.equal(getattr(found, name), getattr(plain, name))


def behind(**ppo: Any) -> Any:
    return tiny_config(rounds_behind=1, **ppo)


def older(student: Learner) -> dict[str, Any]:
    """A pair of other weights."""
    found = {}
    draw = torch.Generator().manual_seed(3)
    for role, network in student.networks.items():
        found[role] = copy.deepcopy(network)
        with torch.no_grad():
            for parameter in found[role].parameters():
                parameter.add_(0.05 * torch.randn(parameter.shape, generator=draw))
    return found


def test_a_round_played_by_the_pair_that_learns_is_the_update_without_the_setting() -> None:
    plain, told, same = learner(tiny_config()), learner(behind()), learner(behind())
    expected = plain.train(trajs(plain.config))
    told.play_with(None)
    report = told.train(trajs(told.config))
    same.play_with(copy.deepcopy(same.networks))
    weighted = same.train(trajs(same.config))
    assert weights_id(plain) == weights_id(told) == weights_id(same)
    for role, values in expected.as_dict().items():
        extra = {"rounds_behind": 0, "behind_weight": 1.0, "behind_kl": 0.0}
        assert report.as_dict()[role] == {**values, **extra}
        assert weighted.as_dict()[role] == {**values, **extra, "rounds_behind": 1}


def test_an_older_pair_gives_each_decision_its_weight() -> None:
    config = behind()
    student = learner(config)
    played = older(student)
    student.play_with(played)
    seen, report = captured_tables(student, config)
    for role, network in played.items():
        mine = [t for t in trajs(config) if t.role == role]
        steps = [s for t in mine for s in t.steps]
        fresh, other = learner(config), learner(config)
        other.networks[role].load_state_dict(network.state_dict())
        new, values = fresh._score(role, steps)
        old, _ = other._score(role, steps)
        weights = (new - old).exp().clamp(max=1.0)
        table = seen[role]
        # The clip is around the pair that learns, as without the setting.
        assert torch.equal(table.old_log_prob, new)
        assert torch.allclose(table.weight, weights, atol=1e-6)
        assert float(weights.min()) < 1.0
        advantages, returns, start = [], [], 0
        for t in mine:
            rows = slice(start, start + len(t.steps))
            a, r = gae(
                terminal_rewards(len(t.steps), t.score),
                values[rows],
                config.ppo.discount,
                config.ppo.gae_lambda,
                weights[rows],
            )
            advantages.append(a)
            returns.append(r)
            start = rows.stop
        adv = torch.cat(advantages)
        if config.ppo.normalize_advantages:
            adv = normalise(adv)
        assert torch.allclose(table.advantages, adv, atol=1e-5)
        assert torch.allclose(table.returns, torch.cat(returns), atol=1e-5)
        found = report.roles[role]
        assert found.rounds_behind == 1
        assert found.behind_weight == pytest.approx(float(weights.mean()), abs=1e-5)
        assert found.behind_kl == pytest.approx(float((old - new).mean()), abs=1e-5)


@pytest.mark.parametrize("micro", [None, 2])
def test_every_pass_over_a_decision_has_its_weight(
    monkeypatch: pytest.MonkeyPatch, micro: int | None
) -> None:
    config = behind()
    student = learner(config)
    student.micro_batch = micro
    student.play_with(older(student))
    seen: list[tuple[float, float]] = []

    def spy(terms: Any, value: Any, targets: Targets, weights: LossWeights) -> Any:
        assert targets.weight is not None
        seen.extend(zip(targets.old_log_prob.tolist(), targets.weight.tolist(), strict=True))
        return ppo_loss(terms, value, targets, weights)

    monkeypatch.setattr(trainer, "ppo_loss", spy)
    tables, _ = captured_tables(student, config)
    rows = [
        pair
        for table in tables.values()
        for pair in zip(table.old_log_prob.tolist(), table.weight.tolist(), strict=True)
    ]
    assert sorted(seen) == sorted(rows * config.ppo.epochs)


def test_the_pair_that_played_is_replaced_in_place_and_never_trained() -> None:
    config = behind()
    student = learner(config)
    first, second = older(student), copy.deepcopy(student.networks)
    student.play_with(first)
    held = dict(student.played or {})
    student.train(trajs(config))
    student.play_with(second)
    assert student.played is not None
    for role, network in student.played.items():
        assert network is held[role]  # a captured graph reads these very tensors
        for name, value in network.state_dict().items():
            assert torch.equal(value, second[role].state_dict()[name])
        assert not any(p.requires_grad for p in network.parameters())
    student.play_with(None)
    assert student.played is None


def test_a_run_without_the_setting_takes_no_other_pair_and_reports_nothing_of_it() -> None:
    student = learner(tiny_config())
    with pytest.raises(LearnerError, match="rounds_behind"):
        student.play_with(copy.deepcopy(student.networks))
    report = student.train(trajs(student.config)).as_dict()
    told = {"rounds_behind", "behind_weight", "behind_kl"}
    assert all(told.isdisjoint(values) for values in report.values())


def test_replayed_steps_read_the_weights_and_the_older_pair_of_their_own_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graphs, "backend_for", lambda _device: EagerBackend())
    config = behind()
    found = []
    for graphed in (False, True):
        student = Learner(
            config,
            networks(config),
            torch.device("cpu"),
            micro_batch=2,
            resident_bytes=1 << 26,
            cuda_graphs=graphed,
        )
        reports = []
        for played in (None, older(student), copy.deepcopy(student.networks)):
            student.play_with(played)
            reports.append(student.train(trajs(config)).as_dict())
        found.append((student, reports))
    (eager, eager_reports), (replayed, reports) = found
    assert reports == eager_reports
    same_state(eager, replayed)
    assert replayed.graph_stats is not None
    assert replayed.graph_stats.replays > 0
    assert replayed.graph_stats.score_replays > 0
