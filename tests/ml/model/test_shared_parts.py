"""``shared_parts``: the Battle head on real candidates alone, each slot action computed once.

It is the default path's function up to float rounding, for every candidate layout, and so are the
gradients of every parameter; padding and repeats cost nothing.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from areneon_ml.model.batch import collate
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.model.network import PolicyNetwork, init_network

from tests.ml.model.support import TINY_MODEL, encoder, game, sample
from tests.ml.model.test_candidate_parts import CASES, on

LOWEST = torch.finfo(torch.float32).min


def cut(query: EncodedQuery, keep: slice) -> EncodedQuery:
    """The query with only some of its candidates."""
    names = ("cand_cat", "cand_tok", "team_tok", "pending", "cand_num")
    held = {name: getattr(query, name) for name in names}
    found: dict[str, Any] = {k: None if v is None else v[keep] for k, v in held.items()}
    return replace(query, **found)


def of_case(name: str) -> tuple[Any, list[EncodedQuery]]:
    """A network of the layout and decisions of 1, 2, 3 and all candidates."""
    found = [(e, e.encode(q)) for e, q in CASES[name]()]
    queries = [q for _, q in found if q.kind == "battle"][:12]
    network = init_network("battle", game(), replace(TINY_MODEL, encoder=found[0][0].config), 3)
    return network, [
        *(cut(q, slice(k, 2 * k + 1)) for k, q in enumerate(queries[:3])),
        *queries,
    ]


def gradients(network: Any, batch: Any) -> tuple[torch.Tensor, Any, dict[str, torch.Tensor]]:
    network.zero_grad(set_to_none=True)
    out = network(batch)
    logp = torch.log_softmax(out.logits, -1).masked_fill(~batch.cand_mask, 0.0)
    loss = (logp * torch.linspace(-1, 1, logp.shape[1])).sum(1).mean() + (out.value**2).mean()
    loss.backward()
    return (
        loss.detach(),
        out,
        {n: p.grad for n, p in network.named_parameters() if p.grad is not None},
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_logits_and_every_parameters_gradient_are_the_default_paths(name: str) -> None:
    network, queries = of_case(name)
    batch = collate(queries)
    loss, out, grads = gradients(network, batch)
    network.shared_parts = True
    loss_s, out_s, grads_s = gradients(network, batch)
    assert torch.equal(out.value, out_s.value)  # the trunk and the value are not touched
    keep = batch.cand_mask
    assert keep.sum(1).min() == 1
    torch.testing.assert_close(out_s.logits[keep], out.logits[keep], rtol=1e-4, atol=1e-5)
    assert (out_s.logits[~keep] == LOWEST).all()
    torch.testing.assert_close(loss_s, loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == grads_s.keys()
    for parameter, grad in grads.items():
        apart = float((grads_s[parameter] - grad).norm())
        assert apart <= 1e-4 * float(grad.norm()) + 1e-6, parameter


def test_the_logits_do_not_depend_on_the_padding() -> None:
    network, queries = of_case("plain")
    network.shared_parts = True
    together = network(collate(queries)).logits
    for row, query in enumerate(queries):
        alone = network(collate([query])).logits[0]
        torch.testing.assert_close(together[row, : alone.shape[0]], alone, rtol=1e-4, atol=1e-5)


def test_each_slot_action_of_a_decision_is_computed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    network, queries = of_case("plain")
    batch = collate(queries)
    rows: list[int] = []
    real = PolicyNetwork._slot_part

    def spy(self: Any, s: int, cat: torch.Tensor, *rest: Any) -> torch.Tensor:
        rows.append(cat.shape[:-1].numel())
        return real(self, s, cat, *rest)

    monkeypatch.setattr(PolicyNetwork, "_slot_part", spy)
    network(batch)
    network.shared_parts = True
    network(batch)
    different = [
        sum(
            len(
                {
                    (*c.tolist(), *t.tolist())
                    for c, t in zip(q.cand_cat[:, s], q.cand_tok[:, s], strict=True)
                }
            )
            for q in queries
        )
        for s in range(2)
    ]
    assert rows == [batch.cand_mask.numel()] * 2 + different
    assert sum(different) < int(batch.cand_mask.sum())


def test_a_batch_of_another_layout_is_refused_as_on_the_default_path() -> None:
    network = init_network("battle", game(), TINY_MODEL, 3)
    network.shared_parts = True
    query = sample("policy-query/valid/battle.json")
    with pytest.raises(ValueError, match="candidate columns"):
        network(collate([on(candidate_matchup=True).encode(query)]))


def test_a_preview_network_and_the_checkpoint_are_left_as_they_are() -> None:
    network = init_network("preview", game(), TINY_MODEL, 3)
    batch = collate([encoder().encode(sample("policy-query/valid/preview.json"))])
    before, names = network(batch).logits, list(network.state_dict())
    network.shared_parts = True
    assert torch.equal(network(batch).logits, before)
    assert list(network.state_dict()) == names
