"""The operational resident store (``--learner-resident-mb``, #1689): with a role's decisions held
on the device and each minibatch gathered there, every gradient, report and weight is the bytes of
the default ``collate`` path, for every learner option, whole and micro-batched; a budget the
decisions do not fit keeps the default path."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.trainer import Learner, LearnerError, _Passes
from areneon_ml.model.batch import ResidentQueries, collate
from areneon_ml.model.network import ROLES

from tests.ml.learner.support import networks, tiny_config
from tests.ml.learner.test_micro_batch import CASES, CPU, MICRO, run
from tests.ml.learner.test_trainer import trajs

BIG = 1 << 40


@pytest.fixture(autouse=True)
def deterministic() -> None:
    torch.use_deterministic_algorithms(True)


def same_run(name: str, micro: int | None, tmp_path: Path, budget: int) -> None:
    case = CASES[name]()
    plain, report, grads = run(case, micro, tmp_path)
    kept, report_kept, grads_kept = run(case, micro, tmp_path, budget)
    assert report == report_kept
    assert len(grads) == len(grads_kept)
    for step, step_kept in zip(grads, grads_kept, strict=True):
        for one, other in zip(step, step_kept, strict=True):
            assert torch.equal(one, other)
    for role in ROLES:
        for (key, one), (_, other) in zip(
            plain.networks[role].state_dict().items(),
            kept.networks[role].state_dict().items(),
            strict=True,
        ):
            assert torch.equal(one, other), key


@pytest.mark.parametrize("name", sorted(CASES))
def test_resident_gradients_reports_and_weights_are_bit_identical(
    name: str, tmp_path: Path
) -> None:
    same_run(name, None, tmp_path, BIG)


@pytest.mark.parametrize("name", ["plain", "anchor-threatened", "uniform-kl-anchor"])
def test_resident_is_bit_identical_when_micro_batched(name: str, tmp_path: Path) -> None:
    same_run(name, MICRO, tmp_path, BIG)


def test_decisions_that_do_not_fit_keep_the_default_path(tmp_path: Path) -> None:
    same_run("anchor", None, tmp_path, 1)


def test_a_device_without_room_for_the_store_keeps_the_default_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget allows it and the device does not: other programs hold memory there too."""

    def full(*_args: object, **_kwargs: object) -> None:
        raise torch.cuda.OutOfMemoryError("no room")

    case = CASES["plain"]()
    plain, report, _ = run(case, None, tmp_path)
    monkeypatch.setattr(ResidentQueries, "_append", full, raising=False)
    kept, report_kept, _ = run(case, None, tmp_path, BIG)
    assert report == report_kept
    assert {passes["store"] for passes in kept.last_passes().values()} == {"too_big"}
    assert kept._resident_used == 0
    for role in ROLES:
        for one, other in zip(
            plain.networks[role].parameters(), kept.networks[role].parameters(), strict=True
        ):
            assert torch.equal(one, other)


def test_a_budget_must_be_positive() -> None:
    with pytest.raises(LearnerError, match="resident budget"):
        Learner(tiny_config(), networks(tiny_config()), CPU, resident_bytes=0)


@pytest.mark.parametrize(("budget", "used"), [(BIG, True), (1, False), (None, False)])
def test_the_store_is_read_exactly_when_the_decisions_fit(
    budget: int | None, used: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    original = ResidentQueries.gather

    def spy(self: ResidentQueries, index: Sequence[int]) -> Any:
        calls.append(len(index))
        return original(self, index)

    monkeypatch.setattr(ResidentQueries, "gather", spy)
    run(CASES["plain"](), None, tmp_path, budget)
    assert bool(calls) is used


def test_one_budget_covers_every_store_of_the_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = CASES["plain"]()
    work = trajs(case.config)
    sizes = {
        role: ResidentQueries.estimate([s.query for t in work if t.role == role for s in t.steps])
        for role in ROLES
    }
    built: list[int] = []
    original = ResidentQueries.__init__

    def record(self: ResidentQueries, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        built.append(self.nbytes)  # only a store that was built

    monkeypatch.setattr(ResidentQueries, "__init__", record)
    # each role fits alone; both together do not: the second to be built is refused
    run(case, None, tmp_path, sum(sizes.values()) - 1)
    assert len(built) == 1
    built.clear()
    run(case, None, tmp_path, sum(sizes.values()))
    assert sorted(built) == sorted(sizes.values())


@pytest.mark.parametrize("name", ["imitation", "shared-trunk-imitation"])
@pytest.mark.parametrize("micro", [None, MICRO])
def test_with_a_store_no_query_is_collated_on_the_host_during_the_update(
    name: str, micro: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drawn teacher steps are held on the device as the decisions are: the frozen and the
    after cross-entropy and every minibatch's teacher part are gathered, not collated."""
    collated: list[int] = []
    original = collate

    def spy(queries: Sequence[Any]) -> Any:
        collated.append(len(queries))
        return original(queries)

    monkeypatch.setattr("areneon_ml.learner.trainer.collate", spy)
    run(CASES[name](), micro, tmp_path, BIG)
    assert collated == []
    run(CASES[name](), micro, tmp_path, None)
    assert collated


def test_a_table_holds_its_chosen_candidates_and_threat_flags_on_the_device() -> None:
    case = CASES["anchor-threatened"]()
    student = Learner(case.config, networks(case.config), CPU, dict(case.anchors or {}))
    work = case.work if case.work is not None else trajs(case.config)
    table = student._table("battle", [t for t in work if t.role == "battle"], True)
    assert table.chosen is not None
    assert table.threatened is not None
    assert torch.equal(table.chosen, torch.tensor([s.chosen for s in table.steps]))
    assert torch.equal(table.threatened, torch.tensor([bool(s.threatened) for s in table.steps]))
    assert table.threatened.any()


@pytest.mark.parametrize("name", ["plain", "shared-trunk"])
@pytest.mark.parametrize("micro", [None, MICRO])
def test_the_passes_say_what_the_minibatches_held(
    name: str, micro: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained: dict[str, list[tuple[int, int]]] = {role: [] for role in ROLES}
    original = Learner._minibatch_loss

    def spy(
        self: Learner, role: str, table: Any, warm: bool, index: list[int], *rest: Any, **named: Any
    ) -> Any:
        own = [table.steps[i].query.pending.shape[0] for i in index]
        trained[role].append((sum(own), max(own) * len(own)))
        return original(self, role, table, warm, index, *rest, **named)

    monkeypatch.setattr(Learner, "_minibatch_loss", spy)
    student, _, _ = run(CASES[name](), micro, tmp_path)
    found = student.last_passes()
    assert sorted(found) == sorted(ROLES)
    for role, passes in found.items():
        assert passes["passes"] == len(trained[role])
        assert passes["candidates"] == sum(real for real, _ in trained[role])
        assert passes["padded_candidates"] == sum(padded for _, padded in trained[role])


@pytest.mark.parametrize(("budget", "store"), [(BIG, "held"), (1, "too_big"), (None, "off")])
def test_the_passes_say_whether_the_store_was_used(
    budget: int | None, store: str, tmp_path: Path
) -> None:
    student, _, _ = run(CASES["plain"](), None, tmp_path, budget)
    assert {passes["store"] for passes in student.last_passes().values()} == {store}


def test_the_figures_of_the_passes_are_whole_numbers() -> None:
    passes = _Passes("held", [2, 10, 3, 5, 4])
    for index in ([0, 1], [2, 3], [4], [1, 1, 0]):
        passes.add(index)
    assert passes.as_dict() == {
        "store": "held",
        "passes": 4,
        "candidates": 46,
        "padded_candidates": 20 + 10 + 4 + 30,
        "width_median": 5,
        "width_max": 10,
        "mean_median": 4,
        "mean_max": 7,
    }
