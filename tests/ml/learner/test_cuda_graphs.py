"""CUDA graph replay of the learner's micro-batch step and scoring passes (``cuda_graphs``):
opt-in, refused where it cannot run, and bit-identical to the eager path.

On a CPU the capture is emulated (a graph whose replay re-runs the captured body and copies the
results into the tensors the capture returned, as a CUDA replay rewrites its static buffers), so
the cache, the static inputs, the custom autograd node and the fallback run here; the real capture
runs in the CUDA-only tests at the end, skipped without a CUDA device.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner import graphs
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import trajectories
from areneon_ml.learner.imitation import TeacherSet, open_teacher
from areneon_ml.learner.trainer import Learner, LearnerError, configure_learner
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.network import ROLES, init_network
from areneon_ml.model.options import sheet_set

from scripts.learner_benchmark import training_inputs, with_sheets
from tests.ml.learner.support import (
    POLICY,
    edited_config,
    episode_lines,
    networks,
    stream_of,
    tiny_config,
)
from tests.ml.learner.test_anchor import anchored, other_anchors
from tests.ml.learner.test_anchor_threatened import threatening
from tests.ml.learner.test_aux_moves import aux_config
from tests.ml.learner.test_aux_opponent import opp_config
from tests.ml.learner.test_imitation import TEACHER_ID, imitating, teacher_steps, teacher_stream
from tests.ml.learner.test_search_distill import distilled
from tests.ml.learner.test_trainer import trajs
from tests.ml.learner.test_uniform_kl import uniform
from tests.ml.model.support import game

CPU = torch.device("cpu")
MICRO = 5  # does not divide the minibatch of 16, nor the 55 Battle steps: a last partial chunk


@pytest.fixture(autouse=True)
def deterministic() -> None:
    torch.use_deterministic_algorithms(True)


@cache
def sheet_streams() -> tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any], str]]:
    """The default stream and the teacher stream, every example with a synthetic sheet block (the
    benchmark's ``with_sheets``)."""
    picker = random.Random(0)  # make_stream's draw
    episodes = [(0, "p1"), (0, "p2"), (1, "p1")]
    examples = with_sheets(
        game(), [e for index, player in episodes for e in episode_lines(index, player, picker)]
    )
    work = stream_of(examples)
    text, manifest = stream_of(examples, TEACHER_ID)
    return work, (text, manifest, sha256_hex(jcs(manifest)))


def sheet_reading(config: RunConfig) -> bool:
    return sheet_set(config.model.encoder.options) is not None


def production_like(warmup: int | None = None, *, sheet: bool = False) -> RunConfig:
    """The shape of the production run: shared trunk, a Battle warm start with its anchor on a
    linear schedule, teacher imitation and a value warm-up; with ``sheet`` the network reads the
    opponent sheet."""
    digest = sheet_streams()[1][2] if sheet else teacher_stream()[2]

    def edit(config: dict[str, Any]) -> None:
        if sheet:
            config["model"]["encoder"]["options"] = {
                "opponent_sheet": training_inputs()["opponent_sheet"]
            }
        config["warm_start"] = {"battle": "b" * 64}
        config["model"]["options"] = {"shared_trunk": True}
        config["ppo"]["anchor"] = {
            "kl_micro": 100_000,
            "schedule": {"kind": "linear", "final_micro": 0, "generations": 8},
        }
        config["ppo"]["imitation"] = {
            "training_set_hash": digest,
            "coef_micro": 100_000,
            "share_ppm": 250_000,
            "schedule": {"kind": "constant"},
        }
        if warmup is not None:
            config["ppo"]["value_warmup"] = {"generations": warmup}

    return edited_config(edit)


def battle_anchor(config: RunConfig | None = None) -> dict[str, Any]:
    """A Battle anchor unlike the learner's network (another seed), of ``config``'s model (the
    tiny sample's by default)."""
    if config is None:
        return {"battle": other_anchors()["battle"]}
    return {"battle": init_network("battle", game(), config.model, 901)}


# -- an emulated capture on a CPU ---------------------------------------------------------------


def capture_end_after_oom() -> RuntimeError:
    """What the end of a CUDA capture raises after an out-of-memory error inside it: another
    error, whose context is the out-of-memory one."""
    try:
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError("operation failed due to a previous error during capture")  # noqa: B904
    except RuntimeError as error:
        return error


#: The error a failing capture raises, by kind.
FAILURES: dict[str, Callable[[], BaseException]] = {
    "capture": lambda: RuntimeError("operation not permitted when stream is capturing"),
    "oom": lambda: torch.cuda.OutOfMemoryError("CUDA out of memory"),
    "oom at capture end": capture_end_after_oom,
}


class EagerGraph:
    """A graph whose replay re-runs the captured body and writes the results into the tensors the
    capture returned: what a CUDA replay does to its static outputs."""

    def __init__(self, fail: str | None) -> None:
        self.fail = fail
        self.body: Callable[[], Any] | None = None
        self.result: Any = None
        self.replays = 0

    def capture(self, body: Callable[[], Any]) -> Any:
        if self.fail is not None:
            raise FAILURES[self.fail]()
        self.grad = torch.is_grad_enabled()
        self.body, self.result = body, body()
        return self.result

    def replay(self) -> None:
        assert self.body is not None
        self.replays += 1
        # A CUDA replay runs no Python: the kernels are those recorded in the capture's grad mode
        # (a step's with autograd on, even when the replay is called from inside an autograd
        # node's forward, where it is off; a scoring pass's with it off).
        with torch.set_grad_enabled(self.grad):
            fresh_results = self.body()
        for static, fresh in zip(self.result, fresh_results, strict=True):
            if static is not None:
                static.copy_(fresh)


class EagerBackend:
    """Emulated graphs; with ``fail``, the capture of graph number ``fail_at`` (from 0) and of
    every later one fails with that kind of error."""

    def __init__(self, fail: str | None = None, fail_at: int = 0) -> None:
        self.fail, self.fail_at = fail, fail_at
        self.graphs: list[EagerGraph] = []
        self.warmed = 0
        self.released = 0

    def warm(self, body: Callable[[], object]) -> None:
        self.warmed += 1
        body()

    def graph(self) -> EagerGraph:
        made = EagerGraph(self.fail if len(self.graphs) >= self.fail_at else None)
        self.graphs.append(made)
        return made

    def release(self) -> None:
        self.released += 1


@pytest.fixture
def emulated(monkeypatch: pytest.MonkeyPatch) -> EagerBackend:
    backend = EagerBackend()
    monkeypatch.setattr(graphs, "backend_for", lambda device: backend)
    return backend


def run(  # noqa: PLR0913
    config: RunConfig,
    tmp_path: Path,
    *,
    cuda_graphs: bool,
    anchors: dict[str, Any] | None = None,
    generation: int = 0,
    updates: int = 2,
    device: torch.device = CPU,
    micro: int = MICRO,
    resident: int | None = None,
) -> tuple[Learner, list[dict[str, Any]]]:
    student = Learner(
        config,
        networks(config),
        device,
        anchors,
        micro_batch=micro,
        resident_bytes=resident,
        cuda_graphs=cuda_graphs,
    )
    student.generation = generation
    teacher: TeacherSet | None
    if sheet_reading(config):
        encoders = {role: Encoder(game(), config.model.encoder) for role in ROLES}
        (work_text, work_manifest), (text, manifest, digest) = sheet_streams()
        work = trajectories(work_text, work_manifest, encoders, POLICY)
        path = tmp_path / "sheet-teacher.jsonl"
        path.write_text(text)
        teacher = open_teacher(path, manifest, digest, encoders)
    else:
        work = trajs(config)
        teacher = teacher_steps(config, tmp_path) if config.ppo.imitation is not None else None
    reports = [student.train(work, None, teacher).as_dict() for _ in range(updates)]
    return student, reports


def same_state(one: Learner, other: Learner) -> None:
    """Every parameter and every optimiser state of the two learners, to the bit."""
    for role in ROLES:
        mine, theirs = one.networks[role].state_dict(), other.networks[role].state_dict()
        assert mine.keys() == theirs.keys()
        for key in mine:
            assert torch.equal(mine[key].cpu(), theirs[key].cpu()), (role, key)
    for (opt_a, _), (opt_b, _) in zip(
        one.optimiser_groups(), other.optimiser_groups(), strict=True
    ):
        state_a, state_b = opt_a.state_dict()["state"], opt_b.state_dict()["state"]
        assert state_a.keys() == state_b.keys()
        for index in state_a:
            for name, value in state_a[index].items():
                assert torch.equal(value.cpu(), state_b[index][name].cpu()), (index, name)


# -- the flag is opt-in and refused where it cannot run ----------------------------------------


def test_the_flag_is_off_by_default() -> None:
    config = tiny_config()
    student = Learner(config, networks(config), CPU, micro_batch=MICRO)
    assert student.cuda_graphs is False
    assert student.graph_stats is None


def test_a_cpu_learner_refuses_the_flag() -> None:
    config = tiny_config()
    with pytest.raises(LearnerError, match="cuda_graphs needs a CUDA device"):
        Learner(config, networks(config), CPU, micro_batch=MICRO, cuda_graphs=True)


def test_the_flag_needs_a_micro_batch() -> None:
    config = tiny_config()
    with pytest.raises(LearnerError, match="cuda_graphs needs a learner micro-batch"):
        Learner(config, networks(config), CPU, cuda_graphs=True)


@pytest.mark.parametrize(
    ("make", "block"),
    [
        (aux_config, "ppo.aux_moves"),
        (opp_config, "ppo.aux_opponent"),
        (lambda: uniform(coef=1_000_000), "ppo.uniform_kl"),
        (lambda: distilled(coef_micro=1_000_000), "ppo.search_distill"),
        (lambda: threatening(other=200_000, hot=900_000), "ppo.anchor.threatened"),
    ],
)
def test_a_term_with_host_reads_is_refused(make: Callable[[], RunConfig], block: str) -> None:
    config = make()
    anchors = other_anchors() if config.ppo.anchor is not None else None
    with pytest.raises(LearnerError, match=f"cuda_graphs cannot capture {block}"):
        Learner(config, networks(config), CPU, anchors, micro_batch=MICRO, cuda_graphs=True)


# -- the emulated replay equals the eager step to the bit --------------------------------------


@pytest.mark.parametrize(
    ("name", "make", "anchors", "generation"),
    [
        ("plain", tiny_config, None, 0),
        (
            "mirrored passes",
            lambda: tiny_config(epochs=4, mirrored_passes={"old_probability": "picture"}),
            None,
            0,
        ),
        ("anchor", anchored, lambda _config: other_anchors(), 0),
        ("imitation", lambda: imitating(coef=1_000_000, share=1_000_000), None, 0),
        ("production, policy updates", lambda: production_like(2), battle_anchor, 3),
        ("production, value warm-up", lambda: production_like(2), battle_anchor, 0),
        (
            "production with the opponent sheet",
            lambda: production_like(2, sheet=True),
            battle_anchor,
            3,
        ),
        ("opponent sheet, value warm-up", lambda: production_like(2, sheet=True), battle_anchor, 0),
    ],
)
def test_the_replayed_update_is_the_eager_update_to_the_bit(  # noqa: PLR0913, PLR0917
    name: str,
    make: Callable[[], RunConfig],
    anchors: Callable[[RunConfig], dict[str, Any]] | None,
    generation: int,
    emulated: EagerBackend,
    tmp_path: Path,
) -> None:
    config = make()
    eager, eager_reports = run(
        config,
        tmp_path,
        cuda_graphs=False,
        anchors=None if anchors is None else anchors(config),
        generation=generation,
    )
    replayed, replayed_reports = run(
        config,
        tmp_path,
        cuda_graphs=True,
        anchors=None if anchors is None else anchors(config),
        generation=generation,
    )
    assert replayed_reports == eager_reports, name
    same_state(eager, replayed)
    stats = replayed.graph_stats
    assert stats is not None
    assert stats.failure is None
    # two graphs per step, one per scoring pass
    assert 2 * stats.captures + stats.score_captures == len(emulated.graphs)
    assert stats.captures > 0
    assert stats.score_captures > 0
    # every signature seen twice or more is replayed, not captured again
    assert stats.replays > stats.captures
    assert stats.score_replays > stats.score_captures
    assert stats.eager == 0


def test_a_learner_may_capture_the_steps_alone(emulated: EagerBackend, tmp_path: Path) -> None:
    config = production_like(2)
    eager, eager_reports = run(
        config, tmp_path, cuda_graphs=False, anchors=battle_anchor(), generation=3, resident=1 << 26
    )
    student = Learner(
        config,
        networks(config),
        CPU,
        battle_anchor(),
        micro_batch=MICRO,
        resident_bytes=1 << 26,
        cuda_graphs=True,
        graph_scoring=False,
    )
    student.generation = 3
    teacher = teacher_steps(config, tmp_path)
    reports = [student.train(trajs(config), None, teacher).as_dict() for _ in range(2)]
    assert reports == eager_reports
    same_state(eager, student)
    stats = student.graph_stats
    assert stats is not None
    assert stats.replays > 0
    assert (stats.score_captures, stats.score_replays, stats.score_eager) == (0, 0, 0)


def test_the_resident_store_is_replayed_to_the_bit(emulated: EagerBackend, tmp_path: Path) -> None:
    config = production_like(2)
    eager, eager_reports = run(
        config, tmp_path, cuda_graphs=False, anchors=battle_anchor(), generation=3, resident=1 << 26
    )
    replayed, replayed_reports = run(
        config, tmp_path, cuda_graphs=True, anchors=battle_anchor(), generation=3, resident=1 << 26
    )
    assert replayed_reports == eager_reports
    same_state(eager, replayed)
    stats = replayed.graph_stats
    assert stats is not None
    # resident chunks share their store's widths: every full chunk of a pass replays one capture
    assert stats.score_replays > stats.score_eager > 0


def scheduled_entropy(config: RunConfig) -> RunConfig:
    """``config`` with a linear entropy schedule: a new coefficient every policy update."""

    def edit(raw: dict[str, Any]) -> None:
        raw["ppo"]["entropy_schedule"] = {"kind": "linear", "final_micro": 0, "generations": 8}

    edited = dict(config.raw)
    edited["ppo"] = dict(config.raw["ppo"])
    edit(edited)
    return read_run_config(edited)


def test_a_scheduled_entropy_coefficient_needs_no_new_capture(
    emulated: EagerBackend, tmp_path: Path
) -> None:
    constant = production_like(2)
    config = scheduled_entropy(constant)
    eager, eager_reports = run(
        config, tmp_path, cuda_graphs=False, anchors=battle_anchor(), generation=3, updates=5
    )
    replayed, replayed_reports = run(
        config, tmp_path, cuda_graphs=True, anchors=battle_anchor(), generation=3, updates=5
    )
    # the control: the same updates with one entropy coefficient (the batches' own shapes still
    # vary between updates, as the teacher draw does)
    control, _ = run(
        constant, tmp_path, cuda_graphs=True, anchors=battle_anchor(), generation=3, updates=5
    )
    coefficients = {r["battle"]["entropy_coef_micro"] for r in replayed_reports}
    assert len(coefficients) == 5  # the coefficient moved every update
    stats, control_stats = replayed.graph_stats, control.graph_stats
    assert stats is not None
    assert control_stats is not None
    assert stats.captures == control_stats.captures
    assert stats.eager == 0
    assert replayed_reports == eager_reports
    same_state(eager, replayed)


def test_a_learner_over_its_signature_limit_drops_the_least_recently_replayed(
    emulated: EagerBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = production_like(2)
    kwargs: dict[str, Any] = {"anchors": battle_anchor(), "generation": 3, "updates": 4}
    eager, eager_reports = run(config, tmp_path, cuda_graphs=False, **kwargs)
    control, _ = run(config, tmp_path, cuda_graphs=True, **kwargs)
    assert control.graph_stats is not None
    distinct = control.graph_stats.captures  # every signature the run meets, none dropped
    assert distinct >= 2
    assert control.graph_stats.step_evictions == 0
    limit = max(1, distinct // 2)
    monkeypatch.setattr(graphs, "GRAPH_LIMIT", limit)
    replayed_after_eviction: list[int] = []
    original = graphs.StepGraphs.run

    def spy(self: graphs.StepGraphs, *args: Any, **kwargs: Any) -> Any:
        before = (self.stats.replays, self.stats.captures)
        out = original(self, *args, **kwargs)
        replayed_only = (self.stats.replays, self.stats.captures) == (before[0] + 1, before[1])
        if replayed_only and self.stats.step_evictions > 0:
            replayed_after_eviction.append(self.stats.replays)
        return out

    monkeypatch.setattr(graphs.StepGraphs, "run", spy)
    replayed, replayed_reports = run(config, tmp_path, cuda_graphs=True, **kwargs)
    assert replayed_reports == eager_reports
    same_state(eager, replayed)
    stats = replayed.graph_stats
    assert stats is not None
    assert stats.failure is None
    assert stats.eager == 0  # nothing runs eagerly for want of room
    assert stats.step_evictions > 0
    # a signature dropped may come back and is captured again, at most once per drop
    assert distinct <= stats.captures <= distinct + stats.step_evictions
    assert replayed_after_eviction  # a recurring signature still replays once others were dropped


def test_the_least_recently_replayed_step_is_the_one_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graphs, "GRAPH_LIMIT", 2)
    weight = torch.nn.Parameter(torch.ones(3))
    step_graphs = graphs.StepGraphs(EagerBackend())
    x = torch.ones(3)
    for name in ["a", "b", "a", "c", "a", "b"]:
        step_graphs.run(name, linear_step(weight), [weight], [x])
    stats = step_graphs.stats
    # a, b captured; a replayed (so b is the older); c drops b; a replayed; b captured, dropping c
    # (a capture is followed by its replay: six replays in all)
    assert (stats.captures, stats.replays, stats.step_evictions, stats.eager) == (4, 6, 2, 0)


def linear_step(weight: torch.Tensor) -> Callable[..., tuple[torch.Tensor, ...]]:
    def step(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return ((weight * x).sum(),)

    return step


def test_a_step_with_its_backward_to_come_is_never_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graphs, "GRAPH_LIMIT", 1)
    weight = torch.nn.Parameter(torch.ones(3))
    step_graphs = graphs.StepGraphs(EagerBackend())
    x = torch.ones(3)
    first = step_graphs.run("a", linear_step(weight), [weight], [x])
    second = step_graphs.run("b", linear_step(weight), [weight], [x])
    assert step_graphs.stats.step_evictions == 0  # both are in flight: over the limit, kept
    torch.autograd.backward(first[0])  # a's backward has run
    del second  # b's node is dropped without its backward
    step_graphs.run("c", linear_step(weight), [weight], [x])
    assert step_graphs.stats.step_evictions == 2  # a and b made room for c
    assert weight.grad is not None
    assert torch.equal(weight.grad, torch.ones(3))  # a's gradient, from its own graph


def test_a_failed_capture_turns_graphs_off_and_the_update_stays_eager(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = EagerBackend(fail="capture")
    monkeypatch.setattr(graphs, "backend_for", lambda device: backend)
    config = production_like(2)
    eager, eager_reports = run(
        config, tmp_path, cuda_graphs=False, anchors=battle_anchor(), generation=3
    )
    replayed, replayed_reports = run(
        config, tmp_path, cuda_graphs=True, anchors=battle_anchor(), generation=3
    )
    assert replayed_reports == eager_reports
    same_state(eager, replayed)
    stats = replayed.graph_stats
    assert stats is not None
    assert stats.failure == "RuntimeError"
    assert stats.captures == 0
    assert stats.replays == 0
    assert len(backend.graphs) == 1  # tried once, then never again
    assert stats.as_dict()["failure"] == "RuntimeError"
    assert backend.released == 0  # nothing captured, nothing to free


@pytest.mark.parametrize("kind", ["oom", "oom at capture end"])
def test_an_out_of_memory_capture_frees_every_graph_and_the_rest_runs_eagerly(
    kind: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # the fifth graph's capture runs out of memory (scoring passes come first: three of them are
    # captured, then a step's backward graph fails after its forward graph)
    backend = EagerBackend(fail=kind, fail_at=4)
    monkeypatch.setattr(graphs, "backend_for", lambda device: backend)
    config = production_like(2)
    eager, eager_reports = run(
        config, tmp_path, cuda_graphs=False, anchors=battle_anchor(), generation=3
    )
    replayed, replayed_reports = run(
        config, tmp_path, cuda_graphs=True, anchors=battle_anchor(), generation=3
    )
    assert replayed_reports == eager_reports
    same_state(eager, replayed)
    stats = replayed.graph_stats
    assert stats is not None
    assert stats.failure == "OutOfMemoryError"
    assert (stats.score_captures, stats.captures) == (3, 0)
    assert backend.released == 1
    assert len(backend.graphs) == 5  # never tried again
    # the captured passes are dropped with the pool: none of them is replayed after the failure
    replays_at_failure = stats.score_replays
    replayed.train(trajs(config), None, teacher_steps(config, tmp_path))
    assert stats.score_replays == replays_at_failure
    assert stats.replays == 0


# -- the scoring graphs at the StepGraphs seam -----------------------------------------------------


def doubled(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (x * 2.0, x.sum())


def test_a_scoring_signature_is_captured_when_seen_again_and_replays_are_the_callers_own() -> None:
    backend = EagerBackend()
    step_graphs = graphs.StepGraphs(backend)
    first = torch.arange(4.0)
    eager = step_graphs.score("a", doubled, [first])
    assert (step_graphs.stats.score_eager, step_graphs.stats.score_captures) == (1, 0)
    captured = step_graphs.score("a", doubled, [first + 1])
    assert step_graphs.stats.score_captures == 1
    replayed = step_graphs.score("a", doubled, [first + 2])
    assert step_graphs.stats.score_replays == 2
    assert torch.equal(eager[0], first * 2.0)
    # each result keeps its own values although the graph's outputs were written again
    assert torch.equal(captured[0], (first + 1) * 2.0)
    assert torch.equal(replayed[0], (first + 2) * 2.0)
    assert torch.equal(replayed[1], (first + 2).sum())
    assert not replayed[0].requires_grad
    assert len(backend.graphs) == 1
    assert backend.warmed == 1


def test_scoring_signatures_past_their_limit_drop_the_least_recently_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graphs, "SCORE_GRAPH_LIMIT", 1)
    step_graphs = graphs.StepGraphs(EagerBackend())
    x = torch.ones(3)
    for name in ["a", "a", "b", "b", "a", "a", "a"]:
        assert torch.equal(step_graphs.score(name, doubled, [x])[0], x * 2.0)
    stats = step_graphs.stats
    # a captured at its second sighting; b's capture drops it; a seen again is a first sighting
    # (eager), is captured at the next and drops b, then replays (a capture is followed by its
    # replay)
    assert (stats.score_captures, stats.score_evictions) == (3, 2)
    assert (stats.score_replays, stats.score_eager) == (4, 3)


def test_the_memory_of_signatures_seen_once_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graphs, "SIGHTED_LIMIT", 2)
    step_graphs = graphs.StepGraphs(EagerBackend())
    x = torch.ones(3)
    # "c" finds the memory full and clears it, so "a" counts as new again
    for name in ["a", "b", "c", "a"]:
        step_graphs.score(name, doubled, [x])
    assert step_graphs.stats.score_captures == 0
    step_graphs.score("a", doubled, [x])
    assert step_graphs.stats.score_captures == 1


def test_a_failed_scoring_capture_turns_the_graphs_off() -> None:
    backend = EagerBackend(fail="capture")
    step_graphs = graphs.StepGraphs(backend)
    x = torch.ones(3)
    results = [step_graphs.score("a", doubled, [x]) for _ in range(3)]
    stats = step_graphs.stats
    assert stats.failure == "RuntimeError"
    assert (stats.score_captures, stats.score_eager) == (0, 3)
    assert len(backend.graphs) == 1
    assert all(torch.equal(r[0], x * 2.0) for r in results)


def test_an_out_of_memory_scoring_capture_frees_the_pool() -> None:
    backend = EagerBackend(fail="oom at capture end", fail_at=1)
    step_graphs = graphs.StepGraphs(backend)
    x = torch.ones(3)
    for name in ["a", "a", "b", "b", "a"]:
        assert torch.equal(step_graphs.score(name, doubled, [x])[0], x * 2.0)
    stats = step_graphs.stats
    assert stats.failure == "OutOfMemoryError"
    assert backend.released == 1
    # "a" was captured before the failure and dropped with the pool: it runs eagerly after it
    assert (stats.score_captures, stats.score_replays, stats.score_eager) == (1, 1, 4)


def test_an_exception_chain_that_loops_ends_the_out_of_memory_walk() -> None:
    one, other = RuntimeError("one"), RuntimeError("other")
    one.__context__, other.__context__ = other, one
    assert not graphs.out_of_memory(one)
    other.__cause__ = torch.cuda.OutOfMemoryError("CUDA out of memory")
    assert graphs.out_of_memory(one)


def test_a_chunks_shares_are_graph_inputs_and_not_part_of_the_signature(
    emulated: EagerBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = production_like(2)
    kwargs: dict[str, Any] = {"anchors": battle_anchor(), "generation": 3, "updates": 3}
    eager, eager_reports = run(config, tmp_path, cuda_graphs=False, **kwargs)
    pairs: list[tuple[Any, tuple[float, ...]]] = []
    current: dict[str, tuple[float, ...]] = {}
    original_terms, original_run = Learner._replayed_terms, graphs.StepGraphs.run

    def spy_terms(self: Learner, *args: Any) -> Any:
        current["shares"] = args[5]  # role, table, warm, index, weights, shares, ...
        return original_terms(self, *args)

    def spy_run(self: graphs.StepGraphs, signature: Any, *rest: Any) -> Any:
        pairs.append((signature, current["shares"]))
        return original_run(self, signature, *rest)

    monkeypatch.setattr(Learner, "_replayed_terms", spy_terms)
    monkeypatch.setattr(graphs.StepGraphs, "run", spy_run)
    replayed, replayed_reports = run(config, tmp_path, cuda_graphs=True, **kwargs)
    shares_by_signature: dict[Any, set[tuple[float, ...]]] = {}
    for signature, shares in pairs:
        shares_by_signature.setdefault(signature, set()).add(shares)
    assert len({shares for _, shares in pairs}) > 1  # the shares vary between chunks
    # one signature met with different shares is one capture: they did not make new signatures
    assert any(len(found) > 1 for found in shares_by_signature.values())
    stats = replayed.graph_stats
    assert stats is not None
    assert stats.captures == len(shares_by_signature)
    assert stats.eager == 0
    assert replayed_reports == eager_reports
    same_state(eager, replayed)


# -- the CUDA backend's calls, with torch.cuda faked ---------------------------------------------


class FakeStream:
    def __init__(self, log: list[str], name: str) -> None:
        self.log, self.name = log, name

    def wait_stream(self, other: FakeStream) -> None:
        self.log.append(f"{self.name}.wait({other.name})")


def test_the_cuda_backend_warms_on_a_side_stream_and_captures_into_one_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    side, current = FakeStream(log, "side"), FakeStream(log, "current")
    made: list[str] = []

    class FakeGraph:
        def replay(self) -> None:
            log.append("replay")

    class Context:
        def __init__(self, entry: str) -> None:
            self.entry = entry

        def __enter__(self) -> None:
            log.append(f"enter({self.entry})")

        def __exit__(self, *args: object) -> None:
            log.append(f"exit({self.entry})")

    def stream_factory(device: Any = None) -> FakeStream:
        made.append("stream")
        return side

    monkeypatch.setattr(torch.cuda, "Stream", stream_factory)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "pool")
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: Context(s.name))
    monkeypatch.setattr(
        torch.cuda, "graph", lambda g, pool, stream: Context(f"graph:{pool}:{stream.name}")
    )
    backend = graphs.backend_for(torch.device("cuda", 0))
    backend.warm(lambda: log.append("body"))
    first, second = backend.graph(), backend.graph()

    def body() -> int:
        log.append("captured")
        return 7

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: log.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("empty_cache"))
    assert first.capture(body) == 7
    second.replay()
    backend.release()
    assert made == ["stream"]  # one side stream for every warm-up and capture
    assert log == [
        "side.wait(current)",
        "enter(side)",
        "body",
        "exit(side)",
        "current.wait(side)",
        "enter(graph:pool:side)",
        "captured",
        "exit(graph:pool:side)",
        "replay",
        "synchronize",
        "empty_cache",
    ]


def test_there_is_no_backend_off_a_cuda_device() -> None:
    with pytest.raises(graphs.GraphUnavailable):
        graphs.backend_for(CPU)


# -- the real capture: CUDA only ------------------------------------------------------------------

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@needs_cuda
@pytest.mark.parametrize("sheet", [False, True])
@pytest.mark.parametrize("micro", [MICRO, 16])
@pytest.mark.parametrize("generation", [0, 3])
def test_a_cuda_replay_is_the_eager_cuda_update_to_the_bit(
    sheet: bool, micro: int, generation: int, tmp_path: Path
) -> None:
    config = production_like(2, sheet=sheet)
    device = configure_learner(
        type("Placement", (), {"device": "cuda", "threads": torch.get_num_threads()})()
    )
    runs = [
        run(
            config,
            tmp_path,
            cuda_graphs=graphed,
            anchors=battle_anchor(config),
            generation=generation,
            device=device,
            micro=micro,
            resident=1 << 28,
        )
        for graphed in (False, False, True)
    ]
    (first, first_reports), (again, again_reports), (replayed, replayed_reports) = runs
    # the eager CUDA update repeats itself to the bit, so the replay is held to the bit too
    same_state(first, again)
    assert first_reports == again_reports
    same_state(first, replayed)
    assert replayed_reports == first_reports
    stats = replayed.graph_stats
    assert stats is not None
    assert stats.failure is None
    assert stats.replays > 0
    assert stats.score_replays > 0


@needs_cuda
def test_a_scheduled_entropy_coefficient_replays_on_cuda_to_the_bit(tmp_path: Path) -> None:
    constant = production_like(2, sheet=True)
    config = scheduled_entropy(constant)
    device = configure_learner(
        type("Placement", (), {"device": "cuda", "threads": torch.get_num_threads()})()
    )

    def go(conf: RunConfig, graphed: bool) -> tuple[Learner, list[dict[str, Any]]]:
        return run(
            conf,
            tmp_path,
            cuda_graphs=graphed,
            anchors=battle_anchor(conf),
            generation=3,
            updates=4,
            device=device,
            micro=16,
            resident=1 << 28,
        )

    (eager, eager_reports), (replayed, replayed_reports) = go(config, False), go(config, True)
    control, _ = go(constant, True)
    same_state(eager, replayed)
    assert replayed_reports == eager_reports
    stats, control_stats = replayed.graph_stats, control.graph_stats
    assert stats is not None
    assert control_stats is not None
    assert stats.captures == control_stats.captures
    assert stats.failure is None
