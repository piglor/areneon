"""Learner throughput options that change no training number: the optimiser's per-tensor loop,
foreach and default paths agree to the bit; the host-to-device prefetch only moves copies (the
batch sequence and every byte of a run equal the default path's); fused Adam is opt-in."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from areneon_ml.learner import transfer
from areneon_ml.learner.trainer import Learner, LearnerError, to_device
from areneon_ml.model.batch import Batch, collate
from areneon_ml.model.network import ROLES

from tests.ml.learner.support import networks, tiny_config
from tests.ml.learner.test_trainer import trajs

CPU = torch.device("cpu")
MICRO = 5


@pytest.fixture(autouse=True)
def deterministic() -> None:
    torch.use_deterministic_algorithms(True)


def trained(micro: int | None, **options: Any) -> tuple[Learner, Any]:
    config = tiny_config()
    student = Learner(config, networks(config), CPU, micro_batch=micro, **options)
    return student, student.train(trajs(config)).as_dict()


def same_weights(one: Learner, other: Learner) -> None:
    for role in ROLES:
        for (key, a), (_, b) in zip(
            one.networks[role].state_dict().items(),
            other.networks[role].state_dict().items(),
            strict=True,
        ):
            assert torch.equal(a, b), key


# -- the optimiser -------------------------------------------------------------------------------


def adam_run(**options: Any) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Five seeded Adam updates of a small model; its parameters and every optimiser state."""
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(6, 9), torch.nn.Tanh(), torch.nn.Linear(9, 3))
    optimiser = torch.optim.Adam(
        model.parameters(), lr=3e-4, betas=(0.9, 0.99), eps=1e-6, **options
    )
    data = torch.randn(32, 6)
    for step in range(5):
        optimiser.zero_grad(set_to_none=True)
        (model(data[step::5]) ** 2).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimiser.step()
    states = [t for state in optimiser.state.values() for t in state.values()]
    return [p.detach().clone() for p in model.parameters()], states


def test_foreach_adam_equals_the_per_tensor_loop_to_the_bit() -> None:
    loop_params, loop_states = adam_run(foreach=False)
    each_params, each_states = adam_run(foreach=True)
    default_params, default_states = adam_run()
    for a, b, c in zip(loop_params, each_params, default_params, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, c)
    for a, b, c in zip(loop_states, each_states, default_states, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, c)


def test_the_learner_optimiser_is_the_default_adam_unless_fused_is_asked() -> None:
    config = tiny_config()
    default = Learner(config, networks(config), CPU)
    assert all(o.defaults["fused"] is None for o in default.optimisers.values())
    fused = Learner(config, networks(config), CPU, fused_adam=True)
    assert all(o.defaults["fused"] is True for o in fused.optimisers.values())


def test_a_fused_adam_update_runs_and_stays_within_the_step_size_of_the_default() -> None:
    plain, report = trained(MICRO)
    fused, _ = trained(MICRO, fused_adam=True)
    rate = tiny_config().ppo.learning_rate
    for role in ROLES:
        # Adam moves a parameter by about lr per step, so two kernels that round differently can
        # part by at most that much per step (a tiny gradient may land on another side of eps).
        bound = 2 * rate * report[role]["optimiser_steps"]
        for a, b in zip(
            plain.networks[role].parameters(), fused.networks[role].parameters(), strict=True
        ):
            assert float((a - b).abs().max()) <= bound


# -- the prefetch --------------------------------------------------------------------------------


@pytest.mark.parametrize("micro", [None, MICRO])
def test_a_prefetching_learner_trains_to_the_same_bytes(micro: int | None) -> None:
    plain, report = trained(micro)
    prefetching, report_prefetching = trained(micro, prefetch=True)
    assert report == report_prefetching
    same_weights(plain, prefetching)


def test_the_default_does_not_prefetch() -> None:
    config = tiny_config()
    assert Learner(config, networks(config), CPU).prefetch is False
    assert Learner(config, networks(config), CPU, prefetch=True).prefetch is True


def host_batches() -> list[Batch]:
    steps = [s for t in trajs(tiny_config()) if t.role == "battle" for s in t.steps]
    return [collate([s.query for s in steps[k : k + 4]]) for k in range(0, 12, 4)]


def same_batch(a: Batch, b: Batch) -> None:
    assert a.kind == b.kind
    for name in transfer.batch_fields(a):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


@pytest.mark.parametrize("overlap", [False, True])
def test_the_prefetched_sequence_is_the_loaded_sequence_on_a_host_device(overlap: bool) -> None:
    hosts = host_batches()
    found = list(
        transfer.prefetched(
            lambda k: hosts[k], len(hosts), lambda h, nb: to_device(h, CPU, nb), CPU, overlap
        )
    )
    assert len(found) == len(hosts)
    for a, b in zip(found, hosts, strict=True):
        same_batch(a, b)


def test_loading_is_lazy_without_overlap() -> None:
    loaded: list[int] = []
    hosts = host_batches()

    def load(k: int) -> Batch:
        loaded.append(k)
        return hosts[k]

    stream = transfer.prefetched(load, 3, lambda h, nb: h, CPU, False)
    assert loaded == []
    next(stream)
    assert loaded == [0]


def test_an_empty_sequence_yields_nothing() -> None:
    assert (
        list(transfer.prefetched(lambda k: host_batches()[0], 0, lambda h, nb: h, CPU, False)) == []
    )


def test_batch_fields_skip_the_absent_options() -> None:
    batch = host_batches()[0]
    fields = transfer.batch_fields(batch)
    assert "token_mask" in fields
    assert all(getattr(batch, name) is not None for name in fields)


# -- the stream protocol, with a recording stand-in for the CUDA calls --------------------------


class FakeStream:
    def __init__(self, log: list[str], name: str) -> None:
        self.log, self.name = log, name

    def wait_stream(self, other: FakeStream) -> None:
        self.log.append(f"{self.name}.wait({other.name})")


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    log: list[str] = []
    side, current = FakeStream(log, "side"), FakeStream(log, "current")
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: side)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current)

    @contextlib.contextmanager
    def on(stream: FakeStream) -> Iterator[None]:
        log.append(f"enter({stream.name})")
        yield
        log.append(f"exit({stream.name})")

    monkeypatch.setattr(torch.cuda, "stream", on)

    def pin(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        log.append("pin")
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda self, stream: log.append(f"record({stream.name})")
    )
    return log


def test_the_overlap_copies_on_the_side_stream_one_batch_ahead(fake_cuda: list[str]) -> None:
    hosts = host_batches()
    device = torch.device("cuda", 0)
    fields = len(transfer.batch_fields(hosts[0]))

    def copy(host: Batch, non_blocking: bool) -> Batch:
        fake_cuda.append(f"copy({non_blocking})")
        return host

    stream = transfer.prefetched(lambda k: hosts[k], 3, copy, device, True)
    first = next(stream)
    # the first batch is waited for and recorded before it is handed out, the second is already
    # loaded on the side stream (copied non-blocking), the third is not
    assert fake_cuda.count("copy(True)") == 2
    waited = fake_cuda.index("current.wait(side)")
    assert fake_cuda.index("copy(True)") < waited
    assert fake_cuda.count("record(current)") == fields
    assert fake_cuda.count("pin") == fields * 2
    assert fake_cuda.count("enter(side)") == 2
    same_batch(first, hosts[0])
    rest = list(stream)
    assert len(rest) == 2
    assert fake_cuda.count("copy(True)") == 3
    assert fake_cuda.count("current.wait(side)") == 3
    assert fake_cuda[-1] == "exit(side)" or fake_cuda[-1].startswith("record")


def test_the_overlap_needs_a_cuda_device_to_use_streams(fake_cuda: list[str]) -> None:
    hosts = host_batches()
    list(transfer.prefetched(lambda k: hosts[k], 3, lambda h, nb: h, CPU, True))
    assert fake_cuda == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_overlap_on_a_gpu_delivers_the_same_values() -> None:
    device = torch.device("cuda", 0)
    hosts = host_batches()
    found = list(
        transfer.prefetched(
            lambda k: hosts[k], len(hosts), lambda h, nb: to_device(h, device, nb), device, True
        )
    )
    torch.cuda.synchronize()
    for a, b in zip(found, hosts, strict=True):
        same_batch(to_device(a, CPU), b)


def test_a_non_blocking_copy_is_the_same_batch() -> None:
    host = host_batches()[0]
    same_batch(to_device(host, CPU, True), to_device(host, CPU))


def test_a_bad_option_type_is_refused() -> None:
    config = tiny_config()
    with pytest.raises(LearnerError):
        Learner(config, networks(config), CPU, micro_batch=0)
