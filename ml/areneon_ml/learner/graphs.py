"""CUDA graph replay of the learner's micro-batch step: forward, loss and backward as two graphs.

A step is captured once per *signature* (the shapes and dtypes of its inputs, the constants baked
into it and which parameters take a gradient) and replayed for every later step with the same
signature. Nothing is padded: a micro-batch keeps the width ``collate`` gives it, so a replay runs
the very kernels the eager step runs, on the same shapes, and its bytes are the eager step's. A new
width (the last partial micro-batch, the Preview role, a minibatch with fewer candidates) is a new
signature with its own capture.

The replay is one autograd node: its forward replays the forward graph and returns the step's
outputs; its backward copies the incoming gradient into the graph's static input, replays the
backward graph and hands each parameter a fresh copy of its gradient, so the gradient of the first
micro-batch is assigned and the later ones are added, exactly as the eager backward does.

Every capture shares one memory pool. That is safe because a step's forward and backward replay
back to back and its outputs are read before the next step replays anything: a replay may
overwrite memory another graph only uses while that graph's own step is running.

The first capture that fails (an operation the capture cannot hold) turns the graphs off for the
learner; that step and every later one run eagerly. A capture that runs out of device memory also
drops every captured step and frees the pool, so the eager steps get that memory back. A learner
holds at most ``GRAPH_LIMIT`` signatures; steps of a new signature past it run eagerly.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Hashable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, TypeVar

import torch

#: Signatures one learner captures at most; a step of a new signature past it runs eagerly.
GRAPH_LIMIT = 48
#: Eager runs on the capture stream before a signature's first capture (lazy library set-up, such
#: as the cuBLAS workspace of the stream, must not land inside a graph).
WARMUP_RUNS = 1

T = TypeVar("T")


class GraphUnavailable(RuntimeError):
    """This device has no CUDA graphs."""


class Graph(Protocol):
    def capture(self, body: Callable[[], T]) -> T: ...

    def replay(self) -> None: ...


class GraphBackend(Protocol):
    def warm(self, body: Callable[[], object]) -> None: ...

    def graph(self) -> Graph: ...

    def release(self) -> None: ...


class _CudaGraph:
    def __init__(self, pool: Any, stream: Any) -> None:
        self._graph = torch.cuda.CUDAGraph()
        self._pool, self._stream = pool, stream

    def capture(self, body: Callable[[], T]) -> T:
        with torch.cuda.graph(self._graph, pool=self._pool, stream=self._stream):
            return body()

    def replay(self) -> None:
        self._graph.replay()


class _CudaBackend:
    """One side stream for every warm-up and capture, one memory pool for every graph."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._stream = torch.cuda.Stream(device)  # type: ignore[no-untyped-call]
        self._pool = torch.cuda.graph_pool_handle()

    def warm(self, body: Callable[[], object]) -> None:
        current = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream):
            body()
        current.wait_stream(self._stream)

    def graph(self) -> Graph:
        return _CudaGraph(self._pool, self._stream)

    def release(self) -> None:
        """Hand the memory of the dropped graphs back to the device (their pool included)."""
        gc.collect()  # a failed capture's frames may still hold its graph in a cycle
        torch.cuda.synchronize(self._device)
        torch.cuda.empty_cache()


def backend_for(device: torch.device) -> GraphBackend:
    """The graph backend of ``device``; ``GraphUnavailable`` off a CUDA device."""
    if device.type != "cuda":
        raise GraphUnavailable("CUDA graphs need a CUDA device")
    return _CudaBackend(device)


def out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` is, or was raised while handling, a device out-of-memory error (the end of
    a CUDA capture raises an error of its own after an out-of-memory error inside it)."""
    found: BaseException | None = error
    while found is not None:
        if isinstance(found, torch.cuda.OutOfMemoryError):
            return True
        found = found.__cause__ or found.__context__
    return False


@dataclass
class GraphStats:
    """What the graphs did: signatures captured, steps replayed, steps run eagerly, and the
    exception type of the capture that turned them off (``None`` while they are on;
    ``OutOfMemoryError`` when the device ran out of memory during a capture, whatever error the
    capture's end raised after it)."""

    captures: int = 0
    replays: int = 0
    eager: int = 0
    failure: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Captured:
    forward: Graph
    backward: Graph
    inputs: tuple[torch.Tensor, ...]
    params: tuple[torch.nn.Parameter, ...]
    outputs: tuple[torch.Tensor, ...]
    grad_output: torch.Tensor
    grads: tuple[torch.Tensor | None, ...] = field(default=())


class _Replay(torch.autograd.Function):
    """The captured step as one autograd node over the parameters."""

    @staticmethod
    def forward(ctx: Any, step: _Captured, *params: torch.Tensor) -> tuple[torch.Tensor, ...]:
        del params  # inputs only so the node reaches each parameter's gradient
        step.forward.replay()
        ctx.step = step
        outputs = tuple(o.detach() for o in step.outputs)
        ctx.mark_non_differentiable(*outputs[1:])
        return outputs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        step: _Captured = ctx.step
        step.grad_output.copy_(grads[0])
        step.backward.replay()
        # A copy, not the static buffer: the next replay rewrites that buffer, and a parameter's
        # gradient must not change under it.
        return (None, *(None if g is None else g.clone() for g in step.grads))


Step = Callable[..., tuple[torch.Tensor, ...]]


class StepGraphs:
    """The captured steps of one learner, by signature."""

    def __init__(self, backend: GraphBackend) -> None:
        self._backend = backend
        self._steps: dict[Hashable, _Captured] = {}
        self.stats = GraphStats()

    def run(
        self,
        signature: Hashable,
        step: Step,
        params: Sequence[torch.nn.Parameter],
        inputs: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, ...]:
        """``step(*inputs)``: a tuple whose first tensor is the one to backpropagate into
        ``params`` (the parameters that take a gradient) and whose others carry no gradient;
        replayed from the capture of ``signature``, captured now, or run eagerly."""
        captured = self._steps.get(signature)
        if captured is None and self.stats.failure is None and len(self._steps) < GRAPH_LIMIT:
            try:
                captured = self._capture(step, tuple(params), inputs)
            except RuntimeError as error:
                self.stats.failure = (
                    "OutOfMemoryError" if out_of_memory(error) else type(error).__name__
                )
            else:
                self._steps[signature] = captured
                self.stats.captures += 1
            if self.stats.failure == "OutOfMemoryError":
                self._release()
        if captured is None:
            self.stats.eager += 1
            return step(*inputs)
        for static, value in zip(captured.inputs, inputs, strict=True):
            static.copy_(value)
        self.stats.replays += 1
        return tuple(_Replay.apply(captured, *captured.params))

    def _release(self) -> None:
        """Drop every captured step and free the graphs' memory: after an out-of-memory capture
        the eager steps need the device memory the pool holds."""
        self._steps.clear()
        self._backend.release()

    def _capture(
        self,
        step: Step,
        params: tuple[torch.nn.Parameter, ...],
        inputs: Sequence[torch.Tensor],
    ) -> _Captured:
        # Static inputs of the graphs' own: the caller's tensors may be views of its stores.
        static = tuple(t.clone() for t in inputs)

        def warm() -> None:
            for _ in range(WARMUP_RUNS):
                torch.autograd.grad(step(*static)[0], params, allow_unused=True)

        self._backend.warm(warm)
        live: dict[str, tuple[torch.Tensor, ...]] = {}

        def forward() -> tuple[torch.Tensor, ...]:
            live["outputs"] = step(*static)
            return tuple(o.detach() for o in live["outputs"])

        forward_graph = self._backend.graph()
        outputs = forward_graph.capture(forward)
        grad_output = torch.empty_like(outputs[0])

        def backward() -> tuple[torch.Tensor | None, ...]:
            found = torch.autograd.grad(live["outputs"][0], params, grad_output, allow_unused=True)
            return tuple(found)

        backward_graph = self._backend.graph()
        grads = backward_graph.capture(backward)
        return _Captured(forward_graph, backward_graph, static, params, outputs, grad_output, grads)
