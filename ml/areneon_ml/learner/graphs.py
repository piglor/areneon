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

The no-gradient scoring passes (the frozen log-probabilities and values, the anchor's
log-probabilities, the teacher's frozen cross-entropy) are captured too, as one forward graph per
signature, by the same rules: no padding, the eager kernels, a fallback. A scoring signature is
captured the second time it is seen, so a width that comes once (the last partial chunk of a pass,
whose width follows the generation's decision count) runs eagerly instead of costing a capture
that is never replayed. A scoring replay returns copies of its static outputs, read before
anything else replays.

The first capture that fails (an operation the capture cannot hold) stops the learner capturing:
that step, and every later one of a signature not captured before, runs eagerly. A capture that
runs out of device memory also drops every captured graph and frees the pool, so every later step
runs eagerly and gets that memory back.

A learner holds at most ``GRAPH_LIMIT`` step signatures and ``SCORE_GRAPH_LIMIT`` scoring ones, in
least-recently-replayed order: capturing one past the limit drops the signature replayed longest
ago (a signature seen again later is captured again). A step whose backward has not run yet is never
dropped. The widths of a micro-batch follow its rows, so most signatures of a long run never come
back, and this keeps the room for the ones that do.
"""

from __future__ import annotations

import gc
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, TypeVar

import torch

#: Signatures one learner captures at most; a step of a new signature past it runs eagerly.
GRAPH_LIMIT = 48
#: Scoring signatures one learner captures at most (apart from the steps', so one-off scoring
#: widths never take a step's place).
SCORE_GRAPH_LIMIT = 48
#: Scoring signatures remembered as seen once; the memory is cleared when it is full.
SIGHTED_LIMIT = 1024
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
    seen: set[int] = set()
    while found is not None and id(found) not in seen:
        if isinstance(found, torch.cuda.OutOfMemoryError):
            return True
        seen.add(id(found))
        found = found.__cause__ or found.__context__
    return False


@dataclass
class GraphStats:
    """What the graphs did: signatures captured, steps replayed, steps run eagerly, the same three
    for the scoring passes' chunks (``score_*``), and the exception type of the capture that turned
    them off (``None`` while they are on; ``OutOfMemoryError`` when the device ran out of memory
    during a capture, whatever error the capture's end raised after it), and how many step and
    scoring signatures were dropped to make room (``step_evictions``, ``score_evictions``)."""

    captures: int = 0
    replays: int = 0
    eager: int = 0
    failure: str | None = None
    score_captures: int = 0
    score_replays: int = 0
    score_eager: int = 0
    step_evictions: int = 0
    score_evictions: int = 0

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
    pending: int = 0  # replays whose backward has not run (and whose node is still alive)


@dataclass
class _Scored:
    graph: Graph
    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    pending: int = 0  # never replayed in flight; keeps the cache's entries alike


class _Flight:
    """One replay between its forward and its backward: counts the step as in use, until the
    backward has run or the autograd node is dropped without running it."""

    def __init__(self, step: _Captured) -> None:
        self._step: _Captured | None = step
        step.pending += 1

    def land(self) -> None:
        if self._step is not None:
            self._step.pending -= 1
            self._step = None

    def __del__(self) -> None:
        self.land()


class _Replay(torch.autograd.Function):
    """The captured step as one autograd node over the parameters."""

    @staticmethod
    def forward(ctx: Any, step: _Captured, *params: torch.Tensor) -> tuple[torch.Tensor, ...]:
        del params  # inputs only so the node reaches each parameter's gradient
        step.forward.replay()
        ctx.step = step
        ctx.flight = _Flight(step)
        outputs = tuple(o.detach() for o in step.outputs)
        ctx.mark_non_differentiable(*outputs[1:])
        return outputs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        step: _Captured = ctx.step
        ctx.flight.land()
        step.grad_output.copy_(grads[0])
        step.backward.replay()
        # A copy, not the static buffer: the next replay rewrites that buffer, and a parameter's
        # gradient must not change under it.
        return (None, *(None if g is None else g.clone() for g in step.grads))


Step = Callable[..., tuple[torch.Tensor, ...]]


def _evict(cache: OrderedDict[Hashable, Any], limit: int) -> int:
    """Drop the least recently used entries over ``limit`` (never the newest, never one with a
    replay in flight); the number dropped. A dropped signature seen again is captured again."""
    dropped = 0
    for key in list(cache)[:-1]:
        if len(cache) <= limit:
            break
        if cache[key].pending == 0:
            del cache[key]
            dropped += 1
    return dropped


class StepGraphs:
    """The captured steps and scoring passes of one learner, by signature."""

    def __init__(self, backend: GraphBackend) -> None:
        self._backend = backend
        self._steps: OrderedDict[Hashable, _Captured] = OrderedDict()
        self._scores: OrderedDict[Hashable, _Scored] = OrderedDict()
        self._sighted: set[Hashable] = set()
        self.stats = GraphStats()

    def score(
        self, signature: Hashable, body: Step, inputs: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        """``body(*inputs)`` with no gradient: replayed from the capture of ``signature``,
        captured now (the signature's second sighting), or run eagerly. The tensors returned are
        the caller's own (a replay's are copies of the graph's outputs)."""
        with torch.no_grad():
            scored = self._scores.get(signature)
            if scored is None and self._may_capture_score(signature):
                try:
                    scored = self._capture_score(body, inputs)
                except RuntimeError as error:
                    self._failed(error)
                else:
                    self._scores[signature] = scored
                    self.stats.score_captures += 1
                    self.stats.score_evictions += _evict(self._scores, SCORE_GRAPH_LIMIT)
                if self.stats.failure == "OutOfMemoryError":
                    self._release()
            if scored is None:
                self.stats.score_eager += 1
                return body(*inputs)
            self._scores.move_to_end(signature)
            for static, value in zip(scored.inputs, inputs, strict=True):
                static.copy_(value)
            scored.graph.replay()
            self.stats.score_replays += 1
            return tuple(o.clone() for o in scored.outputs)

    def _may_capture_score(self, signature: Hashable) -> bool:
        """Whether to capture ``signature`` now: graphs on and seen once before."""
        if self.stats.failure is not None:
            return False
        if signature in self._sighted:
            self._sighted.discard(signature)
            return True
        if len(self._sighted) >= SIGHTED_LIMIT:
            self._sighted.clear()
        self._sighted.add(signature)
        return False

    def _capture_score(self, body: Step, inputs: Sequence[torch.Tensor]) -> _Scored:
        static = tuple(t.clone() for t in inputs)

        def warm() -> None:
            for _ in range(WARMUP_RUNS):
                body(*static)

        self._backend.warm(warm)
        graph = self._backend.graph()
        outputs = graph.capture(lambda: body(*static))
        return _Scored(graph, static, outputs)

    def _failed(self, error: RuntimeError) -> None:
        self.stats.failure = "OutOfMemoryError" if out_of_memory(error) else type(error).__name__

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
        if captured is None and self.stats.failure is None:
            try:
                captured = self._capture(step, tuple(params), inputs)
            except RuntimeError as error:
                self._failed(error)
            else:
                self._steps[signature] = captured
                self.stats.captures += 1
                self.stats.step_evictions += _evict(self._steps, GRAPH_LIMIT)
            if self.stats.failure == "OutOfMemoryError":
                self._release()
        if captured is None:
            self.stats.eager += 1
            return step(*inputs)
        self._steps.move_to_end(signature)
        for static, value in zip(captured.inputs, inputs, strict=True):
            static.copy_(value)
        self.stats.replays += 1
        return tuple(_Replay.apply(captured, *captured.params))

    def _release(self) -> None:
        """Drop every captured step and free the graphs' memory: after an out-of-memory capture
        the eager steps need the device memory the pool holds."""
        self._steps.clear()
        self._scores.clear()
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
