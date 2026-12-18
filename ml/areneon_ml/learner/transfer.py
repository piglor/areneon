"""Host-to-device batch transfer that overlaps the copy of the next batch with the compute on
the current one. Only copies move: every tensor the consumer sees holds the bytes the host batch
held, in the order the host sequence has, so a run is bit-identical with or without it."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator

import torch

from areneon_ml.model.batch import Batch


def batch_fields(batch: Batch) -> tuple[str, ...]:
    """The names of the tensors a batch holds (the optional ones only when present)."""
    return tuple(
        field.name
        for field in dataclasses.fields(batch)
        if isinstance(getattr(batch, field.name), torch.Tensor)
    )


def pinned(batch: Batch) -> Batch:
    """The batch with every tensor in page-locked host memory, so a copy can run asynchronously."""
    return dataclasses.replace(
        batch, **{name: getattr(batch, name).pin_memory() for name in batch_fields(batch)}
    )


def prefetched(
    load: Callable[[int], Batch],
    count: int,
    copy: Callable[[Batch, bool], Batch],
    device: torch.device,
    overlap: bool,
) -> Iterator[Batch]:
    """``copy(load(k), non_blocking)`` for ``k`` in ``range(count)``, in order.

    Without ``overlap`` (or off a CUDA device) each batch is loaded and copied when it is asked
    for. With it the next batch is loaded, pinned and copied on a side stream while the consumer
    works on the current one; the consumer's stream waits for the side stream before a batch is
    handed out and every tensor is recorded on the consumer's stream, so the allocator never
    reuses its memory early.
    """
    if not overlap or device.type != "cuda":
        for k in range(count):
            yield copy(load(k), False)
        return
    side = torch.cuda.Stream(device)  # type: ignore[no-untyped-call]

    def fetch(k: int) -> Batch:
        host = pinned(load(k))
        with torch.cuda.stream(side):
            return copy(host, True)

    upcoming = fetch(0) if count else None
    for k in range(count):
        assert upcoming is not None
        current = torch.cuda.current_stream(device)
        current.wait_stream(side)
        batch = upcoming
        for name in batch_fields(batch):
            getattr(batch, name).record_stream(current)
        upcoming = fetch(k + 1) if k + 1 < count else None
        yield batch
