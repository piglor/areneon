"""Memory that one process writes results to and another reads them from without a copy.

A result sent through a pipe is copied from the writer to the system, from there to the reader,
and once more to where its tensors stay. For a generation's results that is a few GB in one thread
of the learner's process. A ``Room`` is made before the writer is forked, so both have the same
memory: only the place of a result has to be sent.

The writer fills it from front to back and never writes a place twice within a generation, so what
the reader has been told of stays as it is. Another generation begins at the front again, and only
when nothing that was read there is alive any more (``free``).
"""

from __future__ import annotations

import mmap
import weakref

#: A result's tensors begin at a multiple of this many bytes.
ALIGN = 64

#: Where a result is: its first byte and the one after its last.
Place = tuple[int, int]


class _Lease:
    """What the views of one generation's results hold on to: it lives as long as one of them,
    or one of the tensors made from it, does."""

    def __init__(self, memory: mmap.mmap) -> None:
        self._memory = memory

    def __buffer__(self, _flags: int, /) -> memoryview:
        return memoryview(self._memory)


class Room:
    """One writer's memory, ``size`` bytes at most; the system gives what is written to."""

    def __init__(self, size: int) -> None:
        self._memory = mmap.mmap(-1, max(1, size))  # shared with the processes forked from here
        self._next = 0
        #: Those of every generation: one may be kept while later ones come and go.
        self._leases: list[weakref.ref[_Lease]] = []

    def begin(self, usable: bool) -> None:
        """The writer's next generation: from the front, or, if not ``usable``, not at all."""
        self._next = 0 if usable else len(self._memory)

    def put(self, blob: bytes) -> Place | None:
        """Write a result (``parallel.pack_piece``) and say where; None if it does not fit."""
        tensors = 8 + int.from_bytes(blob[:8], "little")
        start = self._next + -(self._next + tensors) % ALIGN
        end = start + len(blob)
        if end > len(self._memory):
            return None
        self._memory[start:end] = blob
        self._next = end
        return start, end

    def free(self) -> bool:
        """For the reader: whether nothing of the results it has read here is alive."""
        self._leases = [lease for lease in self._leases if lease() is not None]
        return not self._leases

    def read(self) -> memoryview:
        """For the reader: the memory for one generation; its slices are the results."""
        lease = _Lease(self._memory)
        self._leases.append(weakref.ref(lease))
        return memoryview(lease)
