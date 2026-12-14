"""Gate G-0' of ADR-034: can CUDA page-lock a POSIX shared-memory mapping (#1682)?

Creates a ring-sized, mode-0600 object under ``/dev/shm``, maps it and asks CUDA to register it
(``cudaHostRegister`` with ``cudaHostRegisterMapped``). Result: ``zero_copy`` when it works (the
service can issue H2D straight from the shared pages), ``copy`` when it does not (the service
copies the used rows into its own pinned buffer). It also times a host-to-device copy of the
mapping on both paths, so the cost of the copy path is a number. The command is

    python -m areneon_ml.native_play.register_gate [--mib N] [--repeats N]

and prints one JSON object. It needs a CUDA device and a torch with CUDA (``ml/gpu-env``).
It imports only the standard library and torch: it reads and writes no ring bytes.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

import torch

CUDA_HOST_REGISTER_MAPPED = 2
DEFAULT_MIB = 8
DEFAULT_REPEATS = 20
MIB = 1 << 20
SHM_DIR = "/dev/shm"  # POSIX shm_open is a file here; mode 0600


def _address(mm: mmap.mmap) -> int:
    holder = ctypes.c_char.from_buffer(mm)
    address = ctypes.addressof(holder)
    del holder
    return address


def _seconds(copy: Callable[[], None], repeats: int, sync: Callable[[], None]) -> float:
    """Mean seconds of one ``copy``, the device drained before the clock stops."""
    copy()  # warm-up
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        copy()
    sync()
    return (time.perf_counter() - start) / repeats


def run(
    mib: int = DEFAULT_MIB,
    repeats: int = DEFAULT_REPEATS,
    cudart: Any = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """The gate's result. ``cudart`` and ``device`` are injectable for the CPU tests."""
    size = mib * MIB
    cudart = cudart if cudart is not None else torch.cuda.cudart()  # type: ignore[no-untyped-call]
    path = os.path.join(SHM_DIR, f"areneon-ring-{uuid.uuid4().hex[:16]}-0")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size)
    finally:
        os.close(fd)
        os.unlink(path)
    mm[:8] = b"gate0prm"
    view = torch.frombuffer((ctypes.c_uint8 * size).from_address(_address(mm)), dtype=torch.uint8)
    try:
        target = torch.empty(size, dtype=torch.uint8, device=device)

        def sync() -> None:
            if device == "cuda":
                torch.cuda.synchronize()  # pragma: no cover (CUDA)

        code = int(cudart.cudaHostRegister(_address(mm), size, CUDA_HOST_REGISTER_MAPPED))
        registered = code == 0
        result: dict[str, Any] = {
            "gate": "G-0'",
            "mib": mib,
            "register_code": code,
            "mode": "zero_copy" if registered else "copy",
        }
        if registered:
            try:

                def direct() -> None:
                    target.copy_(view, non_blocking=True)

                result["registered_h2d_ms"] = 1000 * _seconds(direct, repeats, sync)
                result["data_intact"] = bool(torch.equal(target[:8].cpu(), view[:8]))
            finally:
                cudart.cudaHostUnregister(_address(mm))
        pinned = torch.empty(size, dtype=torch.uint8).pin_memory() if device == "cuda" else None

        def staged() -> None:
            buffer = pinned if pinned is not None else torch.empty(size, dtype=torch.uint8)
            buffer.copy_(view)
            target.copy_(buffer, non_blocking=True)

        result["copy_path_h2d_ms"] = 1000 * _seconds(staged, repeats, sync)
        return result
    finally:
        mm.close()  # the view points at the mapping and is not used after this


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=DEFAULT_MIB)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("G-0' needs a CUDA device")
    torch.zeros(1, device="cuda")  # create the context before registering memory
    print(json.dumps(run(args.mib, args.repeats), sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
