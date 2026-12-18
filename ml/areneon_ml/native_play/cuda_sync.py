"""Make the CUDA primary context wait on the GPU by blocking, not spinning.

The default context (``CU_CTX_SCHED_AUTO``) spins the CPU while a stream synchronises, so a
service that waits on the GPU for most of a generation burns a core doing nothing.
``CU_CTX_SCHED_BLOCKING_SYNC`` puts the waiting thread to sleep instead. It is a property of the
primary context, fixed when the context is first made, so ``set_blocking_sync`` runs before
anything touches ``torch.cuda``. It changes only how the host waits, never a kernel or a result.

On a CPU device it does nothing. On a CUDA device it fails closed (``CudaSyncError``): without the
driver library, on any non-zero driver result, or when the primary context is already active and
does not block.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any

import torch

LIBCUDA = "libcuda.so.1"
CU_CTX_SCHED_BLOCKING_SYNC = 4
CU_CTX_SCHED_MASK = 7  # the scheduling bits of the context flags


class CudaSyncError(RuntimeError):
    """The primary context could not be set to wait by blocking."""


def load_libcuda() -> Any:
    """The CUDA driver library (``libcuda.so.1``)."""
    return ctypes.CDLL(LIBCUDA)


def _check(name: str, result: int) -> None:
    if result != 0:
        raise CudaSyncError(
            f"{name} returned CUresult {result}; the CUDA primary context must wait by blocking"
        )


def set_blocking_sync(
    device: torch.device, loader: Callable[[], Any] = load_libcuda
) -> dict[str, Any] | None:
    """Set blocking-sync scheduling on ``device``'s primary context; the evidence event, or None.

    Returns ``{"kind": "cuda_sync", "device": ordinal, "sync": "blocking"}``; None for a CPU
    device. An active context that already blocks is accepted; one that spins or yields is refused.
    """
    if device.type != "cuda":
        return None
    ordinal = 0 if device.index is None else device.index
    try:
        cu = loader()
    except OSError as exc:
        raise CudaSyncError(
            f"{LIBCUDA} cannot be loaded; the CUDA primary context must wait by blocking"
        ) from exc
    _check("cuInit", cu.cuInit(0))
    handle = ctypes.c_int()
    _check("cuDeviceGet", cu.cuDeviceGet(ctypes.byref(handle), ordinal))
    flags, active = ctypes.c_uint(), ctypes.c_int()
    _check(
        "cuDevicePrimaryCtxGetState",
        cu.cuDevicePrimaryCtxGetState(handle, ctypes.byref(flags), ctypes.byref(active)),
    )
    if active.value:
        if flags.value & CU_CTX_SCHED_MASK != CU_CTX_SCHED_BLOCKING_SYNC:
            raise CudaSyncError(
                "the CUDA primary context is already active without blocking sync; "
                "set it before any CUDA context exists"
            )
    else:
        _check(
            "cuDevicePrimaryCtxSetFlags_v2",
            cu.cuDevicePrimaryCtxSetFlags_v2(handle, CU_CTX_SCHED_BLOCKING_SYNC),
        )
    return {"kind": "cuda_sync", "device": ordinal, "sync": "blocking"}
