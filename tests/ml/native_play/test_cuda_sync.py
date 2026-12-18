"""The CUDA primary context waits on the GPU by blocking, not spinning (through a fake libcuda)."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest
import torch
from areneon_ml.native_play import cuda_sync

SPIN, YIELD, BLOCKING = 1, 2, 4


class FakeCuda:
    """Just enough of libcuda: the calls and the primary-context state of one device."""

    def __init__(
        self, *, active: bool = False, flags: int = 0, fail: str | None = None, code: int = 3
    ) -> None:
        self.active, self.flags, self.fail, self.code = active, flags, fail, code
        self.calls: list[tuple[str, Any]] = []

    def _answer(self, name: str) -> int:
        return self.code if self.fail == name else 0

    def cuInit(self, flags: int) -> int:
        self.calls.append(("cuInit", flags))
        return self._answer("cuInit")

    def cuDeviceGet(self, out: Any, ordinal: int) -> int:
        self.calls.append(("cuDeviceGet", ordinal))
        out._obj.value = 100 + ordinal
        return self._answer("cuDeviceGet")

    def cuDevicePrimaryCtxGetState(self, device: Any, flags: Any, active: Any) -> int:
        self.calls.append(("cuDevicePrimaryCtxGetState", device.value))
        flags._obj.value = self.flags
        active._obj.value = int(self.active)
        return self._answer("cuDevicePrimaryCtxGetState")

    def cuDevicePrimaryCtxSetFlags_v2(self, device: Any, flags: int) -> int:
        self.calls.append(("cuDevicePrimaryCtxSetFlags_v2", (device.value, flags)))
        self.flags = flags
        return self._answer("cuDevicePrimaryCtxSetFlags_v2")


def test_a_cuda_device_gets_the_blocking_flag_on_its_primary_context() -> None:
    fake = FakeCuda()
    event = cuda_sync.set_blocking_sync(torch.device("cuda", 1), lambda: fake)
    assert ("cuDevicePrimaryCtxSetFlags_v2", (101, BLOCKING)) in fake.calls
    assert fake.flags == BLOCKING
    assert event == {"kind": "cuda_sync", "device": 1, "sync": "blocking"}


def test_a_bare_cuda_device_is_device_zero() -> None:
    fake = FakeCuda()
    event = cuda_sync.set_blocking_sync(torch.device("cuda"), lambda: fake)
    assert event is not None
    assert event["device"] == 0
    assert ("cuDeviceGet", 0) in fake.calls


def test_a_cpu_device_does_nothing_and_never_loads_the_driver() -> None:
    def loader() -> Any:
        raise AssertionError("the driver is not loaded for a CPU device")

    assert cuda_sync.set_blocking_sync(torch.device("cpu"), loader) is None


def test_an_active_context_that_already_blocks_is_accepted() -> None:
    fake = FakeCuda(active=True, flags=BLOCKING)
    event = cuda_sync.set_blocking_sync(torch.device("cuda", 0), lambda: fake)
    assert event == {"kind": "cuda_sync", "device": 0, "sync": "blocking"}
    assert all(name != "cuDevicePrimaryCtxSetFlags_v2" for name, _ in fake.calls)


@pytest.mark.parametrize("flags", [0, SPIN, YIELD])
def test_an_active_context_that_waits_otherwise_is_refused(flags: int) -> None:
    fake = FakeCuda(active=True, flags=flags)
    with pytest.raises(cuda_sync.CudaSyncError, match="before any CUDA context exists"):
        cuda_sync.set_blocking_sync(torch.device("cuda", 0), lambda: fake)


def test_a_missing_driver_library_is_refused() -> None:
    def loader() -> Any:
        raise OSError("libcuda.so.1: cannot open shared object file")

    with pytest.raises(cuda_sync.CudaSyncError, match="libcuda"):
        cuda_sync.set_blocking_sync(torch.device("cuda", 0), loader)


@pytest.mark.parametrize(
    "call",
    ["cuInit", "cuDeviceGet", "cuDevicePrimaryCtxGetState", "cuDevicePrimaryCtxSetFlags_v2"],
)
def test_a_driver_call_that_fails_is_refused_by_name_and_code(call: str) -> None:
    fake = FakeCuda(fail=call, code=201)
    with pytest.raises(cuda_sync.CudaSyncError, match=f"{call}.*201"):
        cuda_sync.set_blocking_sync(torch.device("cuda", 0), lambda: fake)


def test_the_default_loader_names_the_driver_library(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_cdll(name: str) -> FakeCuda:
        seen.append(name)
        return FakeCuda()

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    cuda_sync.load_libcuda()
    assert seen == ["libcuda.so.1"]
