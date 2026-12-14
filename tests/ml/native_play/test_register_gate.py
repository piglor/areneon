"""Gate G-0' with a fake CUDA runtime on the CPU (the real run is on the card, journaled)."""

from __future__ import annotations

import json
import os

import pytest
import torch
from areneon_ml.native_play import register_gate as gate


class FakeCudart:
    def __init__(self, code: int) -> None:
        self.code = code
        self.registered: list[tuple[int, int, int]] = []
        self.unregistered: list[int] = []

    def cudaHostRegister(self, ptr: int, size: int, flags: int) -> int:
        self.registered.append((ptr, size, flags))
        return self.code

    def cudaHostUnregister(self, ptr: int) -> int:
        self.unregistered.append(ptr)
        return 0


def leftovers() -> list[str]:
    return [n for n in os.listdir(gate.SHM_DIR) if n.startswith("areneon-ring-")]


def test_registration_works_is_zero_copy() -> None:
    before = leftovers()
    cuda = FakeCudart(0)
    result = gate.run(1, 2, cuda, device="cpu")
    assert result["mode"] == "zero_copy"
    assert result["register_code"] == 0
    assert result["data_intact"] is True
    assert cuda.registered[0][1:] == (1 << 20, gate.CUDA_HOST_REGISTER_MAPPED)
    assert cuda.unregistered == [cuda.registered[0][0]]
    assert result["registered_h2d_ms"] >= 0
    assert result["copy_path_h2d_ms"] >= 0
    assert leftovers() == before  # the object is gone


def test_registration_refused_is_the_copy_path() -> None:
    result = gate.run(1, 2, FakeCudart(1), device="cpu")
    assert result["mode"] == "copy"
    assert result["register_code"] == 1
    assert "registered_h2d_ms" not in result
    assert result["copy_path_h2d_ms"] >= 0


def test_main_prints_one_json_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: real_zeros(1))
    monkeypatch.setattr(gate, "run", lambda mib, repeats: {"mode": "copy", "mib": mib})
    assert gate.main(["--mib", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == {"mib": 2, "mode": "copy"}


def test_main_needs_a_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA"):
        gate.main([])
