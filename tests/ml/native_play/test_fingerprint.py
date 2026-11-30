"""The environment fingerprint, ``inference-env.json`` (ADR-032 §4)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play.inference import configure_native_inference

HASH = "ab" * 32
PASSED = fp.r_inv_entry(True, 10_000, "cd" * 32)


def test_it_holds_exactly_the_fields_the_adr_lists() -> None:
    configure_native_inference(torch.device("cpu"))
    document = fp.fingerprint(HASH, PASSED)
    assert set(document) == set(fp.FIELDS)
    assert set(document["r_inv"]) == {"result", "queries", "report_sha256"}
    assert document["r_inv"] == {"result": "passed", "queries": 10_000, "report_sha256": "cd" * 32}
    assert document["torch_compile"] is False
    assert document["matmul_allow_tf32"] is False
    assert document["cudnn_allow_tf32"] is False
    assert document["float32_matmul_precision"] == "highest"
    assert document["graph_config_hash"] == HASH
    assert fp.r_inv_entry(False, 3, "ee" * 32)["result"] == "failed"


def test_a_cpu_torch_states_nulls_for_the_device() -> None:
    if torch.cuda.is_available():
        pytest.skip("this torch has a CUDA device")
    document = fp.fingerprint(HASH, PASSED)
    for name in ("gpu_name", "sm_count", "compute_capability", "driver_version", "cudnn_version"):
        assert document[name] is None


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="graph_config_hash"):
        fp.fingerprint("nothex", PASSED)
    with pytest.raises(ValueError, match="r_inv must hold"):
        fp.fingerprint(HASH, {"result": "passed"})


def test_the_file_is_jcs_bytes_never_overwritten_and_read_back_strictly(tmp_path: Path) -> None:
    document = fp.fingerprint(HASH, PASSED)
    path = fp.write_fingerprint(tmp_path, document)
    assert path.endswith(fp.FINGERPRINT_FILE)
    assert fp.read_fingerprint(path) == document
    with pytest.raises(FileExistsError):
        fp.write_fingerprint(tmp_path, document)
    broken = tmp_path / "other.json"
    broken.write_text(json.dumps({**document, "extra": 1}))
    with pytest.raises(ValueError, match="exactly the fingerprint fields"):
        fp.read_fingerprint(broken)


def test_the_r_inv_result_is_an_outcome_not_part_of_the_environment() -> None:
    a = fp.fingerprint(HASH, PASSED)
    b = fp.fingerprint(HASH, fp.r_inv_entry(False, 5, "11" * 32))
    assert fp.same_environment(a, b)
    assert not fp.same_environment(a, {**b, "torch_version": "other"})


class _Cudart:
    def __init__(self, status: int, number: int) -> None:
        self._answer = (status, number)

    def cudaDriverGetVersion(self) -> tuple[int, int]:
        return self._answer


def test_the_driver_version_reads_cuda_bindings_and_fails_soft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(importlib, "import_module", lambda name: _Cudart(0, 13030))
    assert fp._driver_version() == "13.3"
    monkeypatch.setattr(importlib, "import_module", lambda name: _Cudart(1, 13030))
    assert fp._driver_version() is None

    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    assert fp._driver_version() is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fp._driver_version() is None


def test_the_cudnn_version_is_a_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92400)
    assert fp._cudnn_version() == "92400"
