"""The environment fingerprint, ``inference-env.json`` (ADR-032 §4)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch
from areneon_contracts.contracts import jcs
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


# -- the processor: some numbers are computed on it, whatever the GPU ------------------------

PROCESSOR = {
    "instruction_sets": ["avx2", "fma"],
    "model": "Example CPU",
    "torch_capability": "AVX2",
}
CPUINFO = """processor\t: 0
model name\t: Example CPU @ 2.00GHz
flags\t\t: fpu hypervisor sse4_2 ssse3 fma avx512_vnni avx2 avx md_clear ibrs amx_tile f16c sse
bugs\t\t: spectre_v1

processor\t: 1
model name\t: Another CPU
flags\t\t: avx
"""


def test_the_processor_is_named_with_the_instruction_sets_that_change_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX512")
    path = tmp_path / "cpuinfo"
    path.write_text(CPUINFO)
    # The kernel's own flags (a hypervisor, a mitigation) are not the processor's arithmetic.
    assert fp.processor(path) == {
        "model": "Example CPU @ 2.00GHz",
        "instruction_sets": [
            "amx_tile", "avx", "avx2", "avx512_vnni", "f16c", "fma", "sse", "sse4_2", "ssse3"
        ],
        "torch_capability": "AVX512",
    }  # fmt: skip
    path.write_text("processor\t: 0\nFeatures\t: fp asimd sve2 crc32 sme\n")
    assert fp.processor(path)["model"] is None
    assert fp.processor(path)["instruction_sets"] == ["asimd", "sme", "sve2"]
    assert fp.processor(tmp_path / "missing") == {
        "model": None,
        "instruction_sets": [],
        "torch_capability": "AVX512",
    }


def machine(mhz: str, microcode: str, cores: int, kernel_flags: str) -> str:
    """/proc/cpuinfo of a machine with ``cores`` processors of one model."""
    return "\n".join(
        f"processor\t: {n}\n"
        "model name\t: Example CPU @ 2.00GHz\n"
        f"microcode\t: {microcode}\n"
        f"cpu MHz\t\t: {mhz}\n"
        f"siblings\t: {cores}\n"
        f"cpu cores\t: {cores // 2}\n"
        f"flags\t\t: fpu sse4_2 avx2 fma {kernel_flags}\n"
        f"bogomips\t: {mhz}\n"
        for n in range(cores)
    )


def test_two_machines_with_one_processor_are_one_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clock, the microcode, the number of cores, the kernel's flags and the host's name are
    not compared: a run that moves between equal machines keeps its environment."""
    path = tmp_path / "cpuinfo"
    path.write_text(machine("2200.152", "0x1", 12, "hypervisor md_clear"))
    first = {**fp.fingerprint(HASH, PASSED), "processor": fp.processor(path)}
    path.write_text(machine("3700.004", "0xffffffff", 4, "ibrs"))
    monkeypatch.setattr("platform.node", lambda: "another-host")
    monkeypatch.setattr("socket.gethostname", lambda: "another-host")
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    second = {**fp.fingerprint(HASH, PASSED), "processor": fp.processor(path)}
    assert first["processor"]["model"] == "Example CPU @ 2.00GHz"  # the test did read the file
    assert fp.same_environment(first, second)


def test_another_processor_is_another_environment() -> None:
    a = fp.fingerprint(HASH, PASSED)
    assert a["processor"] == fp.processor()
    for change in (
        {"model": "Another CPU"},
        {"instruction_sets": ["avx"]},
        {"torch_capability": "DEFAULT"},
    ):
        assert not fp.same_environment(a, {**a, "processor": {**a["processor"], **change}})


def test_a_file_written_before_the_processor_was_named_is_read_as_another_environment(
    tmp_path: Path,
) -> None:
    now = fp.fingerprint(HASH, PASSED)
    before = {k: v for k, v in now.items() if k != "processor"}
    path = tmp_path / fp.FINGERPRINT_FILE
    path.write_bytes(jcs(before) + b"\n")
    assert fp.read_fingerprint(path) == before
    assert not fp.same_environment(now, before)
    path.write_bytes(jcs({**now, "processor": {"model": "x"}}) + b"\n")
    with pytest.raises(ValueError, match="exactly the fingerprint fields"):
        fp.read_fingerprint(path)


# -- ADR-034 §3: the optional service fields -------------------------------------------------

IN_PROCESS_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "native-loop"
    / "inference-env-in-process.json"
)


def fixed_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine-independent environment: no GPU, fixed versions."""
    configure_native_inference(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "__version__", "0.0.0+fixture")
    monkeypatch.setattr(fp, "_package_version", lambda *names: None)
    monkeypatch.setattr(fp, "processor", lambda: PROCESSOR)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)


def test_in_process_bytes_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed_machine(monkeypatch)
    document = fp.fingerprint(HASH, PASSED)
    assert set(document) == set(fp.FIELDS)
    assert jcs(document) + b"\n" == IN_PROCESS_FIXTURE.read_bytes()


def test_service_fields_are_added_as_a_whole(tmp_path: Path) -> None:
    base = fp.fingerprint(HASH, PASSED)
    service = fp.service_entry(3, 1, "copy", "mixed")
    document = fp.with_service(base, service)
    assert list(document)[-5:] == list(fp.SERVICE_FIELDS)
    assert {k: v for k, v in document.items() if k not in fp.SERVICE_FIELDS} == base
    path = fp.write_fingerprint(tmp_path, document)
    assert fp.read_fingerprint(path) == document
    assert not fp.same_environment(base, document)  # another transport is another environment
    assert fp.same_environment(document, {**document, "r_inv": fp.r_inv_entry(False, 1, "ee" * 32)})


def test_a_partial_or_unknown_service_set_fails_closed(tmp_path: Path) -> None:
    document = fp.with_service(
        fp.fingerprint(HASH, PASSED), fp.service_entry(2, 1, "zero_copy", "per_worker")
    )
    for name, value in (
        ("partial", None),
        ("transport", "pipe"),
        ("workers", 0),
        ("batching", "x"),
    ):
        broken = dict(document)
        if name == "partial":
            del broken["batching"]
        else:
            broken[name] = value
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=r"fingerprint|transport|positive|batching"):
            fp.read_fingerprint(path)


def test_service_entry_and_with_service_refuse_bad_input() -> None:
    for args in (
        (0, 1, "copy", "mixed"),
        (1, 0, "copy", "mixed"),
        (True, 1, "copy", "mixed"),
        (1, 1, "pinned", "mixed"),
        (1, 1, "copy", "shared"),
    ):
        with pytest.raises(ValueError, match=r"positive|host_register|batching"):
            fp.service_entry(*args)
    base = fp.fingerprint(HASH, PASSED)
    with pytest.raises(ValueError, match="exactly"):
        fp.with_service(base, {"transport": "service"})
    with pytest.raises(ValueError, match="already"):
        fp.with_service(
            fp.with_service(base, fp.service_entry(1, 1, "copy", "mixed")),
            fp.service_entry(1, 1, "copy", "mixed"),
        )
