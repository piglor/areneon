"""The environment fingerprint, ``inference-env.json`` (ADR-032 §4).

The host writes it into every generation directory and lists it in the manifest, so manifest bytes
differ across machines even when every other file is equal: the byte-identical claim is per
fingerprint. The R-inv result is a measured outcome written here, never a config field and never
in the policy-id preimage.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from areneon_contracts.contracts import jcs

FINGERPRINT_FILE = "inference-env.json"
HASH_LENGTH = 64

#: Exactly the fields §4 lists, at the top level (R-inv and the processor are nested objects).
FIELDS = (
    "gpu_name",
    "sm_count",
    "compute_capability",
    "driver_version",
    "cuda_runtime_version",
    "cublas_version",
    "cudnn_version",
    "torch_version",
    "cublas_workspace_config",
    "matmul_allow_tf32",
    "cudnn_allow_tf32",
    "float32_matmul_precision",
    "torch_compile",
    "graph_config_hash",
    "r_inv",
    "processor",
)
#: A file written before the processor was named lacks it: it is still read, as another environment.
FIELDS_BEFORE_PROCESSOR = frozenset(FIELDS) - {"processor"}
PROCESSOR_FIELDS = ("model", "instruction_sets", "torch_capability")
CPUINFO = Path("/proc/cpuinfo")
#: The flags that name vector arithmetic. The others (the kernel's mitigations, a hypervisor) can
#: differ between two machines with one processor and change no result.
_VECTOR_SETS = re.compile(r"(?:s?sse|avx|fma|f16c|amx|asimd|sve|sme)[a-z0-9_]*")
R_INV_FIELDS = ("result", "queries", "report_sha256")
#: ADR-034 §3: present only when the policy is served by the inference service, and then all four
#: (the reader accepts the set as a whole). In-process files hold none, byte for byte as before.
SERVICE_FIELDS = ("transport", "workers", "gpus", "host_register", "batching")
TRANSPORT_SERVICE = "service"
HOST_REGISTER_MODES = ("zero_copy", "copy")
BATCHING_MODES = ("mixed", "per_worker")  # ADR-034 §3: rows of several workers per replay or not


def _package_version(*names: str) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _driver_version() -> str | None:
    """The CUDA version the driver supports (``13.0``), None without a device or cuda-bindings."""
    if not torch.cuda.is_available():
        return None
    try:
        cudart = importlib.import_module("cuda.bindings.runtime")  # only the GPU environment
        status, number = cudart.cudaDriverGetVersion()
    except ImportError:
        return None
    if int(status) != 0:
        return None
    return f"{number // 1000}.{(number % 1000) // 10}"


def _cudnn_version() -> str:
    return str(torch.backends.cudnn.version())  # type: ignore[no-untyped-call]


def processor(cpuinfo: Path = CPUINFO) -> dict[str, Any]:
    """The processor: its model, its vector instruction sets and the one torch's kernels use.

    Some numbers are computed on it even when the policy runs on a GPU: the games played on
    Showdown and the batch-1 re-score. What the system does not tell is null or empty.
    """
    try:
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    model = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
    flags = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", text, re.MULTILINE)
    return {
        "model": model[1].strip() if model else None,
        "instruction_sets": sorted(
            {flag for flag in (flags[1].split() if flags else ()) if _VECTOR_SETS.fullmatch(flag)}
        ),
        "torch_capability": torch.backends.cpu.get_cpu_capability(),
    }


def r_inv_entry(passed: bool, queries: int, report_sha256: str) -> dict[str, Any]:
    return {
        "result": "passed" if passed else "failed",
        "queries": queries,
        "report_sha256": report_sha256,
    }


def service_entry(workers: int, gpus: int, host_register: str, batching: str) -> dict[str, Any]:
    """The four service-mode fields (ADR-034 §3); the arguments are checked, never defaulted."""
    for name, value in (("workers", workers), ("gpus", gpus)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if host_register not in HOST_REGISTER_MODES:
        raise ValueError(f"host_register must be one of {list(HOST_REGISTER_MODES)}")
    if batching not in BATCHING_MODES:
        raise ValueError(f"batching must be one of {list(BATCHING_MODES)}")
    return {
        "transport": TRANSPORT_SERVICE,
        "workers": workers,
        "gpus": gpus,
        "host_register": host_register,
        "batching": batching,
    }


def with_service(document: Mapping[str, Any], service: Mapping[str, Any]) -> dict[str, Any]:
    """``document`` (an in-process fingerprint) with the service fields added, as a whole."""
    if set(service) != set(SERVICE_FIELDS):
        raise ValueError(f"service must hold exactly {list(SERVICE_FIELDS)}")
    if set(document) & set(SERVICE_FIELDS):
        raise ValueError("the fingerprint already holds service fields")
    return {**document, **service}


def fingerprint(graph_config_hash: str, r_inv: Mapping[str, Any]) -> dict[str, Any]:
    """The fingerprint of this process's device and torch (a CPU-only torch states nulls)."""
    cuda = torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0) if cuda else None
    if set(r_inv) != set(R_INV_FIELDS):
        raise ValueError(f"r_inv must hold exactly {list(R_INV_FIELDS)}")
    return {
        "gpu_name": props.name if props else None,
        "sm_count": props.multi_processor_count if props else None,
        "compute_capability": f"{props.major}.{props.minor}" if props else None,
        "driver_version": _driver_version(),
        "cuda_runtime_version": torch.version.cuda,
        "cublas_version": _package_version("nvidia-cublas", "nvidia-cublas-cu12"),
        "cudnn_version": _cudnn_version() if cuda else None,
        "torch_version": torch.__version__,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_compile": False,
        "graph_config_hash": graph_config_hash_check(graph_config_hash),
        "r_inv": dict(r_inv),
        "processor": processor(),
    }


def graph_config_hash_check(value: str) -> str:
    if len(value) != HASH_LENGTH or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("graph_config_hash must be 64 lower-case hex digits")
    return value


def write_fingerprint(directory: os.PathLike[str] | str, document: Mapping[str, Any]) -> str:
    """Write ``inference-env.json`` (JCS bytes) into ``directory``; returns its path."""
    path = os.path.join(directory, FINGERPRINT_FILE)
    with open(path, "xb") as handle:
        handle.write(jcs(dict(document)) + b"\n")
    return path


def read_fingerprint(path: os.PathLike[str] | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        document: dict[str, Any] = json.load(handle)
    keys = set(document)
    own = keys - set(SERVICE_FIELDS)
    whole = own in (set(FIELDS), FIELDS_BEFORE_PROCESSOR) and keys - own in (
        set(),
        set(SERVICE_FIELDS),
    )
    named = "processor" not in keys or set(document["processor"]) == set(PROCESSOR_FIELDS)
    if not whole or not named or set(document["r_inv"]) != set(R_INV_FIELDS):
        raise ValueError("inference-env.json does not hold exactly the fingerprint fields")
    if keys & set(SERVICE_FIELDS):
        service_entry(
            document["workers"], document["gpus"], document["host_register"], document["batching"]
        )
        if document["transport"] != TRANSPORT_SERVICE:
            raise ValueError("inference-env.json names an unknown transport")
    return document


def same_environment(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two fingerprints name one environment (the R-inv result is an outcome, not part)."""
    return {k: v for k, v in a.items() if k != "r_inv"} == {
        k: v for k, v in b.items() if k != "r_inv"
    }
