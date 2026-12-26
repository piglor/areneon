"""What a run on the inference service is started with, checked before anything plays: the game
workers are the build of the run's engine, and the service's Python can use the GPU it is meant to.

Both would otherwise show late or never: a worker of another commit plays other games than the
ledger admitted, and a service on a CPU torch starts, passes its checks and is many times slower.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from areneon_ml.loop import layout
from areneon_ml.loop.native_service import SERVICE_MODULE

#: The worker file as its install's build record names it (``scripts/fetch-native-module.sh``).
WORKER_FILE = "bin/areneon-wave-worker"
_START_S = 180
_CUDA = (
    "import sys, torch; index = torch.device(sys.argv[1]).index or 0; "
    "print(int(torch.version.cuda is not None), "
    "int(torch.cuda.is_available() and index < torch.cuda.device_count()))"
)


class NativeInstallError(ValueError):
    """The run's native programs are not what the run needs."""


@dataclass(frozen=True)
class WorkerBuild:
    """What the worker's install says of its build (``<install>/build.json``)."""

    fork_commit: str
    #: Whether the record holds the worker's hash. One written before it did names the file only.
    hashed: bool


def _install(worker: Path) -> Path:
    return worker.parent.parent


def worker_build(worker: Path) -> WorkerBuild | None:
    """The build record of a worker program, held to the files it names; None without one."""
    path = _install(worker) / "build.json"
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        built, named = str(record["fork_commit"]), record["worker"]
        hashes = {
            _install(worker) / record[name]: record[f"{name}_sha256"]
            for name in ("worker", "file")
            if f"{name}_sha256" in record
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise NativeInstallError("the game worker's build record cannot be read") from error
    if named != "/".join(worker.parts[-2:]):
        raise NativeInstallError(f"the game worker's build record is of {named!r}, not of this one")
    for file, wanted in hashes.items():
        if not file.is_file() or layout.sha256_file(file) != wanted:
            raise NativeInstallError(
                f"{file.name} is not the file of its build record: install both again with "
                "scripts/fetch-native-module.sh"
            )
    return WorkerBuild(built, worker in hashes)


def check_worker_build(worker: Path, backend_commit: str, *, required: bool) -> None:
    """Hold the worker program to the build record of its install.

    ``required``: a worker without a record is refused too. A worker built by hand has none; it may
    play on a CPU, for a test."""
    build = worker_build(worker)
    if build is None:
        if required:
            raise NativeInstallError(
                "the game worker has no build record (build.json in its install): install the "
                "published one with scripts/fetch-native-module.sh"
            )
        return
    if build.fork_commit != backend_commit:
        raise NativeInstallError(
            f"the game worker was built for engine commit {build.fork_commit[:8]}, and the run "
            f"plays {backend_commit[:8]}: install that one with scripts/fetch-native-module.sh"
        )


def _device(command: Sequence[str]) -> str:
    """The device a service command names; its own default is the first GPU."""
    for item, following in itertools.pairwise([*command, ""]):
        if item == "--device":
            return following
        if item.startswith("--device="):
            return item.partition("=")[2]
    return "cuda"


def check_unit_gpus(command: Sequence[str], units: int) -> None:
    """Each of several play units sees one GPU of its own, as its first: the service's command must
    leave the choice to the unit, and there must be as many GPUs as units."""
    if _device(command) not in ("cuda", "cuda:0") or any(
        item.startswith("CUDA_VISIBLE_DEVICES=") for item in command
    ):
        raise NativeInstallError(
            "the service command names a GPU: with several play units each has its own, so leave "
            "--device and CUDA_VISIBLE_DEVICES out of the command"
        )
    check_service_python(command, device=f"cuda:{units - 1}")


def check_service_python(
    command: Sequence[str], env: Mapping[str, str] = os.environ, device: str | None = None
) -> None:
    """Ask the service's own interpreter, as its command starts it, whether its torch has CUDA and
    finds the GPU the service is to use (``device``; None: the one the command names)."""
    device = device or _device(command)
    asked = [*command[: command.index(SERVICE_MODULE) - 1], "-c", _CUDA, device]
    try:
        done = subprocess.run(
            asked, env=dict(env), capture_output=True, text=True, timeout=_START_S, check=False
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise NativeInstallError(f"the service's Python cannot be started: {error}") from error
    said = done.stdout.split()[-2:]
    if done.returncode != 0 or len(said) != 2:  # noqa: PLR2004 (the two answers)
        raise NativeInstallError(
            f"the service's Python has no torch, or {device!r} is no device: "
            f"{done.stderr[-300:].strip()}"
        )
    if said[0] != "1":
        raise NativeInstallError(
            "the service's Python has a torch without CUDA: name the one of ml/gpu-env in the "
            "service command, or give it --device cpu"
        )
    if said[1] != "1":
        raise NativeInstallError(f"the service's torch has CUDA and finds no usable GPU {device!r}")
