"""What a run on the inference service is started with: the worker is the build of the run's engine,
and the service's Python can use the GPU."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from areneon_ml.loop.native_install import (
    WORKER_FILE,
    NativeInstallError,
    WorkerBuild,
    check_service_python,
    check_unit_gpus,
    check_worker_build,
    worker_build,
)
from areneon_ml.loop.native_service import SERVICE_MODULE

COMMIT = "4" * 40


def installed(tmp_path: Path, record: object | None) -> Path:
    worker = tmp_path / WORKER_FILE
    worker.parent.mkdir()
    worker.write_bytes(b"")
    if record is not None:
        text = record if isinstance(record, str) else json.dumps(record)
        (tmp_path / "build.json").write_text(text)
    return worker


def test_the_worker_of_the_runs_engine_is_taken(tmp_path: Path) -> None:
    worker = installed(tmp_path, {"fork_commit": COMMIT, "worker": WORKER_FILE, "file": "x"})
    check_worker_build(worker, COMMIT, required=True)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"fork_commit": "5" * 40, "worker": WORKER_FILE}, "built for engine commit 55555555"),
        ({"fork_commit": COMMIT, "worker": "bin/other"}, "is of 'bin/other', not of this one"),
        ({"fork_commit": COMMIT}, "cannot be read"),
        ("no json", "cannot be read"),
        ("[]", "cannot be read"),
    ],
)
@pytest.mark.parametrize("required", [True, False])
def test_another_build_is_refused_wherever_it_plays(
    tmp_path: Path, record: object, message: str, required: bool
) -> None:
    with pytest.raises(NativeInstallError, match=message):
        check_worker_build(installed(tmp_path, record), COMMIT, required=required)


def test_a_worker_built_by_hand_plays_on_a_cpu_only(tmp_path: Path) -> None:
    worker = installed(tmp_path, None)
    check_worker_build(worker, COMMIT, required=False)
    with pytest.raises(NativeInstallError, match="has no build record"):
        check_worker_build(worker, COMMIT, required=True)


HASHES = {name: hashlib.sha256(text).hexdigest() for name, text in (("w", b""), ("f", b"so"))}


def test_a_record_with_hashes_vouches_for_both_files(tmp_path: Path) -> None:
    named = {"fork_commit": COMMIT, "worker": WORKER_FILE, "file": "python/x.so"}
    hashed = {**named, "worker_sha256": HASHES["w"], "file_sha256": HASHES["f"]}
    worker = installed(tmp_path, hashed)
    extension = tmp_path / "python" / "x.so"
    extension.parent.mkdir()
    extension.write_bytes(b"so")
    assert worker_build(worker) == WorkerBuild(COMMIT, hashed=True)
    check_worker_build(worker, COMMIT, required=True)
    for file in (extension, worker):
        kept = file.read_bytes()
        file.write_bytes(b"built by hand")
        with pytest.raises(NativeInstallError, match=f"{file.name} is not the file of its build"):
            check_worker_build(worker, COMMIT, required=False)
        file.write_bytes(kept)
    extension.unlink()
    with pytest.raises(NativeInstallError, match=r"x\.so is not the file"):
        worker_build(worker)
    # A record from before the hashes stays valid, and says that it vouches for nothing.
    (tmp_path / "build.json").write_text(json.dumps(named))
    assert worker_build(worker) == WorkerBuild(COMMIT, hashed=False)


def python(tmp_path: Path, body: str) -> list[str]:
    """A service command whose interpreter prints ``body``'s output for whatever it is asked."""
    program = tmp_path / "python"
    program.write_text(f"#!{sys.executable}\n{body}\n")
    program.chmod(0o755)
    return ["env", "PYTHONPATH=/a", str(program), "-m", SERVICE_MODULE, "--slots", "4"]


def test_the_services_own_python_is_asked_as_its_command_starts_it(tmp_path: Path) -> None:
    body = """import os, sys
assert os.environ["PYTHONPATH"] == "/a" and sys.argv[1] == "-c" and "--slots" not in sys.argv
print("a warning of the import")
print(1, 1)"""
    check_service_python(python(tmp_path, body))


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("print(0, 0)", "a torch without CUDA: name the one of ml/gpu-env"),
        ("print(1, 0)", "finds no usable GPU"),
        ("raise SystemExit('No module named torch')", "no device: No module named torch"),
        ("", "has no torch"),
    ],
)
def test_a_python_that_cannot_use_the_gpu_is_refused(
    tmp_path: Path, body: str, message: str
) -> None:
    with pytest.raises(NativeInstallError, match=message):
        check_service_python(python(tmp_path, body))


@pytest.mark.parametrize(
    ("named", "asked"),
    [([], "cuda"), (["--device", "cuda:1"], "cuda:1"), (["--device=cuda:2"], "cuda:2")],
)
def test_the_gpu_the_command_names_is_the_one_that_is_looked_for(
    tmp_path: Path, named: list[str], asked: str
) -> None:
    command = [*python(tmp_path, "import sys\nprint(1, int(sys.argv[-1] == 'cuda'))"), *named]
    if asked == "cuda":
        check_service_python(command)
        return
    with pytest.raises(NativeInstallError, match=f"finds no usable GPU '{asked}'"):
        check_service_python(command)


def test_several_units_need_a_gpu_each_and_a_command_that_names_none(tmp_path: Path) -> None:
    command = python(tmp_path, "import sys\nprint(1, int(sys.argv[-1] in ('cuda:0', 'cuda:1')))")
    check_unit_gpus(command, 2)
    check_unit_gpus([*command, "--device", "cuda"], 2)
    with pytest.raises(NativeInstallError, match="finds no usable GPU 'cuda:2'"):
        check_unit_gpus(command, 3)
    for named in (
        [*command, "--device=cuda:1"],
        ["env", "CUDA_VISIBLE_DEVICES=0", *command],
    ):
        with pytest.raises(NativeInstallError, match="the service command names a GPU"):
            check_unit_gpus(named, 2)


def test_a_python_that_is_not_there_is_refused() -> None:
    with pytest.raises(NativeInstallError, match="cannot be started"):
        check_service_python(["/absent/python", "-m", SERVICE_MODULE])


def test_the_question_is_one_a_real_torch_answers() -> None:
    with pytest.raises(NativeInstallError, match=r"without CUDA|no usable GPU"):
        check_service_python(["env", "CUDA_VISIBLE_DEVICES=", sys.executable, "-m", SERVICE_MODULE])
