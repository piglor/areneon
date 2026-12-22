"""The tensor audit's schedule (``loop.audit_schedule``): five clean full generations, then a
sample, again in full after a change, and read from the run's files so that a resume goes on."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.audit_schedule import (
    CODE,
    FULL,
    SAMPLED,
    ProgramFiles,
    Programs,
    audit_setting,
    worker_program,
)
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_run import NativeRun, summary_dir
from areneon_ml.loop.native_service import ServiceCommandError
from areneon_ml.loop.play import PlayRequest

from tests.ml.loop.support import make_loop
from tests.ml.loop.test_native_run import NativePlayer

ROOT = Path(__file__).parents[3]
WORKER = "a" * 64
PROGRAMS = Programs(WORKER, "b" * 64)


def environment(torch: str = "2", report: str = "r") -> dict[str, Any]:
    return {"torch_version": torch, "r_inv": {"queries": 1, "report_sha256": report}}


def commit(run: Path, generation: int, setting: str = FULL, **over: Any) -> None:
    """A committed generation's two files, as the driver and the service leave them."""
    directory = layout.generation_dir(run, generation)
    directory.mkdir(parents=True)
    env = environment(over.get("torch", "2"), f"report {generation}")
    layout.write_json(directory / "inference-env.json", env)
    summary_dir(run).mkdir(exist_ok=True)
    programs = asdict(over.get("programs", PROGRAMS))
    layout.write_json(
        summary_dir(run) / f"g{generation:06d}.json",
        {
            "committed_attempt": over.get("attempt", 1),
            "audit": {"setting": setting, **programs},
        },
    )


def after(run: Path, last: int, programs: Programs = PROGRAMS, first: bool = False) -> str:
    return audit_setting(run, last, programs, first=first)


def test_five_clean_generations_in_full_then_sampled(tmp_path: Path) -> None:
    seen = [after(tmp_path, 0)]
    for generation in range(1, 9):
        commit(tmp_path, generation, seen[-1])
        seen.append(after(tmp_path, generation))
    assert seen == [FULL] * 5 + [SAMPLED] * 4


def test_a_new_process_audits_one_generation_in_full_and_goes_on(tmp_path: Path) -> None:
    for generation in range(1, 4):
        commit(tmp_path, generation)
    assert after(tmp_path, 3, first=True) == FULL
    commit(tmp_path, 4)
    commit(tmp_path, 5)
    commit(tmp_path, 6, SAMPLED)
    assert after(tmp_path, 6, first=True) == FULL
    commit(tmp_path, 7)  # the resumed process's first, in the same environment
    assert after(tmp_path, 7) == SAMPLED


OTHER_WORKER = Programs("c" * 64, PROGRAMS.code_sha256)
OTHER_CODE = Programs(WORKER, "c" * 64)


@pytest.mark.parametrize(
    "change", [{"torch": "3"}, {"programs": OTHER_WORKER}, {"programs": OTHER_CODE}]
)
def test_a_change_first_seen_in_a_sampled_generation_starts_the_count_again(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    for generation in range(1, 7):
        commit(tmp_path, generation, FULL if generation < 6 else SAMPLED)
    programs = change.get("programs", PROGRAMS)
    # Generation 7 was asked for as a sample and ran under the change: five full ones follow.
    commit(tmp_path, 7, SAMPLED, **change)
    seen = [after(tmp_path, 7, programs)]
    for generation in range(8, 15):
        commit(tmp_path, generation, seen[-1], **change)
        seen.append(after(tmp_path, generation, programs))
    assert seen == [FULL] * 5 + [SAMPLED] * 3


@pytest.mark.parametrize("programs", [OTHER_WORKER, OTHER_CODE])
def test_a_changed_program_is_seen_before_it_plays(tmp_path: Path, programs: Programs) -> None:
    for generation in range(1, 7):
        commit(tmp_path, generation)
    assert after(tmp_path, 6) == SAMPLED
    assert after(tmp_path, 6, programs) == FULL


def test_going_back_to_an_earlier_environment_starts_the_count_again_too(tmp_path: Path) -> None:
    for generation in range(1, 6):
        commit(tmp_path, generation)
    commit(tmp_path, 6, SAMPLED, torch="3")
    commit(tmp_path, 7)
    assert after(tmp_path, 7) == FULL


def test_a_generation_played_again_does_not_count_and_missing_evidence_starts_again(
    tmp_path: Path,
) -> None:
    for generation in range(1, 6):
        commit(tmp_path, generation, attempt=2 if generation == 2 else 1)
    assert after(tmp_path, 5) == FULL
    commit(tmp_path, 6)
    assert after(tmp_path, 6) == SAMPLED
    (summary_dir(tmp_path) / "g000004.json").unlink()
    assert after(tmp_path, 6) == FULL
    (summary_dir(tmp_path) / "g000006.json").write_text("{}")
    assert after(tmp_path, 6) == FULL


def test_the_sample_is_the_windows() -> None:
    plan = json.loads((ROOT / "config/throughput/mc-window-generations.json").read_text())
    assert plan["audit_mode"] == SAMPLED


def tree(tmp_path: Path) -> ProgramFiles:
    worker = tmp_path / "worker"
    worker.write_bytes(b"program")
    for directory, _pattern in CODE:
        (tmp_path / "repo" / directory / "deep").mkdir(parents=True)
        (tmp_path / "repo" / directory / "deep" / "a.py").write_text("1")
    return ProgramFiles(worker, tmp_path / "repo")


def test_the_programs_are_the_worker_and_every_source_file(tmp_path: Path) -> None:
    files = tree(tmp_path)
    before = files.read()
    assert before.worker_sha256 == hashlib.sha256(b"program").hexdigest()
    assert files.read() == before
    for directory, _pattern in CODE:
        path = files.repo / directory / "deep" / "a.py"
        path.write_text("2")
        assert files.read().code_sha256 != before.code_sha256
        path.write_text("1")
    renamed = files.repo / CODE[0][0] / "deep" / "b.py"
    (files.repo / CODE[0][0] / "deep" / "a.py").rename(renamed)
    assert files.read().code_sha256 != before.code_sha256
    files.worker.write_bytes(b"another")
    assert files.read().worker_sha256 != before.worker_sha256
    files.worker.unlink()
    with pytest.raises(ServiceCommandError, match="cannot be read"):
        files.read()


def test_the_source_directories_exist() -> None:
    for directory, pattern in CODE:
        assert any((ROOT / directory).rglob(pattern)), directory


def test_the_worker_program_is_named_once() -> None:
    assert worker_program(["p", "--worker-bin", "/w"]) == Path("/w")
    assert worker_program(["p", "--worker-bin=/w"]) == Path("/w")
    for command in (["p"], ["p", "--worker-bin", "a", "--worker-bin=b"]):
        with pytest.raises(ServiceCommandError, match="one --worker-bin"):
            worker_program(command)


class AuditedPlayer(NativePlayer):
    """Leaves what the schedule reads: an environment record and an audit in the mode asked for."""

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        assert request.native is not None
        layout.write_json(request.out_dir / "inference-env.json", environment())
        summary = layout.read_json(request.native.summary_path)
        mode = self.states[-1]["audit"].split(":")[0]
        audit = {"mode": mode, "checked": 9, "mismatched": 0, "ms": 5}
        summary |= {"tensor_audit": audit, "committed_attempt": 1}
        layout.write_json(request.native.summary_path, summary)


def test_the_driver_hands_out_the_schedule_records_it_and_goes_on_after_a_resume(
    tmp_path: Path,
) -> None:
    files = tree(tmp_path)
    run = tmp_path / "run"
    asked: list[str] = []
    for generations in (3, 7):  # the second is a new process on the same run directory
        player = AuditedPlayer()
        loop = make_loop(run, player=player)
        loop.native = NativeRun({}, {}, wave=True, workers=3, programs=files)
        loop.run(generations)
        asked += [state["audit"] for state in player.states]
    assert asked == [FULL] * 5 + [SAMPLED] * 2
    for generation, setting in enumerate(asked, start=1):
        summary = json.loads((run / "native" / f"g{generation:06d}.json").read_text())
        assert summary["audit"] == {"setting": setting, **asdict(files.read())}
        metrics = json.loads((run / "metrics" / f"g{generation:06d}.json").read_text())
        assert metrics["tensor_audit"] == summary["tensor_audit"]
        assert metrics["tensor_audit"]["mode"] == setting.split(":")[0]


@pytest.mark.parametrize("per_generation", [False, True])
def test_a_worker_replaced_during_a_run_is_noticed_where_it_is_started_again(
    tmp_path: Path, per_generation: bool
) -> None:
    files = tree(tmp_path)

    class Replacing(AuditedPlayer):
        def play(self, request: PlayRequest) -> None:
            super().play(request)
            if request.generation == 6:
                files.worker.write_bytes(b"another")

    player = Replacing()
    loop = make_loop(tmp_path / "run", player=player)
    loop.native = NativeRun(
        {}, {}, wave=True, workers=3, programs=files, per_generation=per_generation
    )
    loop.run(8)
    asked = [state["audit"] for state in player.states]
    # A session's service goes on with the program it was started from.
    assert asked[6:] == ([FULL] * 2 if per_generation else [SAMPLED] * 2)


def test_a_worker_that_is_gone_ends_the_run_before_it_plays(tmp_path: Path) -> None:
    files = tree(tmp_path)
    files.worker.unlink()
    player = AuditedPlayer()
    loop = make_loop(tmp_path / "run", player=player)
    loop.native = NativeRun({}, {}, wave=True, workers=3, programs=files)
    with pytest.raises(LoopError, match="cannot be read"):
        loop.run(1)
    assert player.requests == []
