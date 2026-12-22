"""The tensor audit's schedule (``loop.audit_schedule``): five clean full generations, then a
sample, again in full after a change, and read from the run's files so that a resume goes on."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.audit_schedule import FULL, STRIDE, audit_setting, worker_digest
from areneon_ml.loop.native_run import NativeRun, summary_dir
from areneon_ml.loop.native_service import ServiceCommandError
from areneon_ml.loop.play import PlayRequest

from tests.ml.loop.support import make_loop
from tests.ml.loop.test_native_run import NativePlayer

ROOT = Path(__file__).parents[3]
WORKER = "a" * 64
SAMPLE = f"sampled:{STRIDE}"
MANY = 64_000


def environment(torch: str = "2", report: str = "r") -> dict[str, Any]:
    return {"torch_version": torch, "r_inv": {"queries": 1, "report_sha256": report}}


def commit(run: Path, generation: int, setting: str = FULL, **over: Any) -> None:
    """A committed generation's two files, as the driver and the service leave them."""
    stride = 1 if setting == FULL else int(setting.split(":")[1])
    directory = layout.generation_dir(run, generation)
    directory.mkdir(parents=True)
    env = environment(over.get("torch", "2"), f"report {generation}")
    layout.write_json(directory / "inference-env.json", env)
    summary_dir(run).mkdir(exist_ok=True)
    layout.write_json(
        summary_dir(run) / f"g{generation:06d}.json",
        {
            "committed_attempt": over.get("attempt", 1),
            "tensor_audit": {"mode": "x", "checked": over.get("decisions", MANY) // stride},
            "audit": {"setting": setting, "worker_sha256": over.get("worker", WORKER)},
        },
    )


def after(run: Path, last: int, worker: str = WORKER, first: bool = False) -> str:
    return audit_setting(run, last, worker, first=first)


def test_five_clean_generations_in_full_then_sampled(tmp_path: Path) -> None:
    seen = [after(tmp_path, 0)]
    for generation in range(1, 9):
        commit(tmp_path, generation, seen[-1])
        seen.append(after(tmp_path, generation))
    assert seen == [FULL] * 5 + [SAMPLE] * 4


def test_a_new_process_audits_one_generation_in_full_and_goes_on(tmp_path: Path) -> None:
    for generation in range(1, 4):
        commit(tmp_path, generation)
    assert after(tmp_path, 3, first=True) == FULL
    commit(tmp_path, 4)
    commit(tmp_path, 5)
    commit(tmp_path, 6, SAMPLE)
    assert after(tmp_path, 6, first=True) == FULL
    commit(tmp_path, 7)  # the resumed process's first, in the same environment
    assert after(tmp_path, 7) == SAMPLE


@pytest.mark.parametrize("change", [{"torch": "3"}, {"worker": "b" * 64}])
def test_a_change_of_what_is_compared_starts_the_count_again(
    tmp_path: Path, change: dict[str, str]
) -> None:
    for generation in range(1, 7):
        commit(tmp_path, generation, FULL if generation < 6 else SAMPLE)
    worker = change.get("worker", WORKER)
    assert after(tmp_path, 6, "c" * 64) == FULL
    seen: list[str] = []
    for generation in range(7, 13):
        commit(tmp_path, generation, seen[-1] if seen else FULL, **change)
        seen.append(after(tmp_path, generation, worker))
    assert seen == [FULL] * 4 + [SAMPLE] * 2


def test_a_generation_played_again_does_not_count_and_missing_evidence_starts_again(
    tmp_path: Path,
) -> None:
    for generation in range(1, 6):
        commit(tmp_path, generation, attempt=2 if generation == 2 else 1)
    assert after(tmp_path, 5) == FULL
    commit(tmp_path, 6)
    assert after(tmp_path, 6) == SAMPLE
    (summary_dir(tmp_path) / "g000004.json").unlink()
    assert after(tmp_path, 6) == FULL
    (summary_dir(tmp_path) / "g000006.json").write_text("{}")
    assert after(tmp_path, 6) == FULL


@pytest.mark.parametrize(
    ("decisions", "setting"),
    [(1_000, FULL), (4_095, FULL), (4_096, "sampled:2"), (20_480, "sampled:10"), (MANY, SAMPLE)],
)
def test_a_small_generation_keeps_a_sample_of_at_least_1024_decisions(
    tmp_path: Path, decisions: int, setting: str
) -> None:
    for generation in range(1, 6):
        commit(tmp_path, generation, decisions=decisions)
    assert after(tmp_path, 5) == setting
    if setting != FULL:
        assert decisions // int(setting.split(":")[1]) >= 1024


def test_the_sample_is_the_windows() -> None:
    plan = json.loads((ROOT / "config/throughput/mc-window-generations.json").read_text())
    assert plan["audit_mode"] == SAMPLE


def test_the_worker_program_is_named_once_and_readable(tmp_path: Path) -> None:
    program = tmp_path / "worker"
    program.write_bytes(b"program")
    digest = hashlib.sha256(b"program").hexdigest()
    assert worker_digest(["p", "--worker-bin", str(program)]) == digest
    assert worker_digest(["p", f"--worker-bin={program}"]) == digest
    for command in (["p"], ["p", "--worker-bin", "a", "--worker-bin=b"]):
        with pytest.raises(ServiceCommandError, match="one --worker-bin"):
            worker_digest(command)
    with pytest.raises(ServiceCommandError, match="cannot be read"):
        worker_digest(["p", "--worker-bin", str(tmp_path / "absent")])


class AuditedPlayer(NativePlayer):
    """Leaves what the schedule reads: an environment record and an audit of ``MANY`` decisions."""

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        assert request.native is not None
        layout.write_json(request.out_dir / "inference-env.json", environment())
        summary = layout.read_json(request.native.summary_path)
        setting = self.states[-1]["audit"]
        checked = MANY if setting == FULL else MANY // STRIDE
        mode = setting.split(":")[0]
        audit = {"mode": mode, "checked": checked, "mismatched": 0, "ms": 5}
        summary |= {"tensor_audit": audit, "committed_attempt": 1}
        layout.write_json(request.native.summary_path, summary)


def test_the_driver_hands_out_the_schedule_records_it_and_goes_on_after_a_resume(
    tmp_path: Path,
) -> None:
    asked: list[str] = []
    for generations in (3, 7):  # the second is a new process on the same run directory
        player = AuditedPlayer()
        loop = make_loop(tmp_path, player=player)
        loop.native = NativeRun({}, {}, wave=True, workers=3, worker_sha256=WORKER)
        loop.run(generations)
        asked += [state["audit"] for state in player.states]
    assert asked == [FULL] * 5 + [SAMPLE] * 2
    for generation, setting in enumerate(asked, start=1):
        summary = json.loads((tmp_path / "native" / f"g{generation:06d}.json").read_text())
        assert summary["audit"] == {"setting": setting, "worker_sha256": WORKER}
        metrics = json.loads((tmp_path / "metrics" / f"g{generation:06d}.json").read_text())
        assert metrics["tensor_audit"] == summary["tensor_audit"]
        assert metrics["tensor_audit"]["mode"] == setting.split(":")[0]
