"""The tensor audit's schedule (``loop.audit_schedule``): five clean full generations, then a
sample, again in full after a change, and read from the run's files so that a resume goes on."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.audit_schedule import (
    FULL,
    SAMPLED,
    SOURCES,
    ProgramFiles,
    Programs,
    audit_setting,
    covered,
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
PROGRAMS = Programs(WORKER, "b" * 64, "b" * 64)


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
            "audit": {"setting": setting, **programs, **over.get("said", {})},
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


OTHER_WORKER = replace(PROGRAMS, worker_sha256="c" * 64)
OTHER_CODE = replace(PROGRAMS, played_code_sha256="c" * 64)
OTHER_AUDIT = replace(PROGRAMS, audited_code_sha256="c" * 64)


@pytest.mark.parametrize(
    "change", [{"torch": "3"}, *({"programs": p} for p in (OTHER_WORKER, OTHER_CODE, OTHER_AUDIT))]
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


@pytest.mark.parametrize("programs", [OTHER_WORKER, OTHER_CODE, OTHER_AUDIT])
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


def test_a_generation_the_checkout_changed_under_counts_for_nothing(tmp_path: Path) -> None:
    for generation in range(1, 9):
        said = {"checkout_changed_during_play": True} if generation == 3 else {}
        commit(tmp_path, generation, said=said)
    assert after(tmp_path, 7) == FULL
    assert after(tmp_path, 8) == SAMPLED


def test_the_sample_is_the_windows() -> None:
    plan = json.loads((ROOT / "config/throughput/mc-window-generations.json").read_text())
    assert plan["audit_mode"] == SAMPLED


def tree(tmp_path: Path) -> ProgramFiles:
    worker = tmp_path / "worker"
    worker.write_bytes(b"program")
    for source in SOURCES:
        (tmp_path / "repo" / source / "deep").mkdir(parents=True)
        (tmp_path / "repo" / source / "deep" / "a.json").write_text("1")
    return ProgramFiles(worker, tmp_path / "repo")


def test_every_file_a_run_can_read_is_in_the_code_hash(tmp_path: Path) -> None:
    files = tree(tmp_path)
    before = files.read()
    assert before.worker_sha256 == hashlib.sha256(b"program").hexdigest()
    assert before.played_code_sha256 == before.audited_code_sha256
    for source in SOURCES:
        path = files.repo / source / "deep" / "a.json"
        path.write_text("2")
        assert files.code_digest() != before.played_code_sha256
        path.write_text("1")
    for left_out in ("tests", "node_modules", "__pycache__", ".venv"):
        (files.repo / "packages" / left_out).mkdir()
        (files.repo / "packages" / left_out / "a.ts").write_text("1")
        assert not covered(f"packages/{left_out}/a.ts")
    assert files.read() == before
    (files.repo / "config" / "deep" / "a.json").rename(files.repo / "config" / "deep" / "b.json")
    assert files.code_digest() != before.played_code_sha256


def test_a_session_keeps_what_plays_and_reads_what_audits_again(tmp_path: Path) -> None:
    files = tree(tmp_path)
    session = files.read()
    (files.repo / "config" / "deep" / "a.json").write_text("2")
    files.worker.unlink()  # its program runs already: it is not read again
    found = files.read(session)
    assert found == replace(session, audited_code_sha256=files.code_digest())
    assert found != session
    with pytest.raises(ServiceCommandError, match="cannot be read"):
        files.read()


#: Tracked places a source names although no play or audit reads them there, and why.
NOT_READ = {
    "crates/": "compiled into the worker program, which has a hash of its own",
    "docs/": "named in comments",
    "scripts/": "tools run by hand, named in comments and messages",
    "vendor/": "the pinned engines: the ledger and the engine data hold their commits",
    "ml/gpu-env": "the service's Python packages: the environment record holds their versions",
}
TOPS = "config|crates|db|docs|fixtures|ml|packages|rules|scripts|vendor"
NAMED = re.compile(rf"""["'`](?:\.{{1,2}}/)*((?:{TOPS})/[A-Za-z0-9_.\-/]*)""")
JOINED = re.compile(rf"""/ "({TOPS})" / "([^"]+)\"""")


def git_files(*paths: str) -> list[str]:
    command = ["git", "ls-files", *paths]
    return subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def test_every_repository_path_the_running_code_names_is_covered() -> None:
    """The Rust worker, the TypeScript and the Python that play or audit: a table one of them
    reads from the checkout must change the hash."""
    named: dict[str, str] = {}
    for file in git_files("crates", "ml/areneon_ml", "packages"):
        if ("/src/" in file or file.startswith("ml/")) and file.endswith(
            (".rs", ".ts", ".cjs", ".py")
        ):
            text = (ROOT / file).read_text(encoding="utf-8")
            named |= {m.group(1): file for m in NAMED.finditer(text)}
            named |= {f"{m.group(1)}/{m.group(2)}": file for m in JOINED.finditer(text)}
    # The scan sees the table the Rust reader opens in the Python package.
    assert any(name.startswith("ml/areneon_ml/reducer/data/") for name in named)
    missed = {
        name: file
        for name, file in named.items()
        if not covered(f"{name}/x")
        and not name.startswith(tuple(NOT_READ))
        and "/test/" not in name
    }
    assert missed == {}


OPENED = """
import json, os, sys
seen = set()
def note(event, args):
    if event == "open" and isinstance(args[0], str):
        seen.add(os.path.realpath(args[0]))
sys.addaudithook(note)
from areneon_ml.loop.digest_service import DigestService
from tests.ml.model.support import encoder
document = json.load(open("fixtures/native-loop/audit-queries.json"))
DigestService(encoder()).digest(document["queries"][0]["query"])
json.dump(sorted(seen), sys.stdout)
"""


def test_every_checkout_file_the_audit_opens_is_covered() -> None:
    """The digest service answers a real query in a process that notes what it opens."""
    roots = os.pathsep.join(str(ROOT / part) for part in ("ml", "packages/schema/python", "."))
    out = subprocess.run(
        [sys.executable, "-c", OPENED],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": roots},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    opened = {os.path.relpath(path, ROOT) for path in json.loads(out)}
    read = {path for path in opened & set(git_files()) if not path.startswith("tests/")}
    assert any(path.startswith("ml/areneon_ml/reducer/data/") for path in read)
    assert {path for path in read if not covered(path)} == set()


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


class Changing(AuditedPlayer):
    """Rewrites a file while generation 6 plays."""

    def __init__(self, changed: Path) -> None:
        super().__init__()
        self.changed = changed

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        if request.generation == 6:
            self.changed.write_text("2")


def changed_run(
    tmp_path: Path, files: ProgramFiles, changed: Path, per_generation: bool
) -> tuple[list[str], list[dict[str, Any]]]:
    """The settings asked for, and the audit records left, of 13 generations."""
    player = Changing(changed)
    loop = make_loop(tmp_path / "run", player=player)
    loop.native = NativeRun(
        {}, {}, wave=True, workers=3, programs=files, per_generation=per_generation
    )
    loop.run(13)
    names = [tmp_path / "run" / "native" / f"g{g:06d}.json" for g in range(1, 14)]
    records = [json.loads(name.read_text())["audit"] for name in names]
    return [state["audit"] for state in player.states], records


@pytest.mark.parametrize("per_generation", [False, True])
def test_a_worker_replaced_during_a_run_is_noticed_where_it_is_started_again(
    tmp_path: Path, per_generation: bool
) -> None:
    files = tree(tmp_path)
    asked, _ = changed_run(tmp_path, files, files.worker, per_generation)
    # A session's service goes on with the program it was started from.
    again = [FULL] * 5 + [SAMPLED] * 2 if per_generation else [SAMPLED] * 7
    assert asked == [FULL] * 5 + [SAMPLED] + again


@pytest.mark.parametrize("per_generation", [False, True])
def test_a_checkout_that_changes_during_a_run_restarts_the_count_and_is_said(
    tmp_path: Path, per_generation: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    files = tree(tmp_path)
    old = files.code_digest()
    table = files.repo / "ml/areneon_ml" / "deep" / "a.json"
    asked, records = changed_run(tmp_path, files, table, per_generation)
    assert asked == [FULL] * 5 + [SAMPLED] + [FULL] * 5 + [SAMPLED] * 2
    new = files.code_digest()
    assert records[5]["checkout_changed_during_play"] is True
    assert "checkout_changed_during_play" not in records[6]
    # A session plays on with the old files, and every later record says so.
    assert records[12]["audited_code_sha256"] == new
    assert records[12]["played_code_sha256"] == (new if per_generation else old)
    assert records[12].get("checkout_changed", False) is not per_generation
    said = capsys.readouterr().err
    assert said.count("WARNING: the checkout this run was started from changed") == 1


def test_a_checkout_that_changes_between_two_generations_is_said_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = tree(tmp_path)

    def stage(generation: int, name: str) -> None:
        if (generation, name) == (1, "trained"):
            (files.repo / "rules" / "deep" / "a.json").write_text("2")

    loop = make_loop(tmp_path / "run", player=AuditedPlayer(), on_stage=stage)
    loop.native = NativeRun({}, {}, wave=True, workers=3, programs=files)
    loop.run(2)
    assert "changed before generation 2" in capsys.readouterr().err
    second = json.loads((tmp_path / "run" / "native" / "g000002.json").read_text())["audit"]
    assert second["checkout_changed"] is True
    assert "checkout_changed_during_play" not in second


def test_a_worker_that_is_gone_ends_the_run_before_it_plays(tmp_path: Path) -> None:
    files = tree(tmp_path)
    files.worker.unlink()
    player = AuditedPlayer()
    loop = make_loop(tmp_path / "run", player=player)
    loop.native = NativeRun({}, {}, wave=True, workers=3, programs=files)
    with pytest.raises(LoopError, match="cannot be read"):
        loop.run(1)
    assert player.requests == []
