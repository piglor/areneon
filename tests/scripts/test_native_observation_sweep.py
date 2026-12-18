"""The native observation CI sweeps (ADR-033 section 3, #1591): budget, attribution, artifact."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from areneon_ml.regulation import ACTIVE_FORMAT

from scripts import native_observation_sweep as sw

COMMIT = "0123456789abcdef0123456789abcdef01234567"
SEED_A = "a" * 32
SEED_B = "b" * 32
GOOD = "equal 4 / differing or failed 0 / not ported 0\n"
Fake = Callable[[str, list[str], float], sw.RunResult]


@pytest.fixture
def out() -> Iterator[str]:
    relative = f".tmp/sweep-test-{os.getpid()}"
    yield relative
    shutil.rmtree(sw.ROOT / relative, ignore_errors=True)


def fresh_dir(argv: list[str]) -> Path:
    return sw.ROOT / argv[argv.index("--out") + 1]


def play(
    argv: list[str], seeds: tuple[str, ...] = (SEED_A, SEED_B), failed: tuple[str, ...] = ()
) -> None:
    """What the fresh script leaves: a battle file and a recipe per seed, and the failed ones."""
    directory = fresh_dir(argv)
    (directory / "recipes").mkdir(parents=True)
    for seed in seeds:
        (directory / f"{seed}.json").write_text("{}", encoding="utf-8")
        (directory / "recipes" / f"{seed}.json").write_text(
            json.dumps({"seed": f"sodium,{seed}"}), encoding="utf-8"
        )
    listed = [{"seed": f"sodium,{seed}", "kind": "Error", "message": "boom"} for seed in failed]
    (directory / "recipes" / sw.FAILURES).write_text(json.dumps(listed), encoding="utf-8")


def runner(**views: sw.RunResult) -> Fake:
    calls: list[str] = []

    def run(name: str, argv: list[str], timeout: float) -> sw.RunResult:
        calls.append(name)
        if name == "fresh":
            play(argv)
            return sw.RunResult(0, "")
        return views.get(name.partition(".")[0].replace("-", "_"), sw.RunResult(0, GOOD))

    run.calls = calls  # type: ignore[attr-defined]
    return run


def sweep(out: str, run: Fake, *extra: str, clock: Callable[[], float] = lambda: 1000.0) -> int:
    battles = [] if "--battles" in extra else ["--battles", "2"]
    argv = ["light", "--commit", COMMIT, "--out", out, *battles, *extra, "--started", "1000"]
    return sw.main(argv, run, clock)


def report(out: str) -> dict[str, object]:
    text = (sw.ROOT / out / "report.json").read_text(encoding="utf-8")
    return json.loads(text)  # type: ignore[no-any-return]


def recipes(out: str) -> list[str]:
    base = sw.ROOT / out / "artifact" / sw.REGRESSIONS
    return sorted(p.name for p in base.glob("*.json")) if base.is_dir() else []


def test_the_modes_are_the_budgets_of_the_adr() -> None:
    assert (sw.MODES["light"].battles, sw.MODES["light"].budget_seconds) == (16, 900)
    assert (sw.MODES["heavy"].battles, sw.MODES["heavy"].budget_seconds) == (2000, 10800)
    assert set(sw.VIEWS) == {
        "reducer",
        "public",
        "world-facts",
        "history-facts",
        "assumed-sets",
        "rows",
        "encoder",
    }
    assert set(sw.VIEWS) >= sw.PORTED


def test_a_view_with_a_rust_twin_is_compared_with_it_and_the_others_with_themselves() -> None:
    assert sw.view_argv("bin", "reducer", ".tmp/f")[-1] == "--rust"
    assert sw.view_argv("bin", "encoder", ".tmp/f") == [
        "bin",
        "self-run",
        "--all",
        "--views",
        "encoder",
        "--fresh",
        ".tmp/f",
    ]
    assert sw.view_argv("bin", "rows.2", ".tmp/f")[-2:] == ["--shard", "1/3"]
    assert [task for task, _ in sw.tasks()].count("rows.3") == 1
    assert "rows" not in [task for task, _ in sw.tasks()]


def test_a_clean_sweep_passes_and_writes_no_artifact(out: str) -> None:
    assert sweep(out, runner()) == sw.EXIT_PASSED
    document = report(out)
    assert document["verdict"] == "passed"
    assert set(document["views"]) == {task for task, _ in sw.tasks()}  # type: ignore[call-overload]
    assert recipes(out) == []


def test_a_difference_on_a_fresh_battle_is_red_and_leaves_its_recipe_as_the_artifact(
    out: str,
) -> None:
    fresh = f"{out}/fresh"
    line = f"reducer: reducer {fresh}/{SEED_B}.json p2: Compared(Differs(x))\n"
    bad = sw.RunResult(1, line + "equal 3 / differing or failed 1 / not ported 0\n")
    assert sweep(out, runner(reducer=bad)) == sw.EXIT_FAILED
    assert recipes(out) == [f"{SEED_B}.json"]
    assert (
        json.loads(
            (sw.ROOT / out / "artifact" / sw.REGRESSIONS / f"{SEED_B}.json").read_text(
                encoding="utf-8"
            )
        )["seed"]
        == f"sodium,{SEED_B}"
    )
    assert report(out)["regressions"] == [f"{sw.REGRESSIONS}/{SEED_B}.json"]


def test_a_difference_on_a_committed_file_is_red_without_a_recipe(out: str) -> None:
    committed = f"fixtures/showdown/{ACTIVE_FORMAT}/random/b00.json"
    line = f"public: public {committed} p1: Failed(x)\n"
    bad = sw.RunResult(1, line + "equal 0 / differing or failed 1 / not ported 0\n")
    assert sweep(out, runner(public=bad)) == sw.EXIT_FAILED
    assert recipes(out) == []
    assert report(out)["differing"] == [{"view": "public", "file": committed}]


def test_a_view_that_failed_to_run_is_red_even_when_it_names_no_job(out: str) -> None:
    assert sweep(out, runner(rows=sw.RunResult(2, "usage"))) == sw.EXIT_FAILED
    assert report(out)["differing"] == [{"view": "rows", "file": "(exit 2, see the log)"}] * 3


def test_a_fresh_battle_that_did_not_finish_is_red_and_leaves_its_recipe(out: str) -> None:
    def run(name: str, argv: list[str], timeout: float) -> sw.RunResult:
        if name == "fresh":
            play(argv, failed=(SEED_A,))
            return sw.RunResult(1, "")
        return sw.RunResult(0, GOOD)

    assert sweep(out, run) == sw.EXIT_FAILED
    assert recipes(out) == [f"{SEED_A}.json"]
    assert report(out)["fresh_failures"] == [
        {"seed": f"sodium,{SEED_A}", "kind": "Error", "message": "boom"}
    ]


def test_a_fresh_script_that_crashes_runs_no_view(out: str) -> None:
    def crash(name: str, argv: list[str], timeout: float) -> sw.RunResult:
        return sw.RunResult(2, "no engine") if name == "fresh" else sw.RunResult(0, GOOD)

    assert sweep(out, crash) == sw.EXIT_FAILED
    assert report(out)["views"] == {}
    assert report(out)["verdict"] == "the fresh battles could not be played"


def test_a_sweep_over_budget_fails_it_is_not_skipped(out: str) -> None:
    slow = sw.RunResult(124, "", over_budget=True)
    assert sweep(out, runner(reducer=slow)) == sw.EXIT_OVER_BUDGET
    assert report(out)["verdict"] == "over budget"

    def all_slow(name: str, argv: list[str], timeout: float) -> sw.RunResult:
        return slow

    assert sweep(out, all_slow) == sw.EXIT_OVER_BUDGET
    # finishing late is over budget as well, whatever the runs said
    assert sweep(out, runner(), clock=lambda: 1000.0 + 901) == sw.EXIT_OVER_BUDGET
    assert sweep(out, runner(), "--budget", "5", clock=lambda: 1006.0) == sw.EXIT_OVER_BUDGET
    assert sweep(out, runner(), "--budget", "5", clock=lambda: 1004.0) == sw.EXIT_PASSED


def test_a_planted_failure_is_red_with_its_artifact(out: str) -> None:
    run = runner()
    assert sweep(out, run, "--plant-failure") == sw.EXIT_FAILED
    assert recipes(out) == [f"{SEED_A}.json"]
    document = report(out)
    assert document["differing"] == [{"view": "reducer", "file": f"{out}/fresh/{SEED_A}.json"}]
    assert run.calls[0] == "fresh"  # type: ignore[attr-defined]


def test_usage_errors_exit_two(out: str) -> None:
    for argv in (
        ["light", "--commit", "abc"],
        ["light", "--commit", COMMIT, "--battles", "0"],
        ["light", "--commit", COMMIT, "--budget", "0"],
        ["light", "--commit", COMMIT, "--out", "../outside"],
        ["nope", "--commit", COMMIT],
        ["light"],
    ):
        assert sw.main(argv, runner()) == sw.EXIT_USAGE, argv


def test_the_default_runner_runs_the_commands_and_logs_them(
    out: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, Path]] = []

    def fake(
        name: str, argv: list[str], timeout: float, log: Path, cwd: Path = sw.ROOT
    ) -> sw.RunResult:
        seen.append((name, log))
        if name == "fresh":
            play(argv)
        return sw.RunResult(0, GOOD)

    monkeypatch.setattr(sw, "run_command", fake)
    assert sw.main(["light", "--commit", COMMIT, "--out", out, "--battles", "2"]) == sw.EXIT_PASSED
    assert ("fresh", sw.ROOT / out / "logs" / "fresh.log") in seen
    assert report(out)["battles_requested"] == 2


def test_run_command_captures_the_output_and_kills_the_whole_group_on_timeout(
    tmp_path: Path,
) -> None:
    done = sw.run_command(
        "echo", ["sh", "-c", "echo hello; exit 3"], 10, tmp_path / "a" / "echo.log", tmp_path
    )
    assert (done.code, done.output, done.over_budget) == (3, "hello\n", False)
    slow = sw.run_command(
        "slow", ["sh", "-c", "sleep 30 & sleep 30"], 0.3, tmp_path / "slow.log", tmp_path
    )
    assert (slow.code, slow.over_budget) == (124, True)


def test_reports_are_read_from_the_harness_output() -> None:
    text = (
        'reducer: reducer fixtures/x/b01.json p1: Failed("a")\n'
        "reducer fixtures/x/b01.json p2: Compared(Differs(y))\n"
        "rows fixtures/x/b02.json p1: Failed(z)\n"
        "equal 12 / differing or failed 3 / not ported 4\n"
    )
    assert sw.problem_files(text) == [
        ("reducer", "fixtures/x/b01.json"),
        ("rows", "fixtures/x/b02.json"),
    ]
    assert sw.counts(text) == (12, 3, 4)
    assert sw.counts("nothing") == (0, 0, 0)
    assert sw.problem_files("equal 1 / differing or failed 0 / not ported 0\n") == []


def test_a_fresh_script_that_crashed_or_played_less_than_asked_never_passes(out: str) -> None:
    def crashed(name: str, argv: list[str], timeout: float) -> sw.RunResult:
        if name == "fresh":
            fresh_dir(argv).mkdir(parents=True)
            return sw.RunResult(1, "TypeError")
        return sw.RunResult(0, GOOD)

    assert sweep(out, crashed) == sw.EXIT_FAILED
    assert report(out)["verdict"] == "the fresh battles could not be played"
    assert report(out)["views"] == {}
    # two battle files cannot satisfy a sweep of three
    assert sweep(out, runner(), "--battles", "3") == sw.EXIT_FAILED
    assert report(out)["views"] == {}
