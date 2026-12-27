"""scripts/trial.py: the two short runs' files, and what their speed says about the cost."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import backend_ledger, metrics
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.run_limits import read_limits

from scripts import (
    learning_rate_pilot,
    native_profile,
    run_budget,
    run_host,
    run_status,
    start_run,
    start_settings,
)
from scripts import trial as tr
from tests.scripts.test_run_budget import LIMITS, write

ROOT = Path(__file__).resolve().parents[2]
NAMES = (run_host.ROOT / "tests/native_ledger_names.py").read_text()
#: Written by the native play itself (`native-generation.test.ts` keeps it so).
NATIVE = ROOT / "fixtures/native-loop/native-summary.json"
STEADY = learning_rate_pilot.rate(ROOT, "steady")


def ledger_form() -> tuple[Path, dict[str, Any]]:
    """The live battle ledger's committed form and its header."""
    suffix = NAMES.split('NATIVE_BATTLE_LEDGER_SUFFIX = "')[1].split('"')[0]
    form = next((ROOT / "config/backends").glob(f"*.native-battle.routing.{suffix}.jsonl"))
    with form.open(encoding="utf-8") as lines:
        header: dict[str, Any] = json.loads(lines.readline())["header"]
    return form, header


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A set-up machine: this checkout's records, and an install that names the live ledger."""
    (tmp_path / "config").symlink_to(ROOT / "config")
    installed = tmp_path / run_host.STATE / run_host.INSTALLED
    installed.parent.mkdir(parents=True)
    native = {"ledger_hash": ledger_form()[1]["admission_hash"]}
    installed.write_text(json.dumps({"node_bin": "/n", "native": native}))
    write(tmp_path / run_budget.BUDGET, LIMITS)
    return tmp_path


def settled(root: Path) -> dict[str, Any]:
    """The start settings, as `prepare` keeps them for the runs."""
    found = start_settings.on_record(ROOT, start_settings.L4)
    path = root / tr.FILES / tr.SETTINGS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({start_settings.FIELD: found}))
    return found


def fill(argv: Sequence[str], **_: object) -> str:
    """The script that fills in the source hashes, without the engine."""
    assert argv[0] == "/n/node"
    return Path(argv[-1]).read_text().replace(tr.PLACEHOLDER, "a" * 64)


def fetch(dest: Path, _repo: str) -> Path:
    dest.mkdir(parents=True)
    return dest / "train-md-v1"


def prepared(root: Path, *, rows: bool = True) -> dict[str, dict[str, Any]]:
    paths = tr.prepare(
        root, (2304, 768), 2, learning_rate="rising", rows=rows, fetch=fetch, run=fill
    )
    return {path.stem: json.loads(path.read_text()) for path in paths}


def test_all_runs_learn_at_the_rate_that_won_the_pilot(root: Path) -> None:
    for config in prepared(root).values():
        assert config["ppo"]["learning_rate_schedule"]["final_micro"] == 150


def test_both_runs_are_whole_configs_that_differ_only_in_the_sheets(root: Path) -> None:
    configs = prepared(root)
    sheet, control = configs[tr.SHEET], configs[tr.CONTROL]
    small = ("trial-sheet-small", "trial-control-small")
    assert tuple(configs) == (tr.SHEET, tr.CONTROL, *small) == tr.RUNS
    for config in configs.values():
        read_run_config(config)
        generation = config["generation"]
        assert config["model"]["encoder"]["max_moves"] == 9
        parts = [generation["games"], *(b["games"] for b in generation["baseline_games"])]
        assert parts == (
            [512, 128, 128] if config["seeds"]["run_key"] in small else [1536, 384, 384]
        )
        assert config["team_dataset"]["path"] == ".tmp/trial/train-md-v1"
        assert tr.PLACEHOLDER not in json.dumps(config)
    for large, key in zip((sheet, control), small, strict=True):
        assert configs[key] | {part: large[part] for part in ("generation", "seeds")} == large
    # Closed games are played from the start, as in the later part of a real run.
    assert sheet.pop("sheet_regimes")["open_only_generations"] == 0
    options = sheet["model"]["encoder"]["options"]
    assert options.pop("opponent_sheet")["feature_set"] == "opponent-sheet/1"
    rows = [c["model"]["encoder"]["options"].pop("candidate_features") for c in (sheet, control)]
    assert [r["feature_set"] for r in rows] == ["probe-damage-sheet/1", "probe-damage/4"]
    assert [c["seeds"].pop("run_key") for c in (sheet, control)] == [tr.SHEET, tr.CONTROL]
    assert sheet == control


def test_the_engines_are_the_installed_ledger_and_its_probe_ledger(root: Path) -> None:
    form, header = ledger_form()
    battle, probe = prepared(root)[tr.CONTROL]["generation"]["backends"]
    assert battle["admission_hash"] == header["admission_hash"]
    assert battle["tier"] == header["tier"]
    assert probe["kind"] == "probe-native"
    assert probe["backend_commit"] == battle["backend_commit"]
    assert run_host.check_probe_ledger(ROOT, form, header).is_file()


def test_without_damage_rows_no_probe_is_named(root: Path) -> None:
    config = prepared(root, rows=False)[tr.CONTROL]
    assert len(config["generation"]["backends"]) == 1
    assert "candidate_features" not in config["model"]["encoder"]["options"]


def test_the_limits_need_no_bucket_and_count_the_hours(root: Path) -> None:
    prepared(root)
    limits = read_limits(root / tr.FILES / f"limits-{tr.SHEET}.json")
    assert (limits.run_key, limits.max_hours, limits.max_generations) == (tr.SHEET, 2, 2)
    assert read_limits(root / tr.FILES / "limits-trial-sheet-small.json").max_hours == 1
    assert limits.max_unpushed_generations > limits.max_generations
    assert limits.plateau_every > limits.max_generations
    # The timed generation has a check beside its play, as every one of a real run.
    assert (limits.collapse_generations, limits.collapse_alarms_in_a_row) == ((1, tr.TIMED), 2)


@pytest.mark.parametrize(("games", "good"), [(768, True), (12, True), (770, False), (6, False)])
def test_the_size_keeps_every_opponents_share(games: int, good: bool) -> None:
    template = json.loads((ROOT / tr.TEMPLATE).read_text())
    if good:
        generation = tr.scaled(template, games)
        assert generation["games"] == games * 2 // 3
        return
    with pytest.raises(tr.Refused, match="multiple of 12"):
        tr.scaled(template, games)


def test_a_machine_without_the_native_engine_is_refused(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / run_host.STATE / run_host.INSTALLED).write_text('{"native": null}')
    assert (
        tr.main(["prepare", "--games", "2304", "768", "--learning-rate", "steady"], root=root) == 1
    )
    assert "set up without the native engine" in capsys.readouterr().err


def test_prepare_prints_the_configs(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stand_in(prepare: Callable[..., list[Path]] = tr.prepare, **more: Any) -> Any:
        return lambda *args, **options: prepare(*args, **options, **more)

    monkeypatch.setattr(tr, "prepare", stand_in(fetch=fetch, run=fill))
    assert (
        tr.main(["prepare", "--games", "2304", "768", "--learning-rate", "steady"], root=root) == 0
    )
    assert capsys.readouterr().out.split() == [
        ".tmp/trial/trial-sheet.json",
        ".tmp/trial/trial-control.json",
        ".tmp/trial/trial-sheet-small.json",
        ".tmp/trial/trial-control-small.json",
    ]


def timed(root: Path, key: str, seconds: int, rate: dict[str, Any] = STEADY) -> None:
    """The large run of this kind and the small one: 100 s are fixed, the rest goes by the games."""
    for run in (key, f"{key}-small"):
        tr.started_file(root, run).parent.mkdir(parents=True, exist_ok=True)
        tr.started_file(root, run).write_text(json.dumps(settled(root)))
    one(root, key, seconds, 2304, rate)
    one(root, f"{key}-small", 100 + (seconds - 100) // 3, 768, rate)


def one(root: Path, key: str, seconds: int, games: int, rate: dict[str, Any]) -> None:
    """A run's records, as the code that writes them makes them: a new shape there fails here."""
    run = root / ".tmp/runs" / key
    (run / "native").mkdir(parents=True, exist_ok=True)
    (run / "native/g000002.json").write_bytes(NATIVE.read_bytes())
    raw = json.loads((ROOT / tr.TEMPLATE).read_text())
    sixth = [part | {"games": games // 6} for part in raw["generation"]["baseline_games"]]
    assert len(sixth) == 2
    raw["generation"] |= {"games": games * 2 // 3, "baseline_games": sixth}
    raw["ppo"] |= rate
    config = read_run_config(raw)
    (run / "run-config.json").write_text(json.dumps(raw))
    phases = {"play": seconds * 600, "train": seconds * 400}
    counts, peaks = metrics.Counts(games=2000), metrics.Peaks(None)
    metrics.write_metrics(run, metrics.build_metrics(config, 2, phases, counts, peaks))


def answer(root: Path, capsys: pytest.CaptureFixture[str], *words: str) -> tuple[int, Any]:
    argv = ["result", "--price", "0.5", "--extra-hours", "10", *words]
    code = tr.main(argv, root=root)
    return code, json.loads(capsys.readouterr().out)


def test_the_result_is_the_cost_of_every_size(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    timed(root, tr.SHEET, 1000)
    assert tr.main(["result", "--price", "0.5"], root=root) == 1
    assert "trial-control has no record" in capsys.readouterr().err
    timed(root, tr.CONTROL, 800)
    every = [word for size in ("768x40", "2304x40", "768x120") for word in ("--size", size)]
    code, found = answer(root, capsys, *every, "--money", "1000")
    # 2,304 x 40: 40 x 1,800 s is 20 hours for a seed, two seeds are declared, and 10 hours on top.
    names = ("size", "estimated", "hours", "cost")
    assert (code, found["seeds"]) == (0, 2)
    # Which limits it was judged by, and none of their amounts: the result is sent around.
    assert found["limits_hash"] == run_budget.read_budget(root).hash
    assert not {"money", "most_hours"} & set(found)
    assert found["own_money"] is True  # not the sum of those limits
    assert answer(root, capsys)[1]["own_money"] is False
    assert [[one[name] for name in names] for one in found["sizes"]] == [
        ["768x40", False, 26.3, 13.14],
        ["2304x40", False, 50.0, 25.0],
        ["768x120", False, 58.9, 29.43],
    ]
    assert found["machine"] is None  # nobody set this one up
    assert found["learning_rate"] == "steady"
    assert found["start_settings"] == start_settings.on_record(ROOT, start_settings.L4)
    assert found["runs"][tr.SHEET]["phase_seconds"] == dict.fromkeys(metrics.PHASES, 0) | {
        "play": 600,
        "train": 400,
    }
    assert found["runs"][tr.SHEET]["routed_games"] == 3  # as in the sample


@pytest.mark.parametrize(
    ("words", "code", "verdict"),
    [
        (["--money", "25"], 0, "go"),
        (["--money", "24.99"], 1, "stop"),  # one seed alone would cost 15
        (["--money", "24.99", "--seeds", "1"], 0, "go"),
        ([], 0, "go"),
        (["--extra-hours", "48"], 0, "go"),  # 44 USD exactly is no more than the limit
        (["--extra-hours", "49"], 1, "stop"),
        (["--price", "0.1", "--extra-hours", "91"], 1, "stop"),  # cheap, but over 130 hours
    ],
)
def test_the_verdict_is_for_every_declared_seed(
    root: Path, capsys: pytest.CaptureFixture[str], words: list[str], code: int, verdict: str
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    got, found = answer(root, capsys, *words)
    assert (got, [(one["size"], one["verdict"]) for one in found["sizes"]]) == (
        code,
        [("2304x40", verdict)],
    )


def test_the_result_counts_the_hours_of_the_trials_machine_at_their_price(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    made = root / ".git/description"
    made.parent.mkdir()
    made.touch()
    os.utime(made, (time.time() - 7200, time.time() - 7200))
    monkeypatch.setattr(run_status, "boot_time", lambda: None)
    _, found = answer(root, capsys, "--trial-price", "3")
    assert found["machine"] == {"id": int(made.stat().st_mtime), "hours": 2.0, "price": 3}
    # 50 hours at 0.5 USD, as without a machine, and the trial's own two at 3 USD.
    assert [(one["hours"], one["cost"]) for one in found["sizes"]] == [(52.0, 31.0)]
    assert answer(root, capsys)[1]["machine"]["price"] == 0.5
    assert answer(root, capsys, "--trial-price", "3", "--money", "30.9")[0] == 1


@pytest.mark.parametrize("other", [{"epochs": 2}, learning_rate_pilot.rate(ROOT, "rising")])
def test_a_trial_that_mixed_its_learning_rates_or_ran_at_no_known_one_has_no_result(
    root: Path, capsys: pytest.CaptureFixture[str], other: dict[str, Any]
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800, rate=other)
    assert tr.main(["result"], root=root) == 1
    assert "did not all learn at one of the pilot's" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("small", "large", "games", "seconds"),
    [
        (400, 1000, 768, 400),
        (400, 1000, 2304, 1000),
        (400, 1000, 1536, 700),  # between them
        (400, 1000, 384, 250),  # the 100 s that do not depend on the games stay
        (400, 1000, 4608, 1900),
        (200, 1000, 384, 100),  # a line that falls too fast: never less than the share
        (400, 390, 1536, 400),  # noise: more games never take less
    ],
)
def test_a_size_has_the_time_that_was_measured_or_lies_on_the_line_between(
    small: int, large: int, games: int, seconds: int
) -> None:
    runs = {
        "trial-sheet": {"games": 2304, "seconds": large},
        "trial-sheet-small": {"games": 768, "seconds": small},
    }
    assert tr.generation_seconds(runs, tr.SHEET, games) == seconds


def later(root: Path, key: str, seconds: Sequence[int], mode: str = "sampled") -> None:
    """The rounds after those with the full audit, of a run that has been `timed`."""
    run = root / ".tmp/runs" / key
    config = read_run_config(json.loads((run / "run-config.json").read_text()))
    audit = {"mode": mode, "checked": 9, "mismatched": 0, "ms": 5}
    for number, each in zip(tr.LATER, seconds, strict=False):
        peaks = metrics.Peaks(None, tensor_audit=audit)
        phases = {"play": each * 600, "train": each * 400}
        counts = metrics.Counts(games=2000)
        metrics.write_metrics(run, metrics.build_metrics(config, number, phases, counts, peaks))


def test_the_hours_count_the_slower_later_round_and_the_speed_stop_the_second_round(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    assert tr.LATER == (6, 7)
    later(root, tr.SHEET, (820, 850))
    later(root, tr.CONTROL, (700, 690))
    sizes = ("2304x40", "2304x5", "2304x3", "768x40")
    _, found = answer(root, capsys, *(word for size in sizes for word in ("--size", size)))
    runs = found["runs"]
    assert [runs[key]["later_seconds"] for key in tr.RUNS] == [850, 700, None, None]
    assert [runs[key]["seconds"] for key in tr.RUNS] == [1000, 800, 400, 333]
    # For each of two seeds five rounds of 1,800 s and 35 of 1,550 s, then the 10 hours on top.
    # The small runs have no later rounds, so that size keeps the time of the second one.
    assert [one["hours"] for one in found["sizes"]] == [45.1, 15.0, 13.0, 26.3]


def test_a_trial_that_is_too_slow_by_its_second_round_can_be_a_go_by_its_later_ones(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    one(root, "plain-sheet", 9000, 2304, STEADY)  # a run beside the trial's four counts for nothing
    code, found = answer(root, capsys, "--money", "23")
    assert (code, found["sizes"][0]["verdict"], found["sizes"][0]["cost"]) == (1, "stop", 25.0)
    later(root, tr.SHEET, (850, 850))
    later(root, tr.CONTROL, (700, 700))
    code, found = answer(root, capsys, "--money", "23")
    assert (code, found["sizes"][0]["verdict"], found["sizes"][0]["cost"]) == (0, "go", 22.57)
    assert set(found["runs"]) == set(tr.RUNS)


@pytest.mark.parametrize(("seconds", "mode"), [((), ""), ((820,), "sampled"), ((820, 850), "full")])
def test_without_two_later_rounds_the_hours_are_those_of_the_second_round(
    root: Path, capsys: pytest.CaptureFixture[str], seconds: tuple[int, ...], mode: str
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    later(root, tr.SHEET, seconds, mode)
    _, found = answer(root, capsys)
    assert found["runs"][tr.SHEET]["later_seconds"] is None
    assert [one["hours"] for one in found["sizes"]] == [50.0]


def test_no_trial_is_judged_without_the_limits(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    (root / run_budget.BUDGET).unlink()
    assert tr.main(["result", "--money", "1000"], root=root) == 1
    assert f"refused: {run_budget.BUDGET} is not here" in capsys.readouterr().err


def test_the_large_size_comes_first(root: Path) -> None:
    with pytest.raises(tr.Refused, match="the larger size, then the smaller"):
        tr.prepare(root, (768, 768), 2, learning_rate="steady", fetch=fetch, run=fill)


def test_another_size_can_be_asked_for(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    _, found = answer(root, capsys, "--size", "2304x20")
    assert [(one["size"], one["cost"]) for one in found["sizes"]] == [("2304x20", 15.0)]


@pytest.mark.parametrize(
    "words",
    [["--price", "0"], ["--price", "-1"], ["--price", "inf"], ["--price", "nan"]]
    + [
        ["--price", "1", "--size", text]
        for text in ("768", "0x40", "768x0", "768x-1", "ax1", "1x2x3")
    ],
)
def test_a_wrong_price_or_size_is_refused(words: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        tr.main(["result", *words])
    assert caught.value.code == 2


def test_a_trial_names_its_learning_rate() -> None:
    with pytest.raises(SystemExit) as caught:
        tr.main(["prepare"])
    assert caught.value.code == 2


@pytest.mark.parametrize("words", [["--games", "0"], ["--hours", "0"], ["--hours", "-1"]])
def test_a_trial_has_games_and_hours(words: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        tr.main(["prepare", "--learning-rate", "steady", *words])
    assert caught.value.code == 2


@pytest.mark.parametrize("key", tr.RUNS)
def test_start_gives_the_prepared_files_and_the_fixed_settings(
    root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    prepared(root)
    monkeypatch.chdir(tmp_path)
    given: list[list[str]] = []

    def main(words: list[str], *, root: Path) -> int:
        given.append(words)
        return 7

    monkeypatch.setattr(start_run, "main", main)
    assert tr.main(["start", key], root=root) == 7
    (words,) = given
    settings = start_settings.words(settled(root))
    assert words[-len(settings) - 1 :] == ["--profile", *settings]
    assert "--learner-micro-batch" not in words  # parts of 256 without shared parts do not fit
    fixed = words[: -len(settings) - 1]
    options = dict(zip(fixed[::2], fixed[1::2], strict=True)) | {settings[0]: settings[1]}
    assert options["--generations"] == "2"
    assert (ROOT / "config/native-play" / f"{options['--native-play']}.json").is_file()
    assert (root / options["--config"]).is_file()
    assert (root / options["--limits"]).is_file()
    assert root / options["--run-dir"] == root / ".tmp/runs" / key


def test_a_trial_keeps_the_settings_it_was_prepared_with(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    other = {"--native-play": "colab-l4-v3", "--learner-micro-batch": "64"}
    file = root / "other.json"
    file.write_text(json.dumps({"format": start_settings.FORMAT, start_settings.FIELD: other}))
    paths = tr.prepare(
        root, (2304, 768), 2, learning_rate="steady", settings=file, fetch=fetch, run=fill
    )
    assert len(paths) == 4
    given: list[list[str]] = []
    monkeypatch.setattr(start_run, "main", lambda words, **_: given.append(words))
    monkeypatch.chdir(root)
    tr.main(["start", tr.SHEET], root=root)
    assert given[0][-4:] == ["--native-play", "colab-l4-v3", "--learner-micro-batch", "64"]
    (root / tr.FILES / tr.SETTINGS).unlink()
    for words in (["start", tr.SHEET], ["result"]):
        assert tr.main(words, root=root) == 1
        assert "prepare" in capsys.readouterr().err
    assert len(given) == 1


def test_times_of_other_settings_are_not_given_out_as_those_of_the_prepared_ones(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(start_run, "main", lambda *_, **__: 0)
    monkeypatch.chdir(root)
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 1000)
    assert answer(root, capsys, "--money", "99")[0] == 0
    # Prepared again with others: neither the old times count nor does a played run go on with them.
    other = {start_settings.FIELD: {"--native-play": "colab-l4-v3"}}
    (root / tr.FILES / tr.SETTINGS).write_text(json.dumps(other))
    for words in (["result"], ["start", tr.SHEET]):
        (root / ".tmp/runs" / tr.SHEET / "generations/g000001").mkdir(parents=True, exist_ok=True)
        assert tr.main(words, root=root) == 1
        said = capsys.readouterr().err
        assert f"{tr.SHEET} was played with other settings" in said
        assert f"move .tmp/runs/{tr.SHEET}* away" in said
    # Also in its first generation: the start after a stop must not give its times to the new ones.
    (root / ".tmp/runs" / tr.SHEET / "generations/g000001").rmdir()
    assert tr.main(["start", tr.SHEET], root=root) == 1
    assert json.loads(tr.started_file(root, tr.SHEET).read_text()) != other[start_settings.FIELD]
    # Moved away, it starts with the new ones, and they are written down.
    (root / ".tmp/runs" / tr.SHEET).rename(root / "away")
    assert tr.main(["start", tr.SHEET], root=root) == 0
    assert json.loads(tr.started_file(root, tr.SHEET).read_text()) == other[start_settings.FIELD]
    (root / "away").rename(root / ".tmp/runs" / tr.SHEET)
    tr.started_file(root, tr.SHEET).unlink()
    assert tr.main(["result"], root=root) == 1
    assert "was played with other settings" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("needs", "others", "fits", "code", "said"),
    [
        (7427, 8017, True, 0, "4848 MiB are left"),
        (7427, 13_089, True, 1, "2047 MiB are left"),
        (7427, 13_088, True, 0, "2048 MiB are left"),
        (7427, 8017, False, 1, "did not fit"),
    ],
)
def test_the_memory_is_measured_with_the_trials_own_start(  # noqa: PLR0913, PLR0917
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    needs: int,
    others: int,
    fits: bool,
    code: int,
    said: str,
) -> None:
    prepared(root)
    monkeypatch.chdir(root)
    key = f"{tr.SHEET}-small"
    old = root / tr.FILES / "memory-check/generations"
    old.mkdir(parents=True)
    ran: list[tuple[list[str], Any]] = []

    def main(words: list[str], *, root: Path, start: Callable[..., int]) -> int:
        named = dict(zip(words[:8:2], words[1:8:2], strict=True))
        assert named["--config"] == f"{tr.FILES}/{key}.json"
        return start(["/gpu/python", *start_run.WATCHDOG, *words, "--keep-records"], {"A": "b"})

    def run(argv: list[str], **more: Any) -> Any:
        assert not old.exists()  # a run of before would train nothing
        ran.append((argv, more))
        size = {"allocated_mib": needs, "others_mib": others, "total_mib": 22_563}
        sizes = [{"micro_batch": 128, "fits": True}, {"micro_batch": 256, "fits": fits} | size]
        Path(argv[2]).write_text(json.dumps(sizes))
        return type("Done", (), {"returncode": 0})

    monkeypatch.setattr(start_run, "main", main)
    monkeypatch.setattr("scripts.trial.subprocess.run", run)
    assert tr.main(["memory"], root=root) == code
    assert said in "".join(capsys.readouterr())
    ((argv, more),) = ran
    assert argv[:2] == ["/gpu/python", "scripts/learner_memory_check.py"]
    assert argv[3] == "run"
    assert "--limits" not in argv  # the watchdog's; the loop would refuse it
    assert not set(start_run.WATCHDOG) & set(argv)
    options = dict(zip(argv[4:10:2], argv[5:10:2], strict=True))
    assert options["--run-dir"] == f"{tr.FILES}/memory-check"
    assert options["--generations"] == "1"
    assert argv[-1] == "--keep-records"
    assert (more["env"], more["cwd"]) == ({"A": "b"}, root)


def test_a_memory_check_that_does_not_end_is_no_answer(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepared(root)
    monkeypatch.chdir(root)
    (root / tr.FILES / "memory.json").write_text('[{"micro_batch": 256}]')  # of before
    for code in (2, 1, 0):
        monkeypatch.setattr(start_run, "main", lambda *_, code=code, **__: code)
        assert tr.main(["memory"], root=root) == 1
        assert "the memory check did not end" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("settings", "size"),
    [
        ({"--learner-profile": "config/learner/colab-l4-shared-v1.json"}, 256),
        ({"--learner-micro-batch": "64"}, 64),
        ({}, 256),
    ],
)
def test_the_memory_check_reads_the_part_the_runs_train_in(
    settings: dict[str, Any], size: int
) -> None:
    assert tr.part_size(ROOT, settings) == size


def test_a_part_size_the_memory_check_does_not_measure_is_refused_before_it_plays(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prepared(root)
    monkeypatch.chdir(root)
    other = {start_settings.FIELD: {"--native-play": "x", "--learner-micro-batch": "32"}}
    (root / tr.FILES / tr.SETTINGS).write_text(json.dumps(other))
    monkeypatch.setattr(start_run, "main", lambda *_, **__: pytest.fail("it played"))
    assert tr.main(["memory"], root=root) == 1
    assert "parts of 64, 128 or 256" in capsys.readouterr().err


def test_the_trials_page_leaves_only_the_rate_and_the_address_open() -> None:
    page = (ROOT / "docs/rented-run.md").read_text()
    trial = page.split("## The trial\n", 1)[1].split("\n## 1. ", 1)[0]
    assert set(re.findall(r"<[A-Za-z]+>", trial)) == {"<NAME>", "<address>"}


def test_the_dataset_is_the_public_synthetic_one() -> None:
    template = json.loads((ROOT / tr.TEMPLATE).read_text())
    assert template["team_dataset"]["dataset_hash"] == native_profile.DATASET_HASH


@pytest.mark.parametrize("key", [tr.SHEET, tr.CONTROL])
def test_the_loop_takes_the_probe_ledger_a_trial_config_names(root: Path, key: str) -> None:
    raw = prepared(root)[key]
    commit = ledger_form()[1]["showdown_commit"]
    backend_ledger.check_probe_ledger(SimpleNamespace(raw=raw), commit)
    probe = raw["generation"]["backends"][1]
    assert probe["kind"] == "probe-native"
    probe["admission_hash"] = "0" * 64
    with pytest.raises(LoopError, match="probe ledger"):
        backend_ledger.check_probe_ledger(SimpleNamespace(raw=raw), commit)
