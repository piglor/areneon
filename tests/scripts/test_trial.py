"""scripts/trial.py: the two short runs' files, and what their speed says about the cost."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop.run_limits import read_limits

from scripts import learning_rate_pilot, native_profile, run_host, start_run
from scripts import trial as tr

ROOT = Path(__file__).resolve().parents[2]
NAMES = (run_host.ROOT / "tests/native_ledger_names.py").read_text()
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
    return tmp_path


def fill(argv: Sequence[str], **_: object) -> str:
    """The script that fills in the source hashes, without the engine."""
    assert argv[0] == "/n/node"
    return Path(argv[-1]).read_text().replace(tr.PLACEHOLDER, "a" * 64)


def fetch(dest: Path, _repo: str) -> Path:
    dest.mkdir(parents=True)
    return dest / "train-md-v1"


def prepared(root: Path, *, rows: bool = True) -> dict[str, dict[str, Any]]:
    paths = tr.prepare(root, 2304, 1, learning_rate="rising", rows=rows, fetch=fetch, run=fill)
    return {path.stem: json.loads(path.read_text()) for path in paths}


def test_both_runs_learn_at_the_rate_that_won_the_pilot(root: Path) -> None:
    for config in prepared(root).values():
        assert config["ppo"]["learning_rate_schedule"]["final_micro"] == 150


def test_both_runs_are_whole_configs_that_differ_only_in_the_sheets(root: Path) -> None:
    configs = prepared(root)
    sheet, control = configs[tr.SHEET], configs[tr.CONTROL]
    for config in configs.values():
        read_run_config(config)
        generation = config["generation"]
        assert generation["games"] == 1536
        assert config["model"]["encoder"]["max_moves"] == 9
        assert [b["games"] for b in generation["baseline_games"]] == [384, 384]
        assert config["team_dataset"]["path"] == ".tmp/trial/train-md-v1"
        assert tr.PLACEHOLDER not in json.dumps(config)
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
    assert (limits.run_key, limits.max_hours, limits.max_generations) == (tr.SHEET, 1, 2)
    assert limits.max_unpushed_generations > limits.max_generations
    assert limits.plateau_every > limits.max_generations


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
    assert tr.main(["prepare", "--games", "2304", "--learning-rate", "steady"], root=root) == 1
    assert "set up without the native engine" in capsys.readouterr().err


def test_prepare_prints_the_configs(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stand_in(prepare: Callable[..., list[Path]] = tr.prepare, **more: Any) -> Any:
        return lambda *args, **options: prepare(*args, **options, **more)

    monkeypatch.setattr(tr, "prepare", stand_in(fetch=fetch, run=fill))
    assert tr.main(["prepare", "--games", "2304", "--learning-rate", "steady"], root=root) == 0
    assert capsys.readouterr().out.split() == [
        ".tmp/trial/trial-sheet.json",
        ".tmp/trial/trial-control.json",
    ]


def timed(root: Path, key: str, seconds: int, rate: dict[str, Any] = STEADY) -> None:
    phases = {"play": seconds * 600, "train": seconds * 400}
    plan = {"games": 1536, "baseline_games": [{"games": 384}, {"games": 384}]}
    for name, value in (
        ("metrics/g000002.json", {"phase_ms": phases, "counts": {"games": 2000}}),
        ("native/g000002.json", {"routed_games": 3}),
        ("run-config.json", {"generation": plan, "ppo": {"gamma": 1} | rate}),
    ):
        path = root / ".tmp/runs" / key / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))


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
    code, found = answer(root, capsys)
    # 40 of each kind: 40 x 1,800 s is 20 hours, and 10 on top; a second seed is 20 more.
    names = ("size", "estimated", "hours_of_the_runs", "cost", "second_seed_adds")
    assert (code, "money" in found) == (0, False)
    assert found["sizes"] == [
        dict(zip(names, row, strict=True))
        for row in (
            ("768x40", True, 6.7, 8.33, 3.33),
            ("2304x40", False, 20.0, 15.0, 10.0),
            ("768x120", True, 20.0, 15.0, 10.0),
        )
    ]
    assert found["learning_rate"] == "steady"
    assert found["runs"][tr.SHEET]["phase_seconds"] == {"play": 600, "train": 400}
    assert found["runs"][tr.SHEET]["routed_games"] == 3


@pytest.mark.parametrize(
    ("money", "code", "verdicts", "with_two"),
    [
        ("25", 0, ["go", "go", "go"], ["go", "go", "go"]),
        ("24.99", 0, ["go", "go", "go"], ["go", "stop", "stop"]),
        ("14.99", 0, ["go", "stop", "stop"], ["go", "stop", "stop"]),
        ("8", 1, ["stop"] * 3, ["stop"] * 3),
    ],
)
def test_a_limit_is_compared_with_every_size(  # noqa: PLR0913, PLR0917
    root: Path, capsys: pytest.CaptureFixture[str],
    money: str, code: int, verdicts: list[str], with_two: list[str],
) -> None:  # fmt: skip
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    got, found = answer(root, capsys, "--money", money)
    assert (got, [one["verdict"] for one in found["sizes"]]) == (code, verdicts)
    assert [one["verdict_with_two_seeds"] for one in found["sizes"]] == with_two


@pytest.mark.parametrize("other", [{"epochs": 2}, learning_rate_pilot.rate(ROOT, "rising")])
def test_a_trial_that_mixed_its_learning_rates_or_ran_at_no_known_one_has_no_result(
    root: Path, capsys: pytest.CaptureFixture[str], other: dict[str, Any]
) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800, rate=other)
    assert tr.main(["result"], root=root) == 1
    assert "did not learn at one of the pilot's" in capsys.readouterr().err


def test_another_size_can_be_asked_for(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    timed(root, tr.SHEET, 1000)
    timed(root, tr.CONTROL, 800)
    _, found = answer(root, capsys, "--size", "2304x20")
    assert [(one["size"], one["cost"]) for one in found["sizes"]] == [("2304x20", 10.0)]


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


@pytest.mark.parametrize("key", [tr.SHEET, tr.CONTROL])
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
    options = dict(zip(words[:-1:2], words[1::2], strict=True))
    assert words[-1] == "--profile"
    assert (options["--generations"], options["--learner-micro-batch"]) == ("2", "256")
    assert (ROOT / "config/native-play" / f"{options['--native-play']}.json").is_file()
    assert (root / options["--config"]).is_file()
    assert (root / options["--limits"]).is_file()
    assert root / options["--run-dir"] == root / ".tmp/runs" / key


def test_the_trials_page_leaves_only_the_rate_and_the_address_open() -> None:
    page = (ROOT / "docs/rented-run.md").read_text()
    trial = page.split("## The trial\n", 1)[1].split("\n## 1. ", 1)[0]
    assert set(re.findall(r"<[A-Za-z]+>", trial)) == {"<NAME>", "<address>"}


def test_the_dataset_is_the_public_synthetic_one() -> None:
    template = json.loads((ROOT / tr.TEMPLATE).read_text())
    assert template["team_dataset"]["dataset_hash"] == native_profile.DATASET_HASH
