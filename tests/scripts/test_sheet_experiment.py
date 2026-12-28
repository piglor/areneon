"""scripts/sheet_experiment.py: four configs that differ only in what the experiment asks about."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.inspector.checkpoint_health import Thresholds
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout, run_limits
from areneon_ml.model.encoder import ENCODER_FORMAT
from areneon_ml.regulation import ACTIVE_OPEN_FORMAT

from scripts import (
    learning_rate_pilot,
    native_profile,
    run_budget,
    run_host,
    start_run,
    start_settings,
    trial,
)
from scripts import sheet_experiment as se
from tests.ml.inspector.test_collapse_check import committed, output
from tests.scripts.test_run_budget import LIMITS
from tests.scripts.test_trial import ledger_form

ROOT = Path(__file__).resolve().parents[2]
CHOICE: dict[str, Any] = {
    "games": 768,
    "generations": 40,
    "seeds": (1, 11),
    "learning_rate": "rising",
}
WORDS = ["--games", "768", "--generations", "40", "--seeds", "1", "11", "--learning-rate", "rising"]
TIMED: dict[str, Any] = {
    "learning_rate": "rising",
    "price": 0.5,
    "hours_on_top": 12,
    "machine": {"id": 7, "hours": 3.5, "price": 0.5},
    "start_settings": start_settings.on_record(ROOT, start_settings.L4),
    "runs": {
        "trial-sheet": {"seconds": 780, "games": 2304},
        "trial-control": {"seconds": 520, "games": 2304},
        "trial-sheet-small": {"seconds": 300, "games": 768},
        "trial-control-small": {"seconds": 200, "games": 768},
    },
}
HEAD = "c" * 40


def ledger() -> str:
    return str(ledger_form()[1]["admission_hash"])


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with this one's records, at the declared versions."""
    (tmp_path / "config").symlink_to(ROOT / "config")
    monkeypatch.setattr(se, "versions", lambda *_: dict(se.VERSIONS))
    (tmp_path / "result.json").write_text(json.dumps(TIMED))
    limits = tmp_path / run_budget.BUDGET
    limits.parent.mkdir(parents=True)
    limits.write_text(json.dumps(LIMITS))
    return tmp_path


def fill(argv: Sequence[str], **_: object) -> str:
    """The script that fills in the source hashes, without the engine."""
    return Path(argv[-1]).read_text().replace(trial.PLACEHOLDER, "a" * 64)


def written(root: Path, **change: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    out = root / se.FILES
    given: dict[str, Any] = {"trial_result": root / "result.json", "run": fill} | CHOICE | change
    said = se.write(root, out, ledger=ledger()[:12], **given)
    assert json.loads((out / se.DECLARATION).read_text()) == said
    configs = {
        key: json.loads((out / f"{key}.json").read_text()) for key in said["run_config_hashes"]
    }
    return configs, said


def test_the_arms_of_one_seed_differ_only_in_the_sheets(root: Path) -> None:
    configs, _ = written(root)
    for seed in se.SEEDS:
        sheet, control = (configs[se.run_key(arm, seed)] for arm in se.ARMS)
        assert sheet.pop("sheet_regimes") == {
            "open_format": ACTIVE_OPEN_FORMAT,
            "closed_share_ppm": 500_000,
            "open_only_generations": 10,
            "closed_sheet_source": "belief",
        }
        options = [c["model"]["encoder"]["options"] for c in (sheet, control)]
        assert options[0].pop("opponent_sheet")["feature_set"] == "opponent-sheet/1"
        rows = [o.pop("candidate_features")["feature_set"] for o in options]
        assert rows == ["probe-damage-sheet/1", "probe-damage/4"]
        for arm, config in zip(se.ARMS, (sheet, control), strict=True):
            key = f"sheet-experiment-{arm}-{seed}"
            assert config["seeds"].pop("run_key") == key
            assert config["team_dataset"].pop("path") == f".tmp/inputs/{key}/dataset"
        assert sheet == control


def test_the_runs_of_one_arm_differ_only_in_their_seeds(root: Path) -> None:
    configs, _ = written(root)
    for arm in se.ARMS:
        first, second = (configs[se.run_key(arm, seed)] for seed in se.SEEDS)
        seeds = [c.pop("seeds") for c in (first, second)]
        assert [[s[name] for name in se.SEEDED] for s in seeds] == [[1, 2, 3], [11, 12, 13]]
        for config in (first, second):
            del config["team_dataset"]["path"]
        assert first == second


def test_every_run_starts_from_nothing_on_synthetic_teams_with_the_fixed_inputs(root: Path) -> None:
    configs, said = written(root)
    assert len(configs) == 4
    for key, config in configs.items():
        assert config["experiment_arm"] is True
        assert read_run_config(config).hash == said["run_config_hashes"][key]
        assert "warm_start" not in config
        assert config["model"]["encoder"]["max_moves"] == 9
        options = config["model"]["encoder"]["options"]
        assert all(options[o] for o in ("candidate_matchup", "recent_history", "history_facts"))
        generation = config["generation"]
        assert generation["games"] + sum(b["games"] for b in generation["baseline_games"]) == 768
        assert [b["kind"] for b in generation["backends"]] == ["battle-native", "probe-native"]
        assert len({b["backend_commit"] for b in generation["backends"]}) == 1
        assert generation["backends"][0]["admission_hash"] == ledger()
    teams = json.loads((ROOT / se.TEAMS).read_text())
    assert said["training_dataset_hash"] == teams["training"]["dataset_hash"]
    assert [(m["sheet"][-1], m["control"][-1], m["dataset_hash"]) for m in said["matches"]] == [
        (seed, seed, one["dataset_hash"]) for seed, one in zip("ab", teams["sets"], strict=True)
    ]


def test_the_later_rounds_of_the_trial_count_for_the_hours_and_not_for_the_speed_stop(
    root: Path,
) -> None:
    _, before = written(root, games=2304)
    (root / se.FILES).rename(root / "before")
    runs = {key: dict(run) for key, run in TIMED["runs"].items()}
    runs[trial.SHEET]["later_seconds"], runs[trial.CONTROL]["later_seconds"] = 680, 420
    (root / "result.json").write_text(json.dumps(TIMED | {"runs": runs}))
    _, after = written(root, games=2304)
    key = "sheet-experiment-sheet-a"
    assert after["limits"] == before["limits"]
    assert after["limits"][key]["calibration_seconds"] == 780
    assert after["max_hours"] == before["max_hours"]
    # Of each of the two seeds 35 rounds, 200 s shorter in the two runs together.
    saved = before["budget"]["expected_hours"] - after["budget"]["expected_hours"]
    assert saved == pytest.approx(2 * 35 * 200 / 3600, abs=0.11)


def test_one_seed_gives_the_two_runs_of_that_seed(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    both, _ = written(root)
    (root / se.FILES).rename(root / "both")
    configs, said = written(root, seeds=(1,))
    keys = ["sheet-experiment-sheet-a", "sheet-experiment-control-a"]
    assert configs == {key: both[key] for key in keys}
    assert (said["seeds"], len(said["matches"]), list(said["max_hours"])) == ({"a": 1}, 1, keys)
    names = {path.name for path in (root / se.FILES).iterdir()}
    assert names == {se.DECLARATION} | {f"{p}{key}.json" for key in keys for p in ("", "limits-")}
    for key in keys:
        played(root, key, 40)
    assert se.main(["report"], root=root) == 0
    assert "every match may be played" in capsys.readouterr().out


def test_the_collapse_rule_is_the_pilots_and_stands_in_the_declaration(root: Path) -> None:
    configs, said = written(root)
    rule = said["collapse_rule"]
    pilot = json.loads((ROOT / learning_rate_pilot.DECLARATION).read_text())["stops"]
    assert (rule["status"], rule["source"]) == (start_run.DECIDED, learning_rate_pilot.DECLARATION)
    assert (rule["alarms_in_a_row"], rule["last_generation"]) == (pilot["alarms_in_a_row"], 40)
    assert rule["thresholds"] == asdict(Thresholds())
    for key in configs:
        found = json.loads((root / se.FILES / f"limits-{key}.json").read_text())
        assert found["collapse_generations"] == list(range(1, 41))
        assert found["collapse_alarms_in_a_row"] == pilot["alarms_in_a_row"]
        assert (found["clip_ppm"], found["kl_ppm"]) == (pilot["clip_ppm"], pilot["kl_ppm"])


def test_the_settings_of_the_trial_are_declared_for_every_run(root: Path) -> None:
    _, declaration = written(root)
    assert declaration["start_settings"] == TIMED["start_settings"]
    for key in declaration["run_config_hashes"]:
        file = root / se.FILES / f"limits-{key}.json"
        assert declaration["limits"][key] == json.loads(file.read_text())
        assert start_settings.of_run(root, key, experiment=True) == TIMED["start_settings"]


@pytest.mark.parametrize("settings", [None, {}, {"--native-play": "x", "--generations": "9"}])
def test_a_trial_result_without_sound_start_settings_is_refused(
    root: Path, settings: object
) -> None:
    (root / "result.json").write_text(json.dumps(TIMED | {"start_settings": settings}))
    with pytest.raises(se.Refused, match="--trial-result"):
        written(root)
    assert not (root / se.FILES).exists()


def test_a_run_starts_only_as_declared_and_under_a_decided_rule(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs, _ = written(root)
    for config in configs.values():
        start_run.check_experiment(root, config)
        other = config | {"ppo": config["ppo"] | {"epochs": 3}}
        with pytest.raises(start_run.Refused, match="not the one the declaration records"):
            start_run.check_experiment(root, other)
    for free in (*trial.RUNS, "rehearsal"):
        start_run.check_experiment(root, {"seeds": {"run_key": free}})
    with pytest.raises(start_run.Refused, match="without this run"):
        start_run.check_experiment(root, {"seeds": {"run_key": "again-control-a"}})
    (root / se.FILES).rename(root / "elsewhere")
    with pytest.raises(start_run.Refused, match="needs its declaration"):
        start_run.check_experiment(root, configs["sheet-experiment-control-a"])
    monkeypatch.setitem(se.COLLAPSE_RULE, "status", "provisional")
    for config in written(root)[0].values():
        with pytest.raises(start_run.Refused, match="collapse rule is provisional"):
            start_run.check_experiment(root, config)


def test_the_start_check_accepts_every_run(root: Path) -> None:
    configs, _ = written(root)
    form, header = ledger_form()
    probe = run_host.check_probe_ledger(ROOT, form, header).relative_to(ROOT)
    native = {
        "ledger_hash": header["admission_hash"],
        "files": {str(probe): layout.sha256_file(ROOT / probe)},
    }
    installed = root / run_limits.INSTALLED
    installed.parent.mkdir(parents=True)
    installed.write_text(json.dumps({"commit": HEAD, "node_bin": "/n", "native": native}))
    for key, config in configs.items():
        dataset = root / config["team_dataset"]["path"]
        dataset.mkdir(parents=True)
        (dataset / "manifest.json").write_text('{"data_class": "synthetic"}')
        path = root / se.FILES / f"{key}.json"
        limits = root / se.FILES / f"limits-{key}.json"
        settings = start_settings.of_run(root, key, experiment=True)
        assert settings is not None
        play, rest = start_settings.fill(settings, None, [])
        started = start_run.command(root, path, play, rest)
        run_limits.preflight(
            run_limits.Start(
                limits=run_limits.read_limits(limits),
                config=path,
                generations=40,
                argv=started.argv,
                environ={},
                repo=root,
                head=HEAD,
                dirty=False,
                stopped=False,
            )
        )


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"generations": 120}, "need --judged-generation and --open-only"),
        ({"generations": 120, "judged": 40}, "need --judged-generation and --open-only"),
        ({"generations": 120, "judged": 121, "open_only": 30}, "no later than"),
        ({"generations": 120, "judged": 30, "open_only": 30}, "is below"),
        ({"judged": 30}, "are declared"),
        ({"open_only": 0}, "are declared"),
        ({"seeds": (1, 3)}, "3 apart"),
        ({"seeds": (4, 4)}, "3 apart"),
        ({"seeds": (1, 11, 21)}, "one seed or two"),
        ({"agreed": (45.0, "note")}, "is only for a cost above"),
        ({"learning_rate": "steady"}, "a trial at the learning rate rising"),
    ],
)
def test_a_choice_that_breaks_the_design_is_refused(
    root: Path, change: dict[str, Any], rule: str
) -> None:
    with pytest.raises(se.Refused, match=rule):
        written(root, **change)
    assert not (root / se.FILES).exists()


def test_another_length_is_judged_and_opened_as_it_was_given(root: Path) -> None:
    configs, said = written(root, generations=120, judged=120, open_only=30)
    assert (said["judged_generation"], said["open_only_generations"]) == (120, 30)
    assert {m["generation"] for m in said["matches"]} == {120}
    assert configs["sheet-experiment-sheet-b"]["sheet_regimes"]["open_only_generations"] == 30


def test_the_limits_come_from_the_trials_times_and_treat_the_runs_alike(root: Path) -> None:
    _, said = written(root)
    found = {
        key: json.loads((root / se.FILES / f"limits-{key}.json").read_text())
        for key in said["run_config_hashes"]
    }
    # The trial's small size: 300 s and 200 s, times 40, times 1.25.
    timed = {
        key[17:]: (one.pop("calibration_seconds"), one.pop("max_hours"))
        for key, one in found.items()
    }
    assert timed == {
        "sheet-a": (300, 5),
        "sheet-b": (300, 5),
        "control-a": (200, 3),
        "control-b": (200, 3),
    }
    assert [one.pop("run_key") for one in found.values()] == list(found)
    first, *others = found.values()
    assert all(one == first for one in others)
    assert first["plateau_every"] > first["max_generations"] == 40
    assert said["predicted_seconds_per_generation"] == {"sheet": 300, "control": 200}
    assert "not a tested choice" in said["untested"]["note"]


@pytest.mark.parametrize(
    "timed",
    [
        {},
        {"runs": {}},
        {"runs": {k: {"seconds": 0, "games": 9} for k in trial.RUNS}},
    ],
)
def test_a_trial_result_without_times_is_refused(root: Path, timed: dict[str, Any]) -> None:
    (root / "result.json").write_text(json.dumps(timed))
    with pytest.raises(se.Refused, match="--trial-result"):
        written(root)


def test_a_trial_result_that_does_not_name_its_rate_is_refused(root: Path) -> None:
    (root / "result.json").write_text(json.dumps({"runs": TIMED["runs"]}))
    with pytest.raises(se.Refused, match="at the learning rate None"):
        written(root)


def played(root: Path, key: str, generation: int, *causes: str, accepted: bool = False) -> None:
    (root / f".tmp/runs/{key}/generations/g{generation:06d}").mkdir(parents=True)
    folder = root / f".tmp/runs/{key}.watch"
    folder.mkdir()
    for number, cause in enumerate(causes, 1):
        name = f"accepted-stop-{number}.json" if accepted else "stop.json"
        (folder / name).write_text(json.dumps({"cause": cause}))


@pytest.mark.parametrize(
    ("generation", "causes", "accepted", "code", "wanted"),
    [
        (40, (), False, 0, "every match may be played"),
        (39, (), False, 1, "holds so far"),
        (40, ("disk", "no_progress"), True, 0, "every match may be played"),
        (
            3,
            ("collapse",),
            False,
            1,
            "THE COMPARISON IS OVER: sheet-experiment-control-b (collapse)",
        ),
        (40, ("collapse",), True, 1, "OVER: sheet-experiment-control-b (collapse)"),
        (
            3,
            ("collapse_unchecked",),
            False,
            1,
            "NOT CHECKED: sheet-experiment-control-b (no output of the check).",
        ),
        (
            40,
            ("collapse_unchecked",),
            True,
            1,
            "NOT CHECKED: sheet-experiment-control-b (no output of the check).",
        ),
        (40, ("disk", "forfeits"), True, 1, "OVER: sheet-experiment-control-b (forfeits)"),
    ],
)
def test_the_report_says_whether_the_comparison_holds(  # noqa: PLR0913, PLR0917
    root: Path, capsys: pytest.CaptureFixture[str],
    generation: int, causes: tuple[str, ...], accepted: bool, code: int, wanted: str,
) -> None:  # fmt: skip
    keys = list(written(root)[1]["run_config_hashes"])
    for key in keys[:3]:
        played(root, key, 40)
    played(root, keys[3], generation, *causes, accepted=accepted)
    assert se.main(["report"], root=root) == code
    said = capsys.readouterr().out
    assert wanted in said.splitlines()[-1]
    assert all(cause in said for cause in causes)


def test_a_check_made_by_hand_lets_the_comparison_go_on(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = list(written(root)[1]["run_config_hashes"])
    for key in keys[1:]:
        played(root, key, 40)
    run = root / f".tmp/runs/{keys[0]}"
    run.parent.mkdir(parents=True, exist_ok=True)
    committed(root / "x", 40).rename(run)
    (run / layout.CONFIG).unlink()
    layout.write_json(run / layout.CONFIG, {"seeds": {"run_key": keys[0]}})
    folder = run.with_name(f"{keys[0]}.watch")
    folder.mkdir()
    record = {"cause": "collapse_unchecked", "generation": 40, "collapse_check": output(run, 40)}
    stop = folder / "accepted-stop-1.json"
    stop.write_text(json.dumps(record))
    assert se.main(["report"], root=root) == 0
    # The same after a collapse at the last generation, or without any output.
    record["collapse_check"] = output(run, 40, {40: ("battle", "value_sd")})
    for bad in (record, {k: v for k, v in record.items() if k != "collapse_check"}):
        stop.write_text(json.dumps(bad))
        assert se.main(["report"], root=root) == 1
        assert f"NOT CHECKED: {keys[0]} (" in capsys.readouterr().out.splitlines()[-1]
    # The output was lost on the way to this machine: made again beside the run, it counts.
    kept = folder / "collapse-check-g000040.json"
    kept.write_text(json.dumps(output(run, 40)))
    assert se.main(["report"], root=root) == 0
    kept.write_text(json.dumps(output(run, 40, {40: ("battle", "value_sd")})))
    assert se.main(["report"], root=root) == 1
    capsys.readouterr()
    # Not accepted: the report says what the check found.
    stop.rename(folder / "stop.json")
    for alarms, why in (
        ({40: ("battle", "value_sd")}, "collapse at the last"),
        ({}, "not accepted"),
    ):
        kept.write_text(json.dumps(output(run, 40, alarms)))
        assert se.main(["report"], root=root) == 1
        assert f"NOT CHECKED: {keys[0]} ({why}" in capsys.readouterr().out.replace(
            "the stop is ", ""
        )


def test_a_stop_accepted_on_another_machine_is_not_taken_for_a_harmless_one(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = list(written(root)[1]["run_config_hashes"])
    for key in keys:
        played(root, key, 40)
    stop = root / f".tmp/runs/{keys[2]}.watch/accepted-stop-1.json"
    stop.write_text('{"accepted": true}')
    assert se.main(["report"], root=root) == 1
    assert f"CAUSE NOT KNOWN: {keys[2]}." in capsys.readouterr().out.splitlines()[-1]


def test_every_cause_that_ends_the_comparison_is_one_the_watchdog_knows() -> None:
    loop = ROOT / "ml/areneon_ml/loop"
    known = "".join((loop / name).read_text() for name in ("watchdog.py", "health.py"))
    assert all(f'"{cause}"' in known for cause in (*se.UNSOUND, start_run.UNCHECKED))


def test_a_repeated_experiment_has_other_names_and_so_other_games(root: Path) -> None:
    configs, said = written(root, name="sheets-again")
    assert next(iter(configs)) == configs["sheets-again-sheet-a"]["seeds"]["run_key"]
    assert all(key.startswith("sheets-again-") for key in said["run_config_hashes"])
    assert said["matches"][1]["control"] == "sheets-again-control-b"


def test_nothing_is_written_over(root: Path) -> None:
    written(root)
    with pytest.raises(se.Refused, match="exists already"):
        written(root, games=2304)


def test_a_write_that_fails_leaves_nothing_and_can_be_repeated(root: Path) -> None:
    done: list[str] = []

    def fail(argv: Sequence[str], **_: object) -> str:
        done.append(argv[-1])
        if len(done) == 3:
            raise native_profile.Refused("no engine")
        return fill(argv)

    with pytest.raises(native_profile.Refused, match="no engine"):
        written(root, run=fail)
    assert [path.name for path in (root / se.FILES).parent.iterdir()] == ["ops"]
    assert len(written(root)[0]) == 4
    names = {path.name for path in (root / se.FILES).parent.iterdir()}
    assert names == {"ops", Path(se.FILES).name}


def test_the_documented_command_is_one_the_parser_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    page = (ROOT / "docs/rented-run.md").read_text()
    found = re.findall(r"python -m scripts\.sheet_experiment (write(?:.*\\\n)*.*)", page)
    assert len(found) == 1
    text = found[0].replace("\\\n", " ").replace("<first 12 digits of the ledger's hash>", "0" * 12)
    values = {"<GAMES>": "2304", "<GENERATIONS>": "40", "<A>": "1", "<NAME>": "steady"}
    for blank, value in values.items():
        text = text.replace(blank, value)
    given: dict[str, Any] = {}
    monkeypatch.setattr(se, "write", lambda *_, **choice: given.update(choice) or {})
    assert se.main(shlex.split(text)) == 0
    named = ("games", "generations", "seeds", "learning_rate", "ledger")
    assert [given[name] for name in named] == [2304, 40, [1], "steady", "0" * 12]


def test_another_training_dataset_than_the_evaluation_teams_know_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(native_profile, "DATASET_HASH", "b" * 64)
    with pytest.raises(se.Refused, match="another training dataset"):
        written(root)


def test_the_checkouts_versions_are_read_from_its_code_and_its_table_record(tmp_path: Path) -> None:
    record = tmp_path / start_run.TABLES
    assert se.versions(tmp_path, "afmt") == {"encoder_format": ENCODER_FORMAT, "engine_data": 1}
    record.parent.mkdir(parents=True)
    record.write_text('{"versions": {"afmt": 2}}')
    assert se.versions(tmp_path, "afmt")["engine_data"] == 2


def test_the_command_prints_the_declaration_or_why_not(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        trial, "fill_sources", lambda _root, path, _node, _run: path.write_text(fill([str(path)]))
    )
    words = ["write", "--ledger", ledger()[:12], "--trial-result", str(root / "result.json")]
    assert se.main([*words, *WORDS], root=root) == 0
    assert len(json.loads(capsys.readouterr().out)["run_config_hashes"]) == 4
    monkeypatch.setattr(se, "versions", lambda *_: {"encoder_format": 1, "engine_data": 1})
    assert se.main([*words, *WORDS, "--out", "other"], root=root) == 1
    assert "refused: the experiment is declared with" in capsys.readouterr().err


@pytest.mark.parametrize(
    "left_out",
    ["--games", "--generations", "--seeds", "--ledger", "--trial-result", "--learning-rate"],
)
def test_what_is_open_has_no_default(left_out: str) -> None:
    words = ["write", "--ledger", "0" * 12, "--trial-result", "x", *WORDS]
    at = words.index(left_out)
    del words[at : at + (3 if left_out == "--seeds" else 2)]
    with pytest.raises(SystemExit) as caught:
        se.main(words)
    assert caught.value.code == 2


def test_the_runs_learn_at_the_rate_that_won_the_pilot(root: Path) -> None:
    configs, said = written(root)
    assert said["learning_rate"]["name"] == "rising"
    for config in configs.values():
        assert config["ppo"]["epochs"] == 2
        assert config["ppo"]["learning_rate_schedule"]["final_micro"] == 150
    with pytest.raises(se.Refused, match="learning rate is one of"):
        written(root, learning_rate="fast", name="again")


def test_one_run_goes_first_until_the_rate_is_at_its_height(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configs, said = written(root)
    first, alone = said["order"]["first"], said["order"]["alone_up_to"]
    assert (first, alone) == ("sheet-experiment-control-a", 12)
    assert "never its strength" in said["order"]["rule"]
    # The rate's last value is used from the update after `generations` on.
    assert configs[first]["ppo"]["learning_rate_schedule"]["generations"] + 1 < alone
    played(root, first, 11)
    assert se.main(["report"], root=root) == 1
    wait = f"Start no other run before {first} has reached generation 12."
    assert capsys.readouterr().out.splitlines()[-1] == wait
    played(root, "sheet-experiment-control-b", 0)
    (root / f".tmp/runs/{first}/generations/g000012").mkdir()
    assert se.main(["report"], root=root) == 1
    assert "holds so far" in capsys.readouterr().out.splitlines()[-1]


def priced(root: Path, price: float, **more: Any) -> None:
    (root / "result.json").write_text(json.dumps(TIMED | {"price": price} | more))


# Two seeds of 40 x 500 s are 11.1 hours, with 12 on top 23.1. The trial's 3.5 hours cost 1.75 USD.
@pytest.mark.parametrize(
    ("price", "agreed", "rule"),
    [
        (
            1.85,
            None,
            "44.51 USD: above the sum.*asked again.*--owner-agreed",
        ),  # 42.76 without the trial
        (2.2, None, "52.59 USD: above the sum.*asked again.*--owner-agreed"),
        (2.2, (52.0, "note 12"), "more than the owner agreed to"),
        (4.4, (200.0, "note 12"), "103.44 USD: over the budget"),
        (2.2, (53.0, " "), "where the owner's yes is written down"),
    ],
)
def test_a_result_above_the_owners_mark_needs_the_owners_recorded_yes(
    root: Path, price: float, agreed: tuple[float, str] | None, rule: str
) -> None:
    priced(root, price)
    with pytest.raises(se.Refused, match=rule):
        written(root, agreed=agreed)


def test_the_owners_yes_stands_in_the_declaration(root: Path) -> None:
    assert written(root)[1]["budget"]["owner_agreed"] is None
    (root / se.FILES).rename(root / "before")
    priced(root, 2.2)
    budget = written(root, agreed=(54.0, "note 12"))[1]["budget"]
    assert budget["owner_agreed"] == {"where": "note 12"}
    assert (budget["expected_usd"], budget["price"]) == (52.59, 2.2)
    # The limits themselves are not in it: a declaration is published.
    assert budget["limits_hash"] == run_budget.read_budget(root).hash
    assert not {"usd", "hours", "ask_above_usd"} & set(budget)
    assert budget["trial_machine"] == TIMED["machine"]


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"hours_on_top": 200}, "214.6 h.*over the hours of the budget"),
        ({"machine": None}, "does not say how long the trial's machine"),
        ({"machine": {"id": 7, "hours": 3.5}}, "is not what"),
        ({"price": None}, "is not what"),
        ({"hours_on_top": "x"}, "is not what"),
    ],
)
def test_a_result_over_the_hours_or_without_its_machine_is_refused(
    root: Path, change: dict[str, Any], rule: str
) -> None:
    (root / "result.json").write_text(json.dumps(TIMED | change))
    with pytest.raises(se.Refused, match=rule):
        written(root)


def test_the_hours_of_other_machines_are_written_down(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    written(root)
    assert se.main(["elsewhere", "--hours", "41.5"], root=root) == 0
    assert json.loads((root / run_budget.ELSEWHERE).read_text()) == {"hours": 41.5}
    assert "41.5 h" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        se.main(["elsewhere", "--hours", "-1"], root=root)


def test_every_generation_is_checked_also_in_a_shorter_run() -> None:
    assert se.limits("k", 1, 3, 2)["collapse_generations"] == [1, 2, 3]
    assert se.limits("k", 1, 1, 2)["collapse_generations"] == [1]


# ---- the arm the matches choose ----


def experiment_results(*lows: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A declaration and what `loop progress` printed of its matches, by their lower ends."""
    seeds = [f"x-{{}}-{seed}" for seed in se.SEEDS]
    matches = [
        {"sheet": name.format("sheet"), "control": name.format("control"), "generation": 40}
        for name in seeds
    ]
    results = [
        {
            "generations": [
                {
                    "generation": 40,
                    "head_to_head": {"run_id": one["control"], "generation": 40},
                    "matches": [
                        {"match_id": "run-sample"},
                        {
                            "match_id": "run-argmax",
                            "games": 1070,
                            "pairs": 535,
                            "forfeits": 21,
                            "interval_low_ppm": low,
                            "sheet": {"valid": True},
                        },
                    ],
                }
            ]
        }
        for one, low in zip(matches, lows, strict=True)
    ]
    return {"matches": matches}, results


@pytest.mark.parametrize(
    ("lows", "arm"),
    [
        ((500_001, 500_001), "sheet"),
        ((500_000, 900_000), "control"),
        ((900_000, 500_000), "control"),
    ],
)
def test_the_sheet_arm_is_chosen_only_above_one_half_in_both_matches(
    lows: tuple[int, int], arm: str
) -> None:
    declared, results = experiment_results(*lows)
    assert se.chosen_arm(declared, results) == arm
    assert se.chosen_arm(declared, results[::-1]) == arm


def test_a_result_that_does_not_count_chooses_nothing() -> None:
    declared, results = experiment_results(900_000, 900_000)
    wrongs: list[list[dict[str, Any]]] = [
        results[:1],
        [results[0], results[0]],
        [*results, results[0]],
        [{}, {}],
    ]
    for wrong in wrongs:
        with pytest.raises(se.Refused, match=r"one result of every|no result of a match"):
            se.chosen_arm(declared, wrong)
    with pytest.raises(se.Refused, match="no declaration"):
        se.chosen_arm({}, results)
    with pytest.raises(se.Refused, match="one result of every"):
        se.chosen_arm({"matches": []}, [])


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"games": 1000}, "1070 games"),
        ({"pairs": 500}, "535 team pairs"),
        ({"forfeits": 22}, "does not count"),
        ({"sheet": {"valid": False}}, "does not count"),
        ({"sheet": None}, "is not what"),
        ({"match_id": "run-sample"}, "is not what"),
    ],
)
def test_a_match_is_held_to_the_declared_rule(change: dict[str, Any], rule: str) -> None:
    declared, results = experiment_results(900_000, 900_000)
    results[1]["generations"][0]["matches"][1] |= change
    with pytest.raises(se.Refused, match=rule):
        se.chosen_arm(declared, results)


@pytest.mark.parametrize("which", ["generation", "head_to_head"])
def test_a_match_of_another_generation_is_refused(which: str) -> None:
    declared, results = experiment_results(900_000, 900_000)
    found = results[0]["generations"][0]
    (found if which == "generation" else found[which])["generation"] = 39
    with pytest.raises(se.Refused, match="another generation"):
        se.chosen_arm(declared, results)
