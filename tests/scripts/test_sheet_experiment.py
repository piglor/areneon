"""scripts/sheet_experiment.py: four configs that differ only in what the experiment asks about."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout, run_limits
from areneon_ml.model.encoder import ENCODER_FORMAT

from scripts import native_profile, run_host, start_run, trial
from scripts import sheet_experiment as se
from tests.scripts.test_trial import ledger_form

ROOT = Path(__file__).resolve().parents[2]
CHOICE: dict[str, Any] = {"games": 768, "generations": 40, "seeds": (1, 11)}
WORDS = ["--games", "768", "--generations", "40", "--seeds", "1", "11"]
HEAD = "c" * 40


def ledger() -> str:
    return str(ledger_form()[1]["admission_hash"])


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with this one's records, at the declared versions."""
    (tmp_path / "config").symlink_to(ROOT / "config")
    monkeypatch.setattr(se, "versions", lambda *_: dict(se.VERSIONS))
    return tmp_path


def fill(argv: Sequence[str], **_: object) -> str:
    """The script that fills in the source hashes, without the engine."""
    return Path(argv[-1]).read_text().replace(trial.PLACEHOLDER, "a" * 64)


def written(root: Path, **change: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    out = root / se.FILES
    said = se.write(root, out, ledger=ledger()[:12], run=fill, **(CHOICE | change))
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
            "open_format": "gen9championsvgc2026regmdbo3",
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
        limits = root / f"limits-{key}.json"
        limits.write_text(json.dumps(trial.limits(key, 1) | {"max_generations": 40}))
        started = start_run.command(root, path, trial.NATIVE_PLAY, [])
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
        ({"generations": 10}, "above the 10"),
        ({"seeds": (1, 3)}, "3 apart"),
        ({"seeds": (4, 4)}, "3 apart"),
    ],
)
def test_a_choice_that_breaks_the_design_is_refused(
    root: Path, change: dict[str, Any], rule: str
) -> None:
    with pytest.raises(se.Refused, match=rule):
        written(root, **change)
    assert not (root / se.FILES).exists()


def test_nothing_is_written_over(root: Path) -> None:
    written(root)
    with pytest.raises(se.Refused, match="exists already"):
        written(root, games=2304)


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
    assert se.main(["--ledger", ledger()[:12], *WORDS], root=root) == 0
    assert len(json.loads(capsys.readouterr().out)["run_config_hashes"]) == 4
    monkeypatch.setattr(se, "versions", lambda *_: {"encoder_format": 1, "engine_data": 1})
    assert se.main(["--ledger", ledger()[:12], *WORDS, "--out", "other"], root=root) == 1
    assert "refused: the experiment is declared with" in capsys.readouterr().err


@pytest.mark.parametrize("left_out", ["--games", "--generations", "--seeds", "--ledger"])
def test_what_is_open_has_no_default(left_out: str) -> None:
    words = ["--ledger", "0" * 12, *WORDS]
    at = words.index(left_out)
    del words[at : at + (3 if left_out == "--seeds" else 2)]
    with pytest.raises(SystemExit) as caught:
        se.main(words)
    assert caught.value.code == 2
