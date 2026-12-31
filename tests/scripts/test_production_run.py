"""scripts/production_run.py: a run starts only from a declaration without open values."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop.run_limits import read_limits
from areneon_ml.loop.start_point import _differences, _without_free
from areneon_ml.regulation import ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT

from scripts import learning_rate_pilot, native_profile, start_run, trial
from scripts import production_run as pr
from scripts import sheet_experiment as se
from tests.scripts.test_sheet_experiment import experiment_results
from tests.scripts.test_trial import ledger_form

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / pr.FOLDER / f"{ACTIVE_FORMAT}.v1.json"
#: The run that only makes a learned pair for the native engine's campaign.
PAIR_FILE = ROOT / pr.FOLDER / f"{ACTIVE_FORMAT}.check-pair.v1.json"
#: Made up for the tests: none of them is a choice for the real run.
CHOSEN: dict[str, Any] = {
    "arm": "sheet",
    "games": 768,
    "generations": 30,
    "closed_share_ppm": 500_000,
    "open_only_generations": 5,
    "seed": 71,
    "seconds_per_generation": 600,
    "experiment_arm": True,
    "start_settings": {"--native-play": "colab-l4-v4", "--parallel-checks": True},
    "strength_check": "off",
    "teams": "generated",
}
#: A strength check as a declaration may ask for it.
CHECK = {
    "every": 10,
    "games": 1000,
    "stop_below_ppm": 510_000,
    "in_a_row": 2,
    "teams": "config/evaluation/rate-pilot-teams.json",
}


def committed() -> dict[str, Any]:
    declared: dict[str, Any] = json.loads(FILE.read_text())
    return declared


def closed(**change: Any) -> dict[str, Any]:
    ledger = str(ledger_form()[1]["admission_hash"])[:12]
    return committed() | CHOSEN | {"ledger": ledger, "open": []} | change


def fill(argv: Sequence[str], **_: object) -> str:
    """The script that fills in the source hashes, without the engine."""
    return Path(argv[-1]).read_text().replace(trial.PLACEHOLDER, "a" * 64)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with this one's records and the declared versions."""
    (tmp_path / "config").symlink_to(ROOT / "config")
    found = {name: committed()[name] for name in ("encoder_format", "engine_data")}
    monkeypatch.setattr(se, "versions", lambda *_: found)
    return tmp_path


def written(root: Path, declared: object) -> tuple[dict[str, Any], Path]:
    file = root / "declaration.json"
    file.write_text(json.dumps(declared))
    path = pr.write(root, file, run=fill)
    return json.loads(path.read_text()), path


def with_open_ledger(root: Path) -> Path:
    """The declaration as it was while it waited for its ledger."""
    waits = {"name": "ledger", "waits_for": "engine check", "question": "Which one?"}
    file = root / "open.json"
    file.write_text(json.dumps(committed() | {"ledger": None, "open": [waits]}))
    return file


def test_the_committed_declaration_has_nothing_open_and_names_a_full_ledger() -> None:
    declared = committed()
    assert None not in declared.values()
    assert declared["open"] == []
    (form,) = (ROOT / "config/backends").glob(
        f"*.native-battle.routing.*-{declared['ledger']}.jsonl"
    )
    header = json.loads(form.read_text().splitlines()[0])["header"]
    assert header["tier"] == "full"
    assert header["admission_hash"].startswith(declared["ledger"])


def test_an_open_declaration_makes_no_config(root: Path) -> None:
    with pytest.raises(pr.Refused, match="still open: ledger"):
        pr.write(root, with_open_ledger(root), run=fill)
    assert not (root / pr.FILES).exists()


def test_the_run_is_a_million_games_and_may_be_built_on() -> None:
    declared = committed()
    assert declared["games"] * declared["generations"] == 1_002_240
    assert declared["experiment_arm"] is False


def test_what_was_filled_in_is_what_write_takes(root: Path) -> None:
    """Every committed value; only the real teams, which no checkout has, are left out."""
    declared = committed() | {"teams": "generated"}
    config, path = written(root, declared)
    options = config["model"]["encoder"]["options"]
    assert options["candidate_features"]["feature_set"] == "probe-damage/4"
    # no input for the opponent's sheet, and every game is a closed one
    assert "opponent_sheet" not in options
    assert "sheet_regimes" not in config
    limits = read_limits(path.with_name("limits-md-production-1.json"))
    assert (limits.plateau_every, limits.plateau_games, limits.max_generations) == (50, 1000, 435)
    # held against generation 2, so it is that generation's time and not a later, shorter one's
    assert (limits.calibration_generation, limits.calibration_seconds) == (2, 523)
    assert limits.max_hours == 79


def test_the_start_settings_are_the_newest_without_what_only_a_run_with_sheets_uses() -> None:
    """The round time was measured with older settings, which are slower: it is on the safe side."""
    file = FILE.parents[1] / "experiments/start-settings-l4-v6.json"
    settings = json.loads(file.read_text())["start_settings"]
    for name in ("--regimes-together", "--needed-trap-scenarios"):
        del settings[name]
    assert committed()["start_settings"] == settings


def test_what_is_decided_is_what_the_pilot_the_owner_and_e1_say() -> None:
    declared = committed()
    assert declared["learning_rate"] == "steady"
    assert declared["minibatch_size"] == 256
    assert declared["arm"] == "control"
    assert (declared["closed_share_ppm"], declared["open_only_generations"]) == (1_000_000, 0)
    assert declared["feature_sets"] == {arm: trial.ROWS[kind] for arm, kind in se.ARMS.items()}
    assert declared["template"] == trial.TEMPLATE
    # A disguised Pokemon that leaves unseen keeps what it did under the name it showed.
    teams = json.loads((ROOT / se.TEAMS).read_text())
    assert declared["excluded_abilities"] == teams["excluded_abilities"] == ["Illusion"]


@pytest.mark.parametrize("arm", ["sheet", "control"])
def test_a_closed_declaration_gives_e1s_config_under_its_own_name(root: Path, arm: str) -> None:
    config, path = written(root, closed(arm=arm))
    read_run_config(config)
    template = json.loads((ROOT / trial.TEMPLATE).read_text())
    template["ppo"] |= learning_rate_pilot.rate(ROOT, "steady")
    engines = trial.engines(ROOT, closed()["ledger"])
    same = se.run_config(template, arm, "a", 71, games=768, engines=engines, open_only=5)
    same["seeds"]["run_key"] = "md-production-1"
    same["team_dataset"]["path"] = ".tmp/inputs/md-production-1/dataset"
    assert config == json.loads(json.dumps(same).replace(trial.PLACEHOLDER, "a" * 64))
    assert config["ppo"]["learning_rate_micro"] == 30
    assert config["generation"]["excluded_abilities"] == ["Illusion"]
    assert ("sheet_regimes" in config) == (arm == "sheet")
    if arm == "sheet":
        assert config["sheet_regimes"]["open_format"] == ACTIVE_OPEN_FORMAT
    limits = read_limits(path.with_name("limits-md-production-1.json"))
    assert limits.collapse_generations == tuple(range(1, 31))
    assert limits.collapse_alarms_in_a_row == 2
    assert (limits.run_key, limits.max_generations) == ("md-production-1", 30)


def test_the_check_pairs_run_is_the_sheet_arm_with_fresh_networks_and_more_rounds(
    root: Path,
) -> None:
    declared = pr.read(PAIR_FILE)
    assert start_run.still_open(declared) == []
    assert (declared["arm"], declared["generations"], declared["seed"]) == ("sheet", 80, 61)
    assert (declared["closed_share_ppm"], declared["open_only_generations"]) == (500_000, 10)
    assert (declared["teams"], declared["strength_check"]) == ("generated", "off")
    same = [
        *("template", "learning_rate", "minibatch_size", "feature_sets"),
        *("excluded_abilities", "encoder_format", "engine_data", "games"),
    ]
    assert {name: declared[name] for name in same} == {name: committed()[name] for name in same}
    path = pr.write(root, PAIR_FILE, run=fill)
    config = json.loads(path.read_text())
    assert config["experiment_arm"] is True, "the ledger of today is a provisional one"
    assert config["generation"]["backends"][0]["tier"] == "provisional"
    assert "warm_start" not in config
    assert "public_teams" not in config
    assert "private_pool" not in config
    made = se.run_config(
        json.loads((root / declared["template"]).read_text()) | {"ppo": config["ppo"]},
        "sheet", "a", 61, games=2304, engines=trial.engines(root, declared["ledger"]), open_only=10,
    )  # fmt: skip
    key = declared["run_key"]
    made["seeds"]["run_key"], made["team_dataset"]["path"] = key, f".tmp/inputs/{key}/dataset"
    assert config == json.loads(json.dumps(made).replace(trial.PLACEHOLDER, "a" * 64))
    limits = json.loads((path.parent / f"limits-{key}.json").read_text())
    assert (limits["max_generations"], limits["collapse_generations"][-1]) == (80, 80)
    assert limits["plateau_every"] > limits["max_generations"]


def test_the_strength_check_is_in_the_limits_with_the_hash_of_its_teams(root: Path) -> None:
    config, path = written(root, closed(strength_check=CHECK))
    limits = read_limits(path.with_name("limits-md-production-1.json"))
    teams = json.loads((ROOT / str(CHECK["teams"])).read_text())["sets"][0]
    assert (limits.plateau_every, limits.plateau_games) == (10, 1000)
    assert (limits.plateau_score_ppm, limits.plateau_results) == (510_000, 2)
    assert limits.plateau_teams_hash == teams["dataset_hash"]
    # They are not the run's own.
    assert teams["dataset_hash"] != config["team_dataset"]["dataset_hash"]


def test_without_a_strength_check_no_match_is_ever_played(root: Path) -> None:
    _, path = written(root, closed())
    limits = read_limits(path.with_name("limits-md-production-1.json"))
    assert limits.plateau_every > limits.max_generations
    assert limits.plateau_teams_hash is None


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"every": 31}, "never be played"),
        ({"games": 999}, "even number"),
        ({"games": 1072}, "even number up to 1070"),
        ({"stop_below_ppm": 1_000_000}, "below 1000000"),
        ({"teams": "config/evaluation/none.json"}, "strength check's teams"),
        ({"teams": "config/evaluation/../x.json"}, "a file of config/evaluation/"),
        ({"teams": "config/evaluation/sheet-policy-teams.json"}, "has one set"),
    ],
)
def test_a_strength_check_that_could_not_be_played_is_refused(
    root: Path, change: dict[str, Any], rule: str
) -> None:
    with pytest.raises(pr.Refused, match=rule):
        written(root, closed(strength_check=CHECK | change))
    assert not (root / pr.FILES).exists()


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"excluded_abilities": []}, "other abilities"),
        ({"training": {"dataset_hash": "0" * 64}}, "another training dataset"),
    ],
)
def test_teams_that_do_not_fit_the_run_are_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], rule: str
) -> None:
    known = start_run.strength_teams(ROOT, {"strength_check": CHECK})
    monkeypatch.setattr(start_run, "strength_teams", lambda *_: known | change)
    with pytest.raises(pr.Refused, match=rule):
        written(root, closed(strength_check=CHECK))


# ---- real teams beside the generated ones ----

REAL: dict[str, Any] = {
    "format": "real-teams/1",
    "own": {"snapshot_hash": "a" * 64, "pool_commitment": "b" * 64, "training_teams": 40},
    "public": {"snapshot_hash": "c" * 64, "source_weights": [{"source_id": "a", "weight": 4}]},
}


def mixed(root: Path, named: object, **change: Any) -> Path:
    file, real = root / "declaration.json", root / "real.json"
    file.write_text(json.dumps(closed(teams={"real_permille": 300}) | change))
    real.write_text(json.dumps(named))
    return pr.write(root, file, real_teams_file=real, run=fill)


def test_the_owner_chose_three_tenths_real_teams() -> None:
    assert committed()["teams"] == {"real_permille": 300}


@pytest.mark.parametrize(("teams", "own"), [(40, 60), (100, 150), (400, 150), (1, 1)])
def test_real_teams_have_their_declared_share_together(root: Path, teams: int, own: int) -> None:
    path = mixed(root, REAL | {"own": REAL["own"] | {"training_teams": teams}})
    config = json.loads(path.read_text())
    read_run_config(config)
    assert config["private_pool"]["share_permille"] == own
    assert config["public_teams"]["share_permille"] == 300 - own
    assert config["public_teams"]["source_weights"] == REAL["public"]["source_weights"]
    assert config["lineage_id"].startswith("private-")
    # Such a run is started by its owner only: the watchdog reads it from the limits.
    assert read_limits(path.with_name("limits-md-production-1.json")).real_teams
    # Everything else is the run on generated teams.
    shutil.rmtree(root / pr.FILES)
    plain, there = written(root, closed())
    assert not read_limits(there.with_name("limits-md-production-1.json")).real_teams
    for name in ("private_pool", "public_teams", "lineage_id"):
        config.pop(name)
        plain.pop(name, None)
    assert config == plain


@pytest.mark.parametrize(
    "change",
    [
        {"public": None},
        {"public": {}},
        {"own": None},
        {"own": REAL["own"] | {"training_teams": 0}},
        {"own": REAL["own"] | {"training_teams": True}},
        {"own": REAL["own"] | {"snapshot_hash": "a"}},
        {"own": REAL["own"] | {"more": 1}},
        {"public": {"snapshot_hash": 1}},
        {"public": REAL["public"] | {"share_permille": 1}},
        {"format": "real-teams/2"},
        {"more": 1},
    ],
)
def test_without_both_kinds_of_real_teams_nothing_is_written(
    root: Path, change: dict[str, Any]
) -> None:
    with pytest.raises(pr.Refused, match="names both the owner's snapshot and a public one"):
        mixed(root, REAL | change)
    assert not (root / pr.FILES).exists()


def test_real_teams_are_asked_for_by_the_declaration_and_named_by_the_file(root: Path) -> None:
    with pytest.raises(pr.Refused, match="give --real-teams"):
        written(root, closed(teams={"real_permille": 300}))
    with pytest.raises(pr.Refused, match="has a real_permille"):
        mixed(root, REAL, teams="generated")
    with pytest.raises(pr.Refused, match="no room for both"):
        mixed(root, REAL, teams={"real_permille": 60})


# ---- the arm from the experiment's matches ----


def experiment_files(root: Path, *lows: int) -> tuple[Path, list[Path]]:
    declared, results = experiment_results(*lows)
    names = [root / "experiment.json", *(root / f"match-{at}.json" for at in range(len(results)))]
    for path, value in zip(names, [declared, *results], strict=True):
        path.write_text(json.dumps(value))
    return names[0], names[1:]


@pytest.mark.parametrize(
    ("lows", "arm"), [((500_001, 520_000), "sheet"), ((500_000, 600_000), "control")]
)
def test_the_experiments_matches_decide_the_arm(
    root: Path, lows: tuple[int, int], arm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(native_profile, "shell", fill)
    declaration, matches = experiment_files(root, *lows)
    file = root / "declaration.json"
    file.write_text(json.dumps(closed(arm="experiment")))
    given = [word for path in matches for word in ("--match", str(path))]
    assert pr.main(["write", str(file), "--experiment", str(declaration), *given], root=root) == 0
    made = root / pr.FILES
    config = json.loads((made / "md-production-1.json").read_text())
    record = json.loads((made / "record-md-production-1.json").read_text())
    shutil.rmtree(made)
    assert config == written(root, closed(arm=arm))[0]
    # What decided it is on record: which declaration, and which results.
    assert record["arm"] == arm
    hashes = sorted(sha256_hex(path.read_bytes()) for path in matches)
    assert record["experiment"]["match_sha256"] == hashes


def test_an_arm_is_decided_in_one_place(root: Path) -> None:
    declaration, matches = experiment_files(root, 600_000, 600_000)
    file = root / "declaration.json"
    file.write_text(json.dumps(closed(arm="experiment")))
    with pytest.raises(pr.Refused, match="give its --experiment"):
        pr.write(root, file, run=fill)
    with pytest.raises(pr.Refused, match="one result of every declared match"):
        pr.write(root, file, experiment_file=declaration, matches=matches[:1], run=fill)
    file.write_text(json.dumps(closed()))
    with pytest.raises(pr.Refused, match="names the arm"):
        pr.write(root, file, matches=matches, run=fill)
    assert not (root / pr.FILES).exists()


def test_a_run_that_is_no_experiment_needs_a_full_ledger(root: Path) -> None:
    # The live ledger is a provisional one, which only an experiment may use.
    with pytest.raises(pr.Refused, match="not a valid run config"):
        written(root, closed(experiment_arm=False))
    assert not (root / pr.FILES).exists()


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"games": None}, "still open: games"),
        ({"open": [{"name": "stops", "waits_for": "owner", "question": "?"}]}, "open: stops"),
        ({"format": "production-run/2"}, "not a production-run/1"),
        ({"extra": 1}, "not a production-run/1"),
        ({"minibatch_size": 128}, "minibatch"),
        ({"closed_share_ppm": 1}, "closed share"),
        ({"excluded_abilities": []}, "abilities left out"),
        ({"excluded_abilities": ["Imposter"]}, "abilities left out"),
        ({"arm": "both"}, "arm is one of"),
        ({"feature_sets": {"sheet": "probe-damage/1", "control": "probe-damage/1"}}, "feature"),
        ({"learning_rate": "fast"}, "learning rate is one of"),
        ({"encoder_format": 99}, "this checkout has"),
        ({"open_only_generations": 30}, "open_only_generations"),
        ({"games": 770}, "multiple of"),
    ],
)
def test_a_declaration_that_is_not_whole_or_not_true_here_is_refused(
    root: Path, change: dict[str, Any], rule: str
) -> None:
    with pytest.raises(pr.Refused, match=rule):
        written(root, closed(**change))
    assert not (root / pr.FILES).exists()


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"games": "768"}, "games is a whole number from 1"),
        ({"games": True}, "games is a whole number from 1"),
        ({"generations": 30.0}, "generations is a whole number from 1"),
        ({"open_only_generations": -1}, "open_only_generations is a whole number from 0"),
        ({"seed": "71"}, "seed is a whole number from 0"),
        ({"seconds_per_generation": 0}, "seconds_per_generation is a whole number from 1"),
        ({"experiment_arm": "no"}, "experiment_arm is true or false"),
        ({"experiment_arm": 0}, "experiment_arm is true or false"),
        ({"ledger": 123456789012}, "ledger is 12 digits"),
        ({"ledger": "abc"}, "ledger is 12 digits"),
        ({"run_key": ""}, "run_key is a text"),
        ({"run_key": None}, "run_key is a text"),
        ({"feature_sets": ["probe-damage/4"]}, "feature_sets is an object that names one set"),
        ({"start_settings": "--native-play"}, "start_settings is an object"),
        ({"start_settings": {}}, "start_settings is an object"),
        ({"start_settings": {"--parallel-checks": True}}, "start_settings is an object"),
        ({"start_settings": {"--native-play": True}}, "start_settings is an object"),
        ({"start_settings": {"--native-play": "x", "--load-processes": 4}}, "start_settings is an"),
        ({"start_settings": {"--native-play": "x", "--parallel-checks": False}}, "start_settings"),
        ({"start_settings": {"--native-play": "x", "--generations": "3"}}, "is no start setting"),
        ({"strength_check": "on"}, 'strength_check is "off", or an object'),
        ({"strength_check": {"every": 10}}, 'strength_check is "off", or an object'),
        ({"strength_check": CHECK | {"games": "1000"}}, "strength_check is"),
        ({"strength_check": CHECK | {"in_a_row": 0}}, "strength_check is"),
        ({"strength_check": CHECK | {"teams": 1}}, "strength_check is"),
        ({"excluded_abilities": "Illusion"}, "excluded_abilities is a list of names"),
        ({"excluded_abilities": None}, "excluded_abilities is a list of names"),
        ({"excluded_abilities": [1]}, "excluded_abilities is a list of names"),
        ({"open": None}, "open is a list"),
        ({"teams": "real"}, 'teams is "generated", or an object'),
        ({"teams": {"real_permille": 0}}, 'teams is "generated", or an object'),
        ({"teams": {"real_permille": 300, "own": 1}}, 'teams is "generated", or an object'),
        ({"open": ["arm"]}, "open is a list"),
    ],
)
def test_a_value_of_another_type_is_refused_by_its_name(
    root: Path, change: dict[str, Any], rule: str
) -> None:
    with pytest.raises(pr.Refused, match=rule):
        written(root, closed(**change))
    # and while other values are open
    file = root / "declaration.json"
    file.write_text(json.dumps(committed() | change))
    with pytest.raises(pr.Refused, match=rule):
        pr.read(file)


def test_a_written_config_is_never_replaced(root: Path) -> None:
    written(root, closed())
    with pytest.raises(pr.Refused, match="exists already"):
        written(root, closed())


def test_the_command_prints_what_is_open_and_fails(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    waiting = with_open_ledger(root)
    assert pr.main(["open", str(waiting)], root=root) == 1
    out = capsys.readouterr().out
    assert "ledger (waits for the engine check)" in out
    file = root / "declaration.json"
    file.write_text(json.dumps(closed()))
    assert pr.main(["open", str(file)], root=root) == 0
    assert "nothing is open" in capsys.readouterr().out
    assert pr.main(["write", str(waiting)], root=root) == 1
    assert "refused: still open" in capsys.readouterr().err


def test_the_command_writes(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(native_profile, "shell", fill)
    file = root / "declaration.json"
    file.write_text(json.dumps(closed()))
    assert pr.main(["write", str(file)], root=root) == 0
    assert capsys.readouterr().out.strip().endswith(".tmp/production/md-production-1.json")
    assert (root / ".tmp/production/md-production-1.json").is_file()


# ---- the start ----


def start(root: Path, config: object) -> start_run.Command:
    path = root / "run.json"
    path.write_text(json.dumps(config))
    state = root / ".tmp/run-host"
    state.mkdir(parents=True, exist_ok=True)
    (state / "installed.json").write_text(json.dumps({"node_bin": "/n", "native": None}))
    return start_run.command(root, path, None, [])


def test_the_declaration_itself_is_no_run_config(root: Path) -> None:
    for declared in (committed(), closed()):
        with pytest.raises(start_run.Refused, match="production_run write"):
            start(root, declared)


def test_a_config_under_the_name_of_an_open_declaration_does_not_start(root: Path) -> None:
    (root / "config").unlink()
    shutil.copytree(ROOT / "config/production", root / "config/production")
    with_open_ledger(root).replace(root / FILE.relative_to(ROOT))
    config = {"format_id": ACTIVE_FORMAT, "seeds": {"run_key": "md-production-1"}}
    with pytest.raises(start_run.Refused, match="still open: ledger"):
        start(root, config)
    start(root, config | {"seeds": {"run_key": "another"}})


@pytest.fixture
def decided(root: Path) -> tuple[Path, dict[str, Any], Path]:
    """A checkout whose declaration has nothing open, the config made of it, and that file."""
    (root / "config").unlink()
    (root / "config").mkdir()
    for one in (ROOT / "config").iterdir():
        if one.name != "production":
            (root / "config" / one.name).symlink_to(one)
    file = root / pr.FOLDER / "it.v1.json"
    file.parent.mkdir()
    file.write_text(json.dumps(closed()))
    config = json.loads(pr.write(root, file, run=fill).read_text())
    return root, config, file


LIMITS = f"{pr.FILES}/limits-md-production-1.json"


def production_check(root: Path, config: dict[str, Any]) -> None:
    start_run.check_production(root, config, root / LIMITS)


def begin(root: Path, config: dict[str, Any], *limits: str) -> tuple[int, list[list[str]]]:
    """A start as it is typed: its exit code, and the program it became."""
    # The engine's profile and the machine's record are not what these tests are about.
    config_file = root / "run.json"
    config_file.write_text(json.dumps(config))
    state = root / ".tmp/run-host"
    state.mkdir(parents=True, exist_ok=True)
    (state / "installed.json").write_text(json.dumps({"node_bin": "/n", "native": {}}))
    profile = CHOSEN["start_settings"]["--native-play"]
    began: list[list[str]] = []
    words = ["--config", str(config_file), "--native-play", profile, *limits]

    def started(argv: Sequence[str], _: object) -> int:
        began.append(list(argv))
        return 0

    return start_run.main(words, root=root, start=started), began


def test_the_config_made_of_the_declaration_starts_with_its_limits(
    decided: tuple[Path, dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, _ = decided
    monkeypatch.chdir(root)
    copy = root / "limits.json"  # another place and another layout, the same limits
    copy.write_text(json.dumps(json.loads((root / LIMITS).read_text()), sort_keys=True))
    for path in (root / LIMITS, copy):
        code, began = begin(root, config, "--limits", str(path))
        assert (code, len(began)) == (0, 1)
        assert began[0][began[0].index("--limits") + 1] == str(path)


def test_limits_that_differ_in_any_field_do_not_start(
    decided: tuple[Path, dict[str, Any], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    root, config, _ = decided
    made = json.loads((root / LIMITS).read_text())
    others = {"collapse_generations": [30], "run_key": "other", "format": "run-limits/2"}
    changed = [made | {name: others.get(name, 0)} for name in made]
    fewer = [{key: value for key, value in made.items() if key != name} for name in made]
    for limits in [*changed, *fewer, made | {"another": 1}]:
        assert limits != made
        (root / LIMITS).write_text(json.dumps(limits))
        assert begin(root, config, "--limits", str(root / LIMITS)) == (2, [])
        assert "limits file is not the one made with the run config" in capsys.readouterr().err


def test_no_limits_at_all_do_not_start(
    decided: tuple[Path, dict[str, Any], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    root, config, _ = decided
    assert begin(root, config) == (2, [])
    assert f"needs --limits {LIMITS}" in capsys.readouterr().err


def test_another_config_under_the_runs_name_does_not_start(
    decided: tuple[Path, dict[str, Any], Path],
) -> None:
    root, config, _ = decided
    config["model"]["encoder"]["options"]["candidate_features"]["feature_set"] = "probe-damage/1"
    with pytest.raises(start_run.Refused, match="not the one made of the declaration"):
        production_check(root, config)


def test_a_config_of_an_earlier_declaration_does_not_start(
    decided: tuple[Path, dict[str, Any], Path],
) -> None:
    root, config, file = decided
    file.write_text(json.dumps(closed(arm="control", games=1536, seed=5)))
    with pytest.raises(start_run.Refused, match="declaration has changed"):
        production_check(root, config)


def test_other_start_settings_than_the_declared_need_a_new_config(
    decided: tuple[Path, dict[str, Any], Path],
) -> None:
    root, config, file = decided
    file.write_text(json.dumps(closed(start_settings={"--native-play": "another"})))
    with pytest.raises(start_run.Refused, match="declaration has changed"):
        production_check(root, config)


def test_a_config_that_write_did_not_make_does_not_start(
    decided: tuple[Path, dict[str, Any], Path],
) -> None:
    root, config, _ = decided
    (root / pr.FILES / "record-md-production-1.json").unlink()
    with pytest.raises(start_run.Refused, match=r"record-md-production-1\.json"):
        production_check(root, config)


def test_the_start_gives_the_watchdog_the_teams_of_the_strength_check(root: Path) -> None:
    config, _ = written(root, closed(strength_check=CHECK))
    (root / "config").unlink()
    (root / "config").mkdir()
    for one in (ROOT / "config").iterdir():
        if one.name != "production":
            (root / "config" / one.name).symlink_to(one)
    (root / pr.FOLDER).mkdir()
    (root / "declaration.json").rename(root / pr.FOLDER / "it.v1.json")
    del config["generation"]["backends"]
    record = root / pr.FILES / "record-md-production-1.json"
    made = json.loads(record.read_text()) | {"run_config_hash": sha256_hex(jcs(config))}
    record.write_text(json.dumps(made))
    path = root / "run.json"
    path.write_text(json.dumps(config))
    state = root / ".tmp/run-host"
    state.mkdir(parents=True)
    (state / "installed.json").write_text(json.dumps({"node_bin": "/n", "native": None}))
    argv = start_run.command(root, path, None, [], limits=root / LIMITS).argv
    folder = root / ".tmp/inputs/md-production-1/strength-teams/eval-rate-pilot"
    assert argv[argv.index("--plateau-teams") + 1] == str(folder)


# ---- a run that starts from a stored round of an earlier one ----

STARTS = ROOT / pr.FOLDER / f"{ACTIVE_FORMAT}.from-248.v1.json"
FRESH = ROOT / pr.FOLDER / f"{ACTIVE_FORMAT}.from-zero.v1.json"
START = {"run_key": "earlier-1", "generation": 248, "optimiser": "carried"}
BLOCK: dict[str, Any] = START | {
    "run_config_hash": "1" * 64,
    "preview": "2" * 64,
    "battle": "3" * 64,
    "learner_state_hash": "4" * 64,
    "ancestry_hash": "5" * 64,
}


def started(root: Path, declared: object, printed: object = None) -> dict[str, Any]:
    file, start_file, real = (root / f"{name}.json" for name in ("declaration", "start", "real"))
    file.write_text(json.dumps(declared))
    start_file.write_text(json.dumps({"start_from": BLOCK} if printed is None else printed))
    real.write_text(json.dumps(REAL))
    path = pr.write(root, file, real_teams_file=real, start_point_file=start_file, run=fill)
    config: dict[str, Any] = json.loads(path.read_text())
    return config


def test_both_forms_of_the_next_run_are_the_earlier_one_but_for_what_they_name() -> None:
    before = committed()
    assert "start_settings" in start_run.still_open(pr.read(FRESH))
    for file, rounds in ((STARTS, before["generations"] - 248), (FRESH, before["generations"])):
        declared = pr.read(file)
        assert declared["generations"] == rounds
        assert declared["minibatch_size"] == 256
        free = {
            *("run_key", "seed", "generations", "open", "start", "minibatch", "gae_lambda_micro"),
            *("minibatch_size", "start_settings", "seconds_per_generation"),
        }
        assert {k: v for k, v in declared.items() if k not in free} == {
            k: v for k, v in before.items() if k not in free
        }
    keys = [pr.read(file)["run_key"] for file in (FILE, PAIR_FILE, STARTS, FRESH)]
    assert len(set(keys)) == len(keys)
    assert pr.read(STARTS)["start"] == START | {"run_key": before["run_key"]}
    assert "start" not in pr.read(FRESH)


def test_the_run_from_the_stored_round_has_the_newest_settings_measured_on_its_machine() -> None:
    """Its limits hold round 2 to the declared time. With these settings that round took 285 s."""
    declared = pr.read(STARTS)
    assert start_run.still_open(declared) == []
    file = ROOT / "config/experiments/start-settings-l4-v8.json"
    settings = json.loads(file.read_text())["start_settings"]
    for name in ("--regimes-together", "--needed-trap-scenarios"):
        del settings[name]
    assert declared["start_settings"] == settings
    limits = se.limits(
        declared["run_key"], declared["seconds_per_generation"], declared["generations"], 2
    )
    assert (limits["calibration_generation"], limits["calibration_seconds"]) == (2, 285)
    assert limits["max_hours"] == 19


@pytest.mark.parametrize("size", [256, 1024])
@pytest.mark.parametrize("settings", ["start-settings-l4-v8", "start-settings-g4-v1"])
def test_the_run_from_the_stored_round_is_the_earlier_one_but_for_what_a_branch_may_change(
    root: Path, size: int, settings: str
) -> None:
    named = json.loads((ROOT / f"config/experiments/{settings}.json").read_text())["start_settings"]
    chosen = {"start_settings": named, "minibatch_size": size, "seconds_per_generation": 523}
    declared = pr.read(STARTS) | chosen | {"open": []}
    block = BLOCK | {"run_key": "md-production-1"}
    config = started(root, declared, {"start_from": block})
    read_run_config(config)
    assert config["start_from"] == block
    assert config["ppo"]["minibatch_size"] == size
    assert config["ppo"]["gae_lambda_micro"] == 800_000
    shutil.rmtree(root / pr.FILES)
    (root / "v1.json").write_text(json.dumps(committed()))
    before = json.loads(
        pr.write(root, root / "v1.json", real_teams_file=root / "real.json", run=fill).read_text()
    )
    assert list(_differences(_without_free(before), _without_free(config))) == []


@pytest.mark.parametrize(
    ("change", "printed", "rule"),
    [
        ({}, {"start_from": BLOCK | {"generation": 247}}, "not of the run, the round"),
        ({}, {"start_from": BLOCK | {"run_key": "x"}}, "not of the run, the round"),
        ({}, {"start_from": BLOCK | {"optimiser": "fresh"}}, "not of the run, the round"),
        ({}, {"start_from": None}, "not of the run, the round"),
        ({}, {"start_from": BLOCK | {"preview": 1}}, "not a valid run config"),
        ({"run_key": "earlier-1"}, None, "needs its own"),
        ({"start": None}, None, "start is an object"),
        ({"start": START | {"generation": 0}}, None, "start is an object"),
        ({"start": START | {"generation": True}}, None, "start is an object"),
        ({"start": START | {"optimiser": "x"}}, None, "start is an object"),
        ({"start": START | {"more": 1}}, None, "start is an object"),
        ({"minibatch": "template"}, None, "minibatch is"),
    ],
)
def test_a_start_that_is_not_the_declared_one_is_refused(
    root: Path, change: dict[str, Any], printed: object, rule: str
) -> None:
    declared = closed(start=START, teams={"real_permille": 300}) | change
    with pytest.raises(pr.Refused, match=rule):
        started(root, declared, printed)
    assert not (root / pr.FILES).exists()


def test_a_start_is_asked_for_by_the_declaration_and_named_by_the_file(root: Path) -> None:
    with pytest.raises(pr.Refused, match="give --start-point"):
        written(root, closed(start=START))
    with pytest.raises(pr.Refused, match="a declaration with a start"):
        started(root, closed(teams={"real_permille": 300}))


def test_an_open_minibatch_is_only_for_a_declaration_that_sets_its_own(root: Path) -> None:
    file = root / "declaration.json"
    file.write_text(json.dumps(closed(minibatch_size=None)))
    with pytest.raises(pr.Refused, match="minibatch_size is a whole number"):
        pr.read(file)
    file.write_text(json.dumps(closed(minibatch_size=None, minibatch="declared")))
    assert start_run.still_open(pr.read(file)) == ["minibatch_size"]


# ---- the weight of later decisions ----


def test_both_forms_of_the_next_run_have_their_own_gae_lambda(root: Path) -> None:
    fresh = pr.read(FRESH)
    assert fresh["gae_lambda_micro"] == 800_000
    assert "gae_lambda_micro" not in start_run.still_open(fresh)
    assert pr.read(STARTS)["gae_lambda_micro"] == 800_000
    config, _ = written(root, closed(gae_lambda_micro=800_000))
    assert config["ppo"]["gae_lambda_micro"] == 800_000
    shutil.rmtree(root / pr.FILES)
    plain, _ = written(root, closed())
    config["ppo"]["gae_lambda_micro"] = plain["ppo"]["gae_lambda_micro"]
    assert plain["ppo"]["gae_lambda_micro"] == 950_000
    assert config == plain


@pytest.mark.parametrize("value", [0.8, -1, 1_000_001, "800000", True])
def test_a_gae_lambda_is_a_share_in_millionths(root: Path, value: object) -> None:
    with pytest.raises(pr.Refused, match="gae_lambda_micro is a whole number from 0 to 1000000"):
        written(root, closed(gae_lambda_micro=value))
