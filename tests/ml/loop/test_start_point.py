"""A run that starts from a stored generation of an earlier run (``start_from``)."""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.checkpoint.binding import binding_bytes, record_files
from areneon_ml.checkpoint.files import read_header
from areneon_ml.checkpoint.provenance import SEEN
from areneon_ml.inspector.checkpoint_health import _warm_started
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.learner.data import trajectories
from areneon_ml.learner.state import (
    LearnerOptionsError,
    LearnerStateError,
    adopt_state,
    restore_state,
    state_hash,
)
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import EXIT_REFUSED, main
from areneon_ml.loop.adoption import adoption_answer
from areneon_ml.loop.driver import (
    ConfigRefusedError,
    LoopError,
    export_provenance,
    provenance_graph,
    provenance_inputs,
    sources_registry,
)
from areneon_ml.loop.start_point import StartPointError, check_settings, folder
from areneon_ml.loop.start_point_import import describe, import_start_point
from areneon_ml.loop.warm_start import import_clone
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.network import ROLES
from areneon_ml.private.owner_session import OwnerSessionError
from areneon_ml.progress.run import RELATED_LABEL, versus_relation

from tests.ml.learner.support import edited_config, tiny_config
from tests.ml.learner.support import learner as tiny_learner
from tests.ml.learner.test_config import raw as sample
from tests.ml.loop.support import FakePlayer, Killed, killer, make_loop, manifests, reseal
from tests.ml.loop.test_native_records import NativePlayer, natively
from tests.ml.loop.test_sheet_regimes import mixed_config
from tests.ml.loop.test_warm_start import clone_ids, clone_output, warm_config
from tests.ml.model.support import game
from tests.ml.private.test_owner_session import session

PROVISIONAL = {
    "kind": "battle-native",
    "backend_format": 1,
    "backend_commit": "a" * 40,
    "admission_hash": "b" * 64,
    "routing_format": 2,
    "tier": "provisional",
}
Edit = Callable[[dict[str, Any]], None]
ROUND = 2


def branch(
    earlier: Path,
    *edits: Edit,
    key: str = "branch-a",
    optimiser: str = "carried",
    generation: int = ROUND,
) -> RunConfig:
    """The earlier run's config, started from its round 2 under another run key, then edited."""
    raw = copy.deepcopy(json.loads((earlier / layout.CONFIG).read_text()))
    for gone in ("warm_start", "start_from"):
        raw.pop(gone, None)
    raw["seeds"]["run_key"] = key
    raw["start_from"] = describe(earlier, generation, optimiser)
    for edit in edits:
        edit(raw)
    return read_run_config(raw)


def play(earlier: Path, run_dir: Path, config: RunConfig, generations: int) -> FakePlayer:
    import_start_point(earlier, run_dir, config)
    player = FakePlayer(config=config)
    make_loop(run_dir, config, player).run(generations)
    return player


def committed(run_dir: Path, generation: int) -> dict[str, Any]:
    found: dict[str, Any] = layout.read_json(
        layout.generation_dir(run_dir, generation) / layout.MANIFEST
    )
    return found


def state(run_dir: Path, generation: int) -> dict[str, Any]:
    path = layout.generation_dir(run_dir, generation) / f"learner-{generation}.json"
    found: dict[str, Any] = json.loads(path.read_text())
    return found


@pytest.fixture(scope="module")
def earlier(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An ordinary run of three rounds."""
    run_dir = tmp_path_factory.mktemp("earlier")
    make_loop(run_dir).run(3)
    return run_dir


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory, earlier: Path) -> Path:
    """An unchanged branch of two rounds, never interrupted."""
    run_dir = tmp_path_factory.mktemp("branch")
    play(earlier, run_dir, branch(earlier), 2)
    return run_dir


# -- the start -----------------------------------------------------------------------------------


def test_generation_zero_is_the_stored_pair_and_generation_one_is_played_by_it(
    earlier: Path, tmp_path: Path
) -> None:
    before = manifests(earlier)
    config = branch(earlier)
    player = play(earlier, tmp_path, config, 1)
    stored = committed(earlier, ROUND)["checkpoints"]
    assert committed(tmp_path, 0)["checkpoints"] == stored
    (request,) = player.requests
    assert request.generation == 1
    assert {"preview": request.preview, "battle": request.battle} == stored
    for role in ROLES:
        name = f"records/{role}.json"
        kept = layout.generation_dir(tmp_path, 0) / name
        assert kept.read_bytes() == (layout.generation_dir(earlier, ROUND) / name).read_bytes()
        child = layout.read_json(layout.generation_dir(tmp_path, 1) / name)
        assert (child["parent"], child["run_config_hash"]) == (stored[role], config.hash)
    # The new run's list of teams goes on from the earlier one's; the earlier run is only read.
    teams = [
        set(layout.read_json(layout.generation_dir(d, g) / "team-set.json")["teams"])
        for d, g in ((earlier, ROUND), (tmp_path, 0), (tmp_path, 1))
    ]
    assert teams[0] == teams[1] <= teams[2]
    assert manifests(earlier) == before


def test_the_config_names_the_earlier_run_the_round_and_every_hash(earlier: Path) -> None:
    config = branch(earlier)
    facts = committed(earlier, ROUND)
    assert config.start_from is not None
    start = dict(config.start_from)
    assert len(start.pop("ancestry_hash")) == 64
    assert start == {
        "run_key": tiny_config().run_key,
        "run_config_hash": tiny_config().hash,
        "generation": ROUND,
        **facts["checkpoints"],
        "learner_state_hash": facts["learner_state_hash"],
        "optimiser": "carried",
    }


def test_the_optimiser_state_goes_on_or_starts_at_zero(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    steps = state(earlier, ROUND)["optimizer_steps"]
    assert state(finished, 0)["optimizer_steps"] == steps
    stored = layout.generation_dir(earlier, ROUND) / f"learner-{ROUND}.safetensors"
    kept = layout.generation_dir(finished, 0) / "learner-0.safetensors"
    assert read_header(kept.read_bytes()).keys() == read_header(stored.read_bytes()).keys()
    play(earlier, tmp_path, branch(earlier, optimiser="fresh"), 1)
    assert state(tmp_path, 0)["optimizer_steps"] == {"preview": {}, "battle": {}}
    # The same networks and games, another optimiser state: another update.
    assert committed(tmp_path, 0)["checkpoints"] == committed(finished, 0)["checkpoints"]
    assert committed(tmp_path, 1)["checkpoints"] != committed(finished, 1)["checkpoints"]


# -- equal and unequal branches ------------------------------------------------------------------


def test_two_equal_branches_are_byte_equal_also_when_one_was_stopped(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    config = branch(earlier)
    import_start_point(earlier, tmp_path, config)
    for generation, stage in ((0, "written"), (0, "committed"), (1, "trained"), (1, "committed")):
        with pytest.raises(Killed):
            make_loop(tmp_path, config, FakePlayer(config=config), killer(generation, stage)).run(2)
    make_loop(tmp_path, config, FakePlayer(config=config)).run(2)
    assert manifests(tmp_path) == manifests(finished)


def test_an_unchanged_branch_is_not_the_earlier_runs_own_continuation(
    earlier: Path, finished: Path
) -> None:
    """The stand-in games follow the generation number alone; a real run's follow the run key too.
    The order of the minibatches follows the generation number as well."""
    assert committed(finished, 0)["checkpoints"] == committed(earlier, ROUND)["checkpoints"]
    assert committed(finished, 1)["checkpoints"] != committed(earlier, ROUND + 1)["checkpoints"]


def test_with_the_same_games_and_counters_the_carried_state_makes_the_same_update(
    earlier: Path,
) -> None:
    """The reason above is the whole reason: nothing of the learner's state is lost on the way."""
    config = tiny_config()
    facts = committed(earlier, ROUND)
    source = layout.generation_dir(earlier, ROUND)
    tensors = (source / f"learner-{ROUND}.safetensors").read_bytes()
    sidecar = (source / f"learner-{ROUND}.json").read_bytes()
    own, adopted = tiny_learner(config), tiny_learner(config)
    restore_state(own, tensors, sidecar, facts["learner_state_hash"])
    adopt_state(
        adopted,
        tensors,
        sidecar,
        facts["learner_state_hash"],
        run_config_hash=config.hash,
        generation=ROUND,
        optimiser=True,
    )
    assert adopted.generation == 0
    adopted.generation = own.generation
    adopted.generator.set_state(own.generator.get_state())
    folder_ = layout.generation_dir(earlier, ROUND + 1)
    manifest = layout.read_json(folder_ / "training-set.json")
    encoders = {role: Encoder(game(), config.model.encoder) for role in ROLES}
    found = trajectories(
        folder_ / "stream.jsonl", manifest, encoders, manifest["behaviour_policy_id"], 1
    )
    own.train(found)
    adopted.train(found)
    for role in ROLES:
        a, b = own.networks[role].state_dict(), adopted.networks[role].state_dict()
        assert all(torch.equal(a[name], b[name]) for name in a)


def _ppo(**values: Any) -> Edit:
    return lambda raw: raw["ppo"].update(values)


CHANGES: dict[str, Edit] = {
    "epochs": _ppo(epochs=1),
    "minibatch": _ppo(minibatch_size=64),
    "gae lambda": _ppo(gae_lambda_micro=900_000),
    "learning rate": _ppo(learning_rate_micro=77),
    "learning rate schedule": _ppo(
        learning_rate_schedule={"kind": "linear", "final_micro": 1, "generations": 4}
    ),
    "entropy": _ppo(entropy_coef_micro=123456),
    "entropy schedule": _ppo(
        entropy_schedule={"kind": "linear", "final_micro": 1, "generations": 4}
    ),
    "mirrored passes": _ppo(mirrored_passes={"old_probability": "picture"}),
    "games": lambda raw: raw["generation"].update(games=5),
    "opponents": lambda raw: raw["generation"].update(baseline_games=[]),
    "experiment arm": lambda raw: raw.update(experiment_arm=True),
    "lineage": lambda raw: raw.update(lineage_id="branch-b"),
}


@pytest.mark.parametrize("name", CHANGES)
def test_a_branch_may_change_what_a_comparison_is_about(earlier: Path, name: str) -> None:
    config = branch(earlier, CHANGES[name])
    assert config.hash != branch(earlier).hash
    check_settings(tiny_config(), config)


def test_a_changed_branch_starts_from_the_same_networks_and_then_differs(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    play(earlier, tmp_path, branch(earlier, CHANGES["learning rate"]), 1)
    assert committed(tmp_path, 0)["checkpoints"] == committed(finished, 0)["checkpoints"]
    assert committed(tmp_path, 1)["checkpoints"] != committed(finished, 1)["checkpoints"]


def _width(raw: dict[str, Any]) -> None:
    raw["model"]["d_ff"] += 1


def _inputs(raw: dict[str, Any]) -> None:
    raw["model"]["encoder"]["options"] = {"history_facts": True}


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_width, r"model\.d_ff: .*do not fit"),
        (_inputs, r"model\.encoder\.options: .*do not fit"),
        (lambda raw: raw.update(format_id="gen9other"), "format_id: .*do not fit"),
        (_ppo(clip_micro=1), r"ppo\.clip_micro: .*may change"),
        (
            lambda raw: raw.update(team_dataset={"path": "x", "dataset_hash": "5" * 64}),
            "team_dataset: .*may change",
        ),
        (lambda raw: raw["seeds"].update(run_key=tiny_config().run_key), "needs its own"),
    ],
)
def test_every_other_change_is_refused_before_anything_is_copied(
    earlier: Path, tmp_path: Path, edit: Edit, message: str
) -> None:
    with pytest.raises(StartPointError, match=message):
        import_start_point(earlier, tmp_path / "run", branch(earlier, edit))
    assert not (tmp_path / "run").exists()


# -- settings that count generations -------------------------------------------------------------


def _start(raw: dict[str, Any], generation: int = ROUND) -> None:
    raw["seeds"]["run_key"] = "branch"
    raw.pop("warm_start", None)
    raw["start_from"] = {
        "run_key": "k",
        "run_config_hash": "1" * 64,
        "generation": generation,
        "preview": "2" * 64,
        "battle": "3" * 64,
        "learner_state_hash": "4" * 64,
        "ancestry_hash": "5" * 64,
        "optimiser": "carried",
    }


def _pair(before: RunConfig, *edits: Edit) -> tuple[RunConfig, RunConfig]:
    raw = copy.deepcopy(before.raw)
    _start(raw)
    for edit in edits:
        edit(raw)
    return before, read_run_config(raw)


@pytest.mark.parametrize(
    ("value", "schedule"),
    [
        ("learning_rate_micro", "learning_rate_schedule"),
        ("entropy_coef_micro", "entropy_schedule"),
    ],
)
def test_a_schedule_never_starts_again_without_a_word(value: str, schedule: str) -> None:
    linear = {"kind": "linear", "final_micro": 100, "generations": 4}
    before = tiny_config(**{value: 900, schedule: linear})
    with pytest.raises(StartPointError, match=rf"ppo\.{schedule}: .*again at 900.*reached 500"):
        check_settings(*_pair(before))
    rest = {"kind": "linear", "final_micro": 100, "generations": 2}
    check_settings(*_pair(before, _ppo(**{value: 500, schedule: rest})))
    check_settings(*_pair(before, _ppo(**{value: 500}), lambda raw: raw["ppo"].pop(schedule)))


def test_a_linear_uniform_term_and_an_unfinished_value_warm_up_are_refused() -> None:
    linear = {"kind": "linear", "final_micro": 0, "generations": 4}
    with pytest.raises(StartPointError, match="uniform_kl"):
        check_settings(*_pair(tiny_config(uniform_kl={"coef_micro": 5, "schedule": linear})))

    def warm(generations: int) -> RunConfig:
        def edit(raw: dict[str, Any]) -> None:
            raw["warm_start"] = {"battle": "b" * 64}
            raw["ppo"]["value_warmup"] = {"generations": generations}

        return edited_config(edit)

    def over(raw: dict[str, Any]) -> None:
        del raw["ppo"]["value_warmup"]

    for generations in (ROUND, ROUND + 1):
        raw = copy.deepcopy(warm(generations).raw)
        over(raw)
        _start(raw)
        if generations == ROUND:
            check_settings(warm(generations), read_run_config(raw))
        else:
            with pytest.raises(StartPointError, match="was not over"):
                check_settings(warm(generations), read_run_config(raw))


def test_open_sheet_rounds_go_on_where_the_earlier_run_was() -> None:
    raw = copy.deepcopy(mixed_config().raw)
    raw["sheet_regimes"]["open_only_generations"] = ROUND + 3
    before = read_run_config(raw)
    with pytest.raises(StartPointError, match="must be 3"):
        check_settings(*_pair(before))
    check_settings(*_pair(before, lambda new: new["sheet_regimes"].update(open_only_generations=3)))


# -- real teams ----------------------------------------------------------------------------------


def _public_teams(raw: dict[str, Any]) -> None:
    raw["team_dataset"] = {"path": "d", "dataset_hash": "5" * 64}
    raw["public_teams"] = {"path": "t", "snapshot_hash": "6" * 64, "share_permille": 100}


def test_a_run_with_real_teams_is_no_start(earlier: Path, tmp_path: Path) -> None:
    private = edited_config(_public_teams)
    with pytest.raises(StartPointError, match="trained on real teams"):
        check_settings(*_pair(private))
    (tmp_path / "run").mkdir()
    layout.write_json(tmp_path / "run" / layout.CONFIG, private.raw)
    with pytest.raises(StartPointError, match="trained on real teams"):
        describe(tmp_path / "run", ROUND, "carried")
    # By its place alone, before anything there is opened: this directory does not even exist.
    agent = session(env={"CLAUDECODE": "1"})
    with pytest.raises(OwnerSessionError):
        describe(tmp_path / "private-data" / "run", ROUND, "carried", session=agent)
    # A branch cannot bring them in either.
    with pytest.raises(StartPointError, match=r"public_teams, team_dataset: .*may change"):
        check_settings(*_pair(tiny_config(), _public_teams))


def test_a_real_team_anywhere_in_the_ancestry_is_no_start(earlier: Path, tmp_path: Path) -> None:
    """The run's own config says synthetic; a record of an older round says otherwise."""
    run_dir = tmp_path / "run"
    shutil.copytree(earlier, run_dir)
    path = layout.generation_dir(run_dir, 1) / "records" / "battle.json"
    raw = layout.read_json(path)
    raw["data_class"] = "private"
    layout.write_json(path, raw)
    reseal(run_dir, 1)
    with pytest.raises(StartPointError, match="trained on real teams"):
        describe(run_dir, ROUND, "carried")


def _rebind(run_dir: Path, config: RunConfig) -> RunConfig:
    """The config that names ``start-point/`` as it is now: what a forger would write."""
    base = folder(run_dir)
    binding = binding_bytes(record_files(base / "records"), (base / "sources.json").read_bytes())
    (base / "provenance.json").write_bytes(binding)
    raw = copy.deepcopy(config.raw)
    raw["start_from"]["ancestry_hash"] = sha256_hex(binding)
    return read_run_config(raw)


def _edit_records(run_dir: Path, edit: Edit) -> None:
    for path in (folder(run_dir) / "records").glob("*.json"):
        raw = layout.read_json(path)
        edit(raw)
        layout.write_json(path, raw)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: raw.update(data_class="private"), "trained on real teams"),
        (lambda raw: raw.update(simulators=[PROVISIONAL]), "only a run declared experiment_arm"),
        (lambda raw: raw.update(learner_state_hash="0" * 64), "not one of the stated generation"),
        (lambda raw: raw.update(encoder_version="enc1:" + "0" * 64), "another encoder version"),
        (lambda raw: raw.update(team_set_manifest_hash="0" * 64), "not the one the records name"),
    ],
)
def test_a_start_whose_records_say_otherwise_is_refused(
    earlier: Path, tmp_path: Path, edit: Edit, message: str
) -> None:
    config = branch(earlier)
    import_start_point(earlier, tmp_path, config)
    _edit_records(tmp_path, edit)
    with pytest.raises(ConfigRefusedError, match=message):
        make_loop(tmp_path, _rebind(tmp_path, config)).run(0)


# -- the copy ------------------------------------------------------------------------------------


def test_a_run_without_its_copy_or_with_a_changed_one_is_refused(
    earlier: Path, tmp_path: Path
) -> None:
    config = branch(earlier)
    with pytest.raises(ConfigRefusedError, match="import-start-point"):
        make_loop(tmp_path / "none", config).run(1)
    for name, error, message in (
        ("provenance.json", ConfigRefusedError, "not the one start_from names"),
        ("sources.json", ConfigRefusedError, "sources registry differs"),
        ("run-config.json", ConfigRefusedError, "missing or damaged"),
        ("team-set.json", ConfigRefusedError, "missing or damaged"),
        ("learner.json", LearnerStateError, "not an RFC 8785"),
        ("learner.safetensors", LearnerStateError, "does not hash"),
    ):
        run_dir = tmp_path / name
        import_start_point(earlier, run_dir, config)
        with (folder(run_dir) / name).open("ab") as handle:
            handle.write(b" ")
        with pytest.raises(error, match=message):
            make_loop(run_dir, config).run(1)
        assert manifests(run_dir) == {}
    gone = tmp_path / "gone"
    import_start_point(earlier, gone, config)
    (folder(gone) / "learner.safetensors").unlink()
    with pytest.raises(ConfigRefusedError, match="cannot be read"):
        make_loop(gone, config).run(1)


def test_another_config_in_place_of_the_earlier_one_is_refused(
    earlier: Path, tmp_path: Path
) -> None:
    config = branch(earlier)
    import_start_point(earlier, tmp_path, config)
    path = folder(tmp_path) / layout.CONFIG
    layout.write_json(path, tiny_config(epochs=1).raw)
    with pytest.raises(ConfigRefusedError, match="not the config start_from names"):
        make_loop(tmp_path, config).run(1)
    layout.write_json(path, {})
    with pytest.raises(ConfigRefusedError, match="the earlier run's config"):
        make_loop(tmp_path, config).run(1)


def test_the_import_is_repeatable_and_replaces_nothing(earlier: Path, tmp_path: Path) -> None:
    config = branch(earlier)
    assert import_start_point(earlier, tmp_path, config) == config.start_from
    assert import_start_point(earlier, tmp_path, config) == config.start_from
    raw = copy.deepcopy(config.raw)
    raw["start_from"] = describe(earlier, 1, "carried")
    with pytest.raises(StartPointError, match="already holds another start"):
        import_start_point(earlier, tmp_path, read_run_config(raw))
    raw["start_from"]["battle"] = "0" * 64
    with pytest.raises(StartPointError, match=r"start_from\.battle: not what"):
        import_start_point(earlier, tmp_path, read_run_config(raw))
    with pytest.raises(StartPointError, match="has no start_from"):
        import_start_point(earlier, tmp_path, tiny_config())


def test_nothing_is_copied_into_another_runs_directory(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    with pytest.raises(StartPointError, match="the directory of another run"):
        import_start_point(earlier, earlier, branch(earlier))
    assert not folder(earlier).exists()
    run_dir = tmp_path / "run"
    shutil.copytree(finished, run_dir)
    import_start_point(earlier, run_dir, branch(earlier))  # its own, already begun: a no-op
    assert manifests(run_dir) == manifests(finished)


def test_a_copy_without_the_older_rounds_games_is_enough(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    slim = tmp_path / "slim"
    shutil.copytree(earlier, slim)
    for generation in range(ROUND + 1):
        for path in layout.generation_dir(slim, generation).rglob("*"):
            name = path.relative_to(layout.generation_dir(slim, generation)).as_posix()
            if path.is_file() and layout.prunable(name) and f"learner-{ROUND}." not in name:
                path.unlink()
    assert describe(slim, ROUND, "carried") == describe(earlier, ROUND, "carried")
    with pytest.raises(StartPointError, match="no longer has the generation's learner state"):
        describe(slim, 1, "carried")


def test_two_branches_draw_the_same_games_under_their_own_names(earlier: Path) -> None:
    def shared(raw: dict[str, Any]) -> None:
        raw["seeds"]["games_key"] = "both"

    a, b = (branch(earlier, shared, key=key) for key in ("branch-a", "branch-b"))
    assert (a.games_key, a.run_key, b.games_key, b.run_key) == (
        "both",
        "branch-a",
        "both",
        "branch-b",
    )
    assert branch(earlier).games_key == "branch-a"

    def again(raw: dict[str, Any]) -> None:
        raw["seeds"]["games_key"] = tiny_config().run_key

    with pytest.raises(StartPointError, match="first games again"):
        check_settings(tiny_config(), branch(earlier, again))


@pytest.mark.parametrize("generation", [0, 4])
def test_only_a_trained_committed_generation_is_a_start(earlier: Path, generation: int) -> None:
    with pytest.raises(StartPointError, match="not a trained, committed one"):
        describe(earlier, generation, "carried")


def test_a_population_is_no_start(tmp_path: Path) -> None:
    layout.write_json(tmp_path / layout.CONFIG, sample("valid/population.json"))
    with pytest.raises(StartPointError, match="population"):
        describe(tmp_path, 1, "carried")


def test_generation_zero_with_other_records_is_not_resumed(earlier: Path, tmp_path: Path) -> None:
    config = branch(earlier)
    play(earlier, tmp_path, config, 0)
    path = layout.generation_dir(tmp_path, 0) / "records" / "battle.json"
    raw = layout.read_json(path)
    raw["lineage_id"] = "someone-else"
    layout.write_json(path, raw)
    reseal(tmp_path, 0)
    with pytest.raises(LoopError, match="not those of the earlier run"):
        make_loop(tmp_path, config).run(1)


def test_a_network_that_the_engine_data_writes_otherwise_is_refused(
    earlier: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = branch(earlier)
    import_start_point(earlier, tmp_path, config)
    monkeypatch.setattr("areneon_ml.loop.driver.checkpoint_id", lambda _data: "0" * 64)
    with pytest.raises(ConfigRefusedError, match="is not the checkpoint the config names"):
        make_loop(tmp_path, config).run(0)


# -- the learner state ---------------------------------------------------------------------------


def _adopt(earlier: Path, config: RunConfig, edit: Edit | None = None, **given: Any) -> None:
    source = layout.generation_dir(earlier, ROUND)
    tensors = (source / f"learner-{ROUND}.safetensors").read_bytes()
    sidecar = json.loads((source / f"learner-{ROUND}.json").read_text())
    if edit is not None:
        edit(sidecar)
    stated = {"run_config_hash": tiny_config().hash, "generation": ROUND, "optimiser": True}
    adopt_state(
        tiny_learner(config),
        tensors,
        jcs(sidecar),
        state_hash(tensors, sidecar),
        **{**stated, **given},
    )


def test_a_state_of_another_run_round_format_or_model_is_not_adopted(earlier: Path) -> None:
    _adopt(earlier, tiny_config())
    with pytest.raises(LearnerStateError, match="another run or generation"):
        _adopt(earlier, tiny_config(), generation=1)
    with pytest.raises(LearnerStateError, match="another run or generation"):
        _adopt(earlier, tiny_config(), run_config_hash="0" * 64)
    with pytest.raises(LearnerStateError, match="unsupported learner state format"):
        _adopt(earlier, tiny_config(), lambda sidecar: sidecar.update(schema_version=2))
    with pytest.raises(LearnerOptionsError):
        _adopt(earlier, edited_config(_inputs))


# -- provenance ----------------------------------------------------------------------------------


def test_the_ancestry_holds_the_earlier_run_up_to_the_round_and_no_further(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    graph = provenance_graph(finished)
    newest = committed(finished, 2)["checkpoints"]["battle"]
    ancestors = graph.ancestry(newest).checkpoints
    for generation in range(ROUND + 1):
        assert set(committed(earlier, generation)["checkpoints"].values()) <= ancestors
    assert not set(committed(earlier, ROUND + 1)["checkpoints"].values()) & ancestors
    assert graph.classify(newest, committed(earlier, 1)["checkpoints"]["battle"]).label == SEEN
    # What each set was played by is kept: none turns into an outside source.
    assert sources_registry(finished).items() >= sources_registry(earlier, last=ROUND).items()
    assert all(sources_registry(finished).values())
    export_provenance(finished, tmp_path / "out")
    assert len(list((tmp_path / "out" / "records").iterdir())) == 2 * (ROUND + 1 + 2)
    assert _warm_started(finished)
    assert not _warm_started(earlier)


def test_two_branches_can_be_compared_in_one_graph(
    earlier: Path, finished: Path, tmp_path: Path
) -> None:
    play(earlier, tmp_path, branch(earlier, _ppo(epochs=1), key="branch-b"), 1)
    # All that the check reads of a pair: where its run is and which two checkpoints it has.
    mine, theirs = (
        cast("Any", SimpleNamespace(run_dir=d, **committed(d, 1)["checkpoints"]))
        for d in (finished, tmp_path)
    )
    assert mine.battle != theirs.battle
    assert versus_relation(finished, mine, theirs)["label"] == RELATED_LABEL


def test_a_branch_of_a_branch_and_of_a_warm_started_run_keep_the_whole_ancestry(
    finished: Path, tmp_path: Path
) -> None:
    play(finished, tmp_path / "second", branch(finished, key="branch-c"), 1)
    assert len(provenance_inputs(tmp_path / "second")[0]) == 2 * (3 + 2 + 1)
    clone = clone_output(tmp_path / "clone")
    import_clone(clone, tmp_path / "warm")
    warm = warm_config(clone_ids(clone))
    make_loop(tmp_path / "warm", warm, FakePlayer(config=warm)).run(ROUND)
    play(tmp_path / "warm", tmp_path / "third", branch(tmp_path / "warm"), 1)
    registry = sources_registry(tmp_path / "third")
    assert registry["c" * 64] == []  # the teacher stays the one outside source
    assert sum(not generators for generators in registry.values()) == 1


def test_a_damaged_copy_is_found_when_the_ancestry_is_read(finished: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    shutil.copytree(finished, run_dir)
    (folder(run_dir) / "sources.json").write_bytes(b"{}")
    with pytest.raises(LoopError, match=r"start_from: .*registry differs"):
        provenance_graph(run_dir)


# -- native play ---------------------------------------------------------------------------------


def _native(run_dir: Path, **backend: Any) -> Path:
    config = edited_config(lambda raw: natively(raw, **backend))
    make_loop(run_dir, config, NativePlayer([2, 2, 2], config=config)).run(ROUND)
    return run_dir


def test_a_start_that_may_not_be_adopted_says_so_in_every_later_pair(tmp_path: Path) -> None:
    earlier = _native(tmp_path / "earlier")
    config = branch(earlier)
    import_start_point(earlier, tmp_path / "run", config)
    make_loop(tmp_path / "run", config, NativePlayer([0], config=config)).run(1)
    answer = adoption_answer(tmp_path / "run")
    assert answer["native"]
    assert not answer["adoptable"]
    (reason,) = [r for r in answer["reasons"] if r.startswith("the generation this run started")]
    assert "no tensor audit" in reason


def test_no_run_starts_from_a_tainted_round_or_a_copy_that_cannot_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    earlier = _native(tmp_path / "tainted")
    monkeypatch.setattr("areneon_ml.loop.driver.uncleared_taints", lambda _events: [1])
    with pytest.raises(StartPointError, match="uncleared taint"):
        describe(earlier, ROUND, "carried")
    lost = SimpleNamespace(lost=1)
    monkeypatch.setattr("areneon_ml.loop.start_point_import.known_events", lambda _dir: lost)
    with pytest.raises(StartPointError, match="lacks lines of its backend event log"):
        describe(earlier, ROUND, "carried")


def _arm(raw: dict[str, Any]) -> None:
    raw["experiment_arm"] = True


def test_only_an_experiment_arm_starts_from_a_provisional_engines_run(tmp_path: Path) -> None:
    def provisional(raw: dict[str, Any]) -> None:
        natively(raw, tier="provisional")
        _arm(raw)

    earlier, before = tmp_path / "earlier", edited_config(provisional)
    make_loop(earlier, before, NativePlayer([2, 2], config=before)).run(ROUND)
    config = branch(earlier)  # not an arm: refused by its reader, as the backends are the same
    import_start_point(earlier, tmp_path / "arm", config)
    make_loop(tmp_path / "arm", config, NativePlayer([0], config=config)).run(1)
    for generation in (0, 1):
        answer = adoption_answer(tmp_path / "arm", generation)
        assert not answer["adoptable"]
        assert any("provisional-tier" in reason for reason in answer["reasons"])
    # No pair of the arm leaves it as one to adopt, and the arm's own arms are no way round that.
    assert main(["provenance", "--run-dir", str(tmp_path / "arm"), "--out", str(tmp_path / "o")])
    again = branch(tmp_path / "arm", key="branch-c", generation=1)
    import_start_point(tmp_path / "arm", tmp_path / "second", again)
    make_loop(tmp_path / "second", again, NativePlayer([0], config=again)).run(0)
    assert not adoption_answer(tmp_path / "second")["adoptable"]


# -- the commands --------------------------------------------------------------------------------


def test_the_commands_print_the_block_and_copy_the_start(
    earlier: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    where = ["--earlier-run-dir", str(earlier)]
    assert main(["start-point", *where, "--generation", str(ROUND), "--fresh-optimiser"]) == 0
    printed = json.loads(capsys.readouterr().out)
    config = branch(earlier, optimiser="fresh")
    assert printed == {"start_from": dict(config.start_from or {})}
    path = tmp_path / "config.json"
    path.write_bytes(jcs(config.raw))
    copied = ["import-start-point", *where, "--run-dir", str(tmp_path / "run")]
    assert main([*copied, "--config", str(path)]) == 0
    assert (folder(tmp_path / "run") / "provenance.json").is_file()
    assert main(["start-point", *where, "--generation", "9"]) == EXIT_REFUSED
    assert "not a trained, committed one" in capsys.readouterr().err
