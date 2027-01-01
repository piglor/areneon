"""The TrainingRunConfig reader (ADR-010 §5): the contract, then what the profile cannot say."""

from __future__ import annotations

import json
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner.config import RunConfigError, read_run_config
from areneon_ml.regulation import ACTIVE_OPEN_FORMAT

from tests.ml.model.support import SAMPLES

CONFIGS = SAMPLES / "training-run-config"


def raw(name: str = "valid/tiny.json") -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((CONFIGS / name).read_text())
    return loaded


def test_the_tiny_sample_is_read_with_every_real_value_exact() -> None:
    config = read_run_config(raw())
    assert (config.lineage_id, config.run_key, config.device, config.threads) == (
        "tiny-main",
        "tiny-run",
        "cpu",
        1,
    )
    assert (config.init_preview, config.init_battle, config.learner_seed) == (11, 12, 13)
    ppo = config.ppo
    assert (ppo.epochs, ppo.minibatch_size) == (2, 16)
    assert ppo.learning_rate == 0.001
    assert (ppo.discount, ppo.gae_lambda, ppo.clip) == (1.0, 0.95, 0.2)
    assert (ppo.value_coef, ppo.entropy_coef, ppo.max_grad_norm) == (0.5, 0.01, 0.5)
    assert (ppo.adam_beta1, ppo.adam_beta2, ppo.adam_eps) == (0.9, 0.999, 1e-8)
    assert ppo.normalize_advantages is True
    gen = config.generation
    assert (gen.games, gen.max_turns, gen.n_parallel, gen.max_line_bytes) == (4, 6, 2, 4_000_000)
    assert (gen.preview_ms, gen.battle_ms, gen.handshake_timeout_ms) == (30000, 30000, 60000)
    assert gen.excluded_abilities == ("Illusion",)
    assert [(b.actor, b.policy_id, b.games) for b in gen.baselines] == [
        ("random-legal", "random-legal@tiny", 2)
    ]
    assert config.model.d_model == 16
    assert config.model.encoder.max_picks == 4
    # the sample is read as it is: the frozen sample format, not the active one
    assert config.format_id == raw()["format_id"]


def test_the_hash_is_the_sha256_of_the_jcs_bytes_and_ignores_key_order() -> None:
    config = read_run_config(raw())
    assert config.hash == sha256_hex(jcs(raw()))
    assert read_run_config(dict(reversed(raw().items()))).hash == config.hash
    other = raw()
    other["ppo"]["epochs"] += 1
    assert read_run_config(other).hash != config.hash


def test_a_run_may_name_a_team_dataset_and_the_default_names_none() -> None:
    assert read_run_config(raw()).team_dataset is False
    named = read_run_config(raw("valid/team-dataset.json"))
    assert named.team_dataset is True
    assert named.raw["team_dataset"]["path"] == ".tmp/datasets/train-v1"
    assert named.hash != read_run_config(raw()).hash


def test_the_committed_run_configs_are_valid() -> None:
    files = sorted((SAMPLES.parents[2] / "config/training").glob("*.json"))
    assert files
    for file in files:
        config = read_run_config(json.loads(file.read_text()))
        assert config.team_dataset is True
        assert {b.actor for b in config.generation.baselines} == {"random-legal", "actor-rule"}


def test_a_run_may_start_from_a_stored_generation_and_the_default_does_not() -> None:
    assert read_run_config(raw()).start_from is None
    carried = read_run_config(raw("valid/start-from.json"))
    fresh = read_run_config(raw("valid/start-from-fresh-optimiser.json"))
    assert carried.start_from is not None
    assert carried.start_from["optimiser"] == "carried"
    assert len({carried.hash, fresh.hash, read_run_config(raw()).hash}) == 3


def test_the_value_warm_up_sample_reads_and_hashes_apart() -> None:
    config = read_run_config(raw("valid/value-warmup.json"))
    assert config.ppo.value_warmup == 2
    assert config.hash != read_run_config(raw("valid/warm-start.json")).hash


def test_the_anchor_samples_read_and_hash_apart() -> None:
    constant = read_run_config(raw("valid/anchor-constant.json"))
    linear = read_run_config(raw("valid/anchor-linear.json"))
    assert constant.ppo.anchor is not None
    assert constant.ppo.anchor.schedule is None
    assert linear.ppo.anchor is not None
    assert linear.ppo.anchor.schedule is not None
    assert linear.ppo.value_warmup == 2
    assert (
        len({constant.hash, linear.hash, read_run_config(raw("valid/warm-start.json")).hash}) == 3
    )


def test_damage_aware_is_a_scripted_baseline_beside_the_others() -> None:
    config = read_run_config(raw("valid/damage-aware.json"))
    assert [b.actor for b in config.generation.baselines] == [
        "random-legal",
        "actor-rule",
        "damage-aware",
    ]
    assert config.hash != read_run_config(raw()).hash


def test_cuda_graphs_is_off_unless_the_learner_block_turns_it_on() -> None:
    assert read_run_config(raw()).cuda_graphs is False
    graphed = read_run_config(raw("valid/learner-cuda-graphs.json"))
    assert graphed.cuda_graphs is True
    assert graphed.device == "cuda"


def test_an_older_pair_plays_only_when_the_config_says_so() -> None:
    assert read_run_config(raw()).ppo.rounds_behind == 0
    behind = read_run_config(raw("valid/rounds-behind.json"))
    assert behind.ppo.rounds_behind == 1
    assert behind.hash != read_run_config(raw()).hash


def test_no_baselines_is_a_valid_run() -> None:
    assert read_run_config(raw("valid/no-baselines.json")).generation.baselines == ()


READER_INVALID = sorted(p.name for p in (CONFIGS / "reader-invalid").iterdir())
INVALID = sorted(p.name for p in (CONFIGS / "invalid").iterdir())


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("heads-do-not-divide-width.json", "multiple of n_heads"),
        ("picks-exceed-team.json", "max_picks cannot exceed max_team"),
        ("duplicate-baseline.json", "may be listed once"),
        ("warm-start-same-id.json", "one checkpoint for both roles"),
        ("rounds-behind-population.json", r"rounds_behind cannot be combined with a population"),
        (
            "rounds-behind-shared-trunk.json",
            r"rounds_behind cannot be combined with model\.options.shared_trunk",
        ),
        ("rounds-behind-start-from.json", r"rounds_behind cannot be combined with start_from"),
        ("rounds-behind-warm-start.json", r"rounds_behind cannot be combined with warm_start"),
        ("same-games-no-start.json", r"seeds\.games_key needs start_from"),
        ("start-from-same-id.json", "start_from: names one checkpoint for both roles"),
        ("start-from-warm-start.json", "start_from: cannot be combined with warm_start"),
        ("start-from-population.json", "start_from: cannot be combined with a population"),
        ("value-warmup-no-warm-start.json", "needs warm_start"),
        ("anchor-no-warm-start.json", "ppo.anchor needs warm_start"),
        ("imitation-no-warm-start.json", r"ppo\.imitation needs warm_start"),
        ("anchor-threatened-features-1.json", "needs candidate_features of probe-damage/2"),
        ("anchor-threatened-no-features.json", "needs candidate_features of probe-damage/2"),
        ("anchor-zero-kl.json", "needs ppo.anchor.threatened"),
        ("play-temperature-default.json", "is the default"),
        ("inference-above-parallel.json", "cannot exceed generation.n_parallel"),
        ("inference-population.json", "cannot be combined with a population"),
        ("inference-search-labels.json", "cannot be combined with generation.search_labels"),
        ("shared-trunk-warm-start.json", "shared_trunk cannot be combined"),
        ("population-shares-sum.json", "must sum to 1000000"),
        ("population-roots-exceed-members.json", "min_roots cannot exceed members"),
        ("population-past-over-pool.json", "cannot exceed past_pool.max_size"),
        ("population-bound-excludes-start.json", "explore.bounds.learning_rate_micro must contain"),
        ("population-share-bound-excludes-start.json", "explore.bounds.ladder_ppm must contain"),
        ("population-override-outside-bound.json", "explore.bounds.epochs must contain"),
        ("population-target-kl-bound-unset.json", "needs ppo.target_kl_micro"),
        ("population-member-ppo-unsorted.json", "sorted by member and unique"),
        ("population-member-ppo-duplicate.json", "sorted by member and unique"),
        ("population-member-ppo-out-of-range.json", "at or above members"),
        ("population-warm-start-both.json", "would give every member the same pair"),
        ("potential-search-distill.json", "ppo.shaping cannot be combined with ppo.search_distill"),
        ("aux-moves-no-head.json", "ppo.aux_moves needs model.options.aux_move_head"),
        ("aux-move-head-no-term.json", "head nothing trains"),
        (
            "aux-opponent-no-heads.json",
            r"ppo\.aux_opponent needs model\.options\.aux_opponent_heads",
        ),
        ("aux-opponent-heads-no-term.json", "heads nothing trains"),
        ("aux-opponent-empty.json", "at least one of action_micro"),
        ("native-backend-provisional-format-2.json", "needs experiment_arm"),
        ("candidate-features-sheet-alone.json", "needs the opponent_sheet encoder option"),
        ("native-backend-probe-without-features.json", "needs the candidate_features"),
        ("native-backend-probe-alone.json", "battle-native entry comes first"),
        ("native-backend-probe-first.json", "battle-native entry comes first"),
        ("native-backend-two-battles.json", "one probe-native entry may follow"),
        ("sheet-regimes-same-format.json", "open_format must be another format"),
        ("sheet-regimes-belief-source.json", "closed_sheet_source belief is accepted once"),
        ("sheet-regimes-population.json", "cannot be combined with a population"),
        ("sheet-regimes-opponent-sheet.json", "cannot be combined with the opponent_sheet"),
        ("public-teams-no-dataset.json", "public_teams: needs a team_dataset"),
        ("public-teams-population.json", "public_teams: cannot be combined with a population"),
        ("public-teams-search-labels.json", "public_teams: cannot be combined with generation"),
        ("public-teams-weights-unsorted.json", "sorted by source_id and unique"),
        ("public-teams-weights-repeated.json", "sorted by source_id and unique"),
        ("learner-cuda-graphs-cpu.json", r"learner\.cuda_graphs needs learner\.device cuda"),
        ("learner-cuda-graphs-population.json", "cuda_graphs cannot be combined with a population"),
    ],
)
def test_the_reader_rules_the_profile_cannot_say(name: str, message: str) -> None:
    assert name in READER_INVALID
    with pytest.raises(RunConfigError, match=message):
        read_run_config(raw(f"reader-invalid/{name}"))


def test_every_reader_invalid_sample_is_checked_above() -> None:
    assert len(READER_INVALID) == 66


@pytest.mark.parametrize("name", INVALID)
def test_a_record_the_schema_refuses_is_refused(name: str) -> None:
    with pytest.raises(RunConfigError, match="training-run-config"):
        read_run_config(raw(f"invalid/{name}"))


def test_a_warm_start_is_optional_two_ids_and_part_of_the_hash() -> None:
    plain = read_run_config(raw())
    assert plain.warm_start is None
    warm = read_run_config(raw("valid/warm-start.json"))
    assert dict(warm.warm_start or {}) == {"preview": "a" * 64, "battle": "b" * 64}
    assert warm.hash != plain.hash


def test_the_kl_target_is_optional_and_divided_once() -> None:
    assert read_run_config(raw()).ppo.target_kl is None
    with_target = raw("valid/target-kl.json")
    config = read_run_config(with_target)
    assert with_target["ppo"]["target_kl_micro"] == 20000
    assert config.ppo.target_kl == 0.02
    assert config.hash != read_run_config(raw()).hash
    with pytest.raises(RunConfigError):
        read_run_config(raw("invalid/zero-target-kl.json"))


def test_model_options_are_optional() -> None:
    plain = read_run_config(raw())
    assert plain.model.options == ()
    assert plain.model.encoder.options == ()
    config = read_run_config(raw("valid/empty-options.json"))
    assert config.model.options == ()
    assert config.model.encoder.options == ()
    assert config.hash != plain.hash  # another record, another hash; the encoder is the same
    for name in ("unknown-model-option", "unknown-encoder-option"):
        with pytest.raises(RunConfigError):
            read_run_config(raw(f"invalid/{name}.json"))


def test_the_candidate_matchup_encoder_option_is_read_and_only_true_is_a_value() -> None:
    config = read_run_config(raw("valid/candidate-matchup.json"))
    assert config.model.encoder.options == (("candidate_matchup", True),)
    assert config.model.layout_changing
    assert config.hash != read_run_config(raw()).hash
    with pytest.raises(RunConfigError):
        read_run_config(raw("invalid/candidate-matchup-false.json"))


# ADR-021: ``population`` is optional; absent keeps today's record, bytes and hash.
TINY_HASH = "853e9e39b7ed10ee57224d43d247e309da5819d713951cbbade42d0556aade16"


def test_a_config_without_population_keeps_its_bytes_and_hash() -> None:
    config = read_run_config(raw())
    assert config.population is False
    assert "population" not in config.raw
    assert config.hash == sha256_hex(jcs(raw()))
    assert config.hash == TINY_HASH


@pytest.mark.parametrize(
    "name",
    [
        "population.json",
        "population-single.json",
        "population-member-ppo-exploiters.json",
        "population-warm-start-battle-only.json",
        "imitation-population.json",
    ],
)
def test_the_population_samples_are_read_and_hash_apart(name: str) -> None:
    config = read_run_config(raw(f"valid/{name}"))
    assert config.population is True
    assert config.hash != read_run_config(raw()).hash
    assert config.raw["population"]["members"] in (1, 4)


def mixed(source: str, option: bool) -> dict[str, Any]:
    body = raw()
    body["sheet_regimes"] = {
        "open_format": ACTIVE_OPEN_FORMAT,
        "closed_share_ppm": 500000,
        "open_only_generations": 1,
        "closed_sheet_source": source,
    }
    if option:
        body["model"]["encoder"]["options"] = {
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": "c" * 64}
        }
    return body


def test_the_belief_is_the_closed_sheet_source_with_the_option_that_names_it() -> None:
    config = read_run_config(mixed("belief", True))
    assert config.sheet_regimes is not None
    assert config.sheet_regimes.closed_sheet_source == "belief"


def test_the_belief_needs_the_option_and_the_option_needs_the_belief() -> None:
    with pytest.raises(RunConfigError, match="names the belief source"):
        read_run_config(mixed("belief", False))
    with pytest.raises(RunConfigError, match="unless closed_sheet_source is belief"):
        read_run_config(mixed("revealed-only/1", True))
    assert read_run_config(mixed("revealed-only/1", False)).sheet_regimes is not None


def with_owner_teams(name: str = "public-teams", **change: Any) -> dict[str, Any]:
    """No committed sample carries the private label, so these are made here (TS alike)."""
    pool = {
        "data_class": "private",
        "snapshot_hash": "a" * 64,
        "pool_commitment": "b" * 64,
        "share_permille": 150,
    }
    return {
        **raw(f"valid/{name}.json"),
        "lineage_id": "private-one",
        "private_pool": pool,
        **change,
    }


def test_the_owners_teams_need_a_private_lineage() -> None:
    assert read_run_config(with_owner_teams()).raw["private_pool"]["share_permille"] == 150
    with pytest.raises(RunConfigError, match="the lineage_id of such a run starts with private-"):
        read_run_config(with_owner_teams(lineage_id="one"))


def test_the_owners_teams_and_the_public_ones_share_the_seats() -> None:
    body = with_owner_teams()
    body["private_pool"]["share_permille"] = 700
    assert read_run_config(body).raw["public_teams"]["share_permille"] == 300
    body["private_pool"]["share_permille"] = 701
    with pytest.raises(RunConfigError, match="the shares together are above 1000"):
        read_run_config(body)
    body["private_pool"] = {**body["private_pool"], "data_class": "synthetic"}
    with pytest.raises(RunConfigError):
        read_run_config(body)


def test_the_owners_teams_are_refused_where_the_other_plans_draw() -> None:
    dataset = raw("valid/public-teams.json")["team_dataset"]
    for body, message in (
        (with_owner_teams("tiny"), "private_pool: needs a team_dataset"),
        (with_owner_teams("population", team_dataset=dataset), "private_pool: cannot be combined"),
        (with_owner_teams("search-distill"), "cannot be combined with generation.search_labels"),
    ):
        with pytest.raises(RunConfigError, match=message):
            read_run_config(body)
