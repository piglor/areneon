"""The LeagueRunRecord reader and the league seed check (ADR-009 §3)."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop.league import (
    LeagueRecordError,
    calibration_game_seed,
    check_generation_plan,
    league_game_seed,
    read_any_league_run_record,
    read_league_run_record,
    read_league_run_record_v2,
)

from tests.ml.learner.support import tiny_config
from tests.ml.loop.support import league_files
from tests.ml.model.support import SAMPLES

RECORDS = SAMPLES / "league-run-record"


def raw(name: str = "valid/tiny.json") -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((RECORDS / name).read_text())
    return loaded


# The pinned vector of ``league-seed/1`` is the TS test's: the same numbers, so the two
# languages derive one seed from one run key, generation and game index.
@pytest.mark.parametrize(
    ("run_key", "generation", "game", "seed"),
    [
        ("tiny-run", 1, 0, "sodium,b73e6191281f92d07753d42296dfb7c0"),
        ("tiny-run", 1, 5, "sodium,cb9117ffd3513b4158002651bc9692bb"),
        ("tiny-run", 2, 0, "sodium,bbbfbe1e69918c198699250e57ea85cf"),
        ("league-main", 7, 31, "sodium,ae40cd0b66b292755d3fb44100de3cec"),
    ],
)
def test_the_seed_reproduces_the_pinned_vector(
    run_key: str, generation: int, game: int, seed: str
) -> None:
    assert league_game_seed(run_key, generation, game) == seed


@pytest.mark.parametrize(
    ("pair", "seed"),
    [
        (0, "sodium,9c05e4913a482ba96e65556eb8e8fbd6"),
        (5, "sodium,f8600e1f06967b6cbbaaf2f75c5d9471"),
    ],
)
def test_the_calibration_seed_is_league_seed_at_generation_zero(pair: int, seed: str) -> None:
    # The same vectors as the TS calibrationGameStreams test (generation 0 of league-seed/1).
    assert calibration_game_seed("tiny-run", pair) == seed
    with pytest.raises(ValueError, match="counts from"):
        calibration_game_seed("tiny-run", -1)


@pytest.mark.parametrize(("generation", "game"), [(0, 0), (1, -1)])
def test_an_index_out_of_range_is_refused(generation: int, game: int) -> None:
    with pytest.raises(ValueError, match="counts from"):
        league_game_seed("a", generation, game)


def test_the_valid_samples_are_read_and_the_hash_is_the_configs() -> None:
    record = read_league_run_record(raw(), tiny_config())
    assert (record.run_id, record.generation, record.games, record.played) == ("tiny-run", 1, 6, 5)
    assert record.opponents[1] == ("random-legal@tiny", 2)
    assert read_league_run_record(raw("valid/self-play-only.json"), tiny_config()).forfeits == 0
    assert record.forfeit_causes == (("crash", 1),)
    assert (
        read_league_run_record(raw("valid/self-play-only.json"), tiny_config()).forfeit_causes == ()
    )
    mixed = read_league_run_record(raw("valid/mixed-causes.json"), tiny_config())
    assert mixed.forfeit_causes == (("crash", 1), ("latency_overrun", 2))


def damage_config() -> Any:
    return read_run_config(
        json.loads((SAMPLES / "training-run-config/valid/damage-aware.json").read_text())
    )


def damage_record() -> dict[str, Any]:
    """The damage-aware sample, tied to the damage-aware config sample (two baseline games)."""
    record = raw("valid/damage-aware.json")
    record["run_config_hash"] = damage_config().hash
    record["baselines"][0]["games"] = 2
    record["games"] = 8
    record["played"] = 7
    record["episodes"] = 14
    record["opponents"][0]["games"] = 2
    return record


def test_a_damage_aware_baseline_entry_is_read_and_others_have_none() -> None:
    record = read_league_run_record(damage_record(), damage_config())
    (entry,) = record.raw["baselines"]
    assert (entry["policy_id"], entry["games"], entry["counts"]["queries"]) == (
        "damage-aware@v1",
        2,
        410,
    )
    assert "baselines" not in raw()


def test_baselines_must_match_the_configs_damage_aware_entries() -> None:
    missing = damage_record()
    del missing["baselines"]
    with pytest.raises(LeagueRecordError, match="exactly the config's damage-aware"):
        read_league_run_record(missing, damage_config())
    # The reverse: a record that carries baselines for a config that lists none.
    with pytest.raises(LeagueRecordError, match="exactly the config's damage-aware"):
        read_league_run_record(raw("valid/damage-aware.json"), tiny_config())


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("counts-disagree.json", r"played \+ forfeits"),
        ("episodes-not-two-per-game.json", "two per played game"),
        ("unsorted-opponents.json", "sorted by opponent_policy_id"),
        ("duplicate-opponent.json", "sorted by opponent_policy_id"),
        ("opponents-do-not-sum.json", "must sum to games"),
        ("causes-do-not-sum.json", "causes' counts must sum to forfeits"),
        ("unsorted-causes.json", "forfeit_causes must be sorted"),
        ("duplicate-cause.json", "forfeit_causes must be sorted"),
        ("baselines-unsorted.json", "baselines must be sorted"),
        ("baseline-duplicate.json", "baselines must be sorted"),
        ("baseline-games-disagree.json", "baseline's games must equal"),
        ("baseline-not-an-opponent.json", "baseline's games must equal"),
        ("baseline-probe-runs-exceed-queries.json", "cannot exceed its queries"),
        ("baseline-unsupported-exceed-queries.json", "cannot exceed its queries"),
        ("baseline-refusals-exceed-queries.json", "cannot exceed its queries"),
        ("baseline-decisions-exceed.json", "cannot exceed its decisions"),
    ],
)
def test_the_reader_rules_the_profile_cannot_say(name: str, message: str) -> None:
    assert name in {p.name for p in (RECORDS / "reader-invalid").iterdir()}
    with pytest.raises(LeagueRecordError, match=message):
        read_league_run_record(raw(f"reader-invalid/{name}"), tiny_config())


def test_every_reader_invalid_sample_is_checked_above() -> None:
    # 16 here, the three mixed-format samples in tests/ml/loop/test_sheet_regimes.py and the twelve
    # native-count samples below
    assert len(list((RECORDS / "reader-invalid").iterdir())) == 31


@pytest.mark.parametrize("name", sorted(p.name for p in (RECORDS / "invalid").iterdir()))
def test_a_record_the_schema_refuses_is_refused(name: str) -> None:
    with pytest.raises(LeagueRecordError, match="league-run-record"):
        read_league_run_record(raw(f"invalid/{name}"), tiny_config())


def test_a_record_of_another_run_or_config_is_refused() -> None:
    other_run = raw() | {"run_id": "other"}
    with pytest.raises(LeagueRecordError, match="run key"):
        read_league_run_record(other_run, tiny_config())
    other_config = raw() | {"run_config_hash": "0" * 64}
    with pytest.raises(LeagueRecordError, match="config's hash"):
        read_league_run_record(other_config, tiny_config())


def test_the_plan_of_a_generation_must_carry_the_run_keys_seeds(tmp_path: Path) -> None:
    config = tiny_config()
    plan, record_json = league_files(config, 3, "policy:" + "a" * 64)
    record = read_league_run_record(record_json, config)
    check_generation_plan(record, plan, config)

    wrong_seed = copy.deepcopy(plan)
    wrong_seed[1]["seed"] = league_game_seed(config.run_key, 3, 0)
    record_json["plan_hash"] = sha256_hex(jcs(wrong_seed))
    with pytest.raises(LeagueRecordError, match="game 1 does not carry the seed"):
        check_generation_plan(read_league_run_record(record_json, config), wrong_seed, config)

    with pytest.raises(LeagueRecordError, match="plan_hash"):
        check_generation_plan(record, wrong_seed, config)
    with pytest.raises(LeagueRecordError, match="not a list"):
        check_generation_plan(record, {}, config)

    short = plan[:1]
    short_json = record_json | {"plan_hash": sha256_hex(jcs(short))}
    with pytest.raises(LeagueRecordError, match="number of games"):
        check_generation_plan(read_league_run_record(short_json, config), short, config)

    not_entry = ["x", "y"]
    odd = record_json | {"plan_hash": sha256_hex(jcs(not_entry))}
    with pytest.raises(LeagueRecordError, match="game 0 does not carry"):
        check_generation_plan(read_league_run_record(odd, config), not_entry, config)


# ADR-021 section 8: LeagueRunRecord version 2, one entry per member and exploiter seat.
RECORDS_2 = SAMPLES / "league-run-record-2"


def raw2(name: str = "valid/population.json") -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((RECORDS_2 / name).read_text())
    return loaded


def population_config(members: int = 2, exploiters: int = 1) -> Any:
    """The population sample config, edited to the record samples' members and exploiters."""
    sample = json.loads((SAMPLES / "training-run-config/valid/population.json").read_text())
    sample["population"]["members"] = members
    sample["population"]["exploiters"] = exploiters
    return read_run_config(sample)


def single_config() -> Any:
    return read_run_config(
        json.loads((SAMPLES / "training-run-config/valid/population-single.json").read_text())
    )


def test_the_valid_version_2_samples_are_read() -> None:
    record = read_league_run_record_v2(raw2(), population_config())
    assert (record.generation, record.games, record.played, record.episodes) == (3, 10, 8, 16)
    assert [m.member for m in record.members] == ["m0", "m1", "x0"]
    assert record.members[0].opponents[1] == ("policy:" + "a" * 64, 2)
    assert [m.episodes for m in record.members] == [7, 7, 1]
    assert record.copy_decision_hash == "e" * 64
    assert record.forfeit_causes == (("crash", 1), ("latency_overrun", 1))
    single = read_league_run_record_v2(raw2("valid/single-member.json"), single_config())
    assert single.copy_decision_hash is None
    assert single.forfeit_causes == ()


def test_the_dispatcher_reads_both_versions_and_refuses_another() -> None:
    assert read_any_league_run_record(raw(), tiny_config()).games == 6
    assert read_any_league_run_record(raw2(), population_config()).games == 10
    for bad in (None, 3, {}, {"schema_version": 3}):
        with pytest.raises(LeagueRecordError, match="schema_version 1 or 2"):
            read_any_league_run_record(bad, tiny_config())
    with pytest.raises(LeagueRecordError, match="league-run-record"):
        read_league_run_record(raw2(), tiny_config())
    with pytest.raises(LeagueRecordError, match="league-run-record-2"):
        read_league_run_record_v2(raw(), population_config())


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("duplicate-member", "members must be sorted"),
        ("member-baseline-decisions-exceed", "cannot exceed its decisions"),
        ("member-baseline-games-disagree", "baseline's games must equal"),
        ("member-baseline-not-an-opponent", "baseline's games must equal"),
        ("member-baseline-probe-runs-exceed-queries", "cannot exceed its queries"),
        ("member-baselines-unsorted", "baselines must be sorted"),
        ("member-causes-do-not-sum", "must sum to forfeits"),
        ("member-causes-missing", "must be present with forfeits"),
        ("member-causes-unsorted", "forfeit_causes must be sorted by cause"),
        ("member-causes-without-forfeits", "must be absent without forfeits"),
        ("member-counts-disagree", r"played \+ forfeits must equal games"),
        ("member-duplicate-opponent", "opponents must be sorted"),
        ("member-episodes-disagree", "played self-play games"),
        ("member-episodes-ignore-self-play", "played self-play games"),
        ("member-opponents-games-do-not-sum", "games must sum to its games"),
        ("member-opponents-played-do-not-sum", "played counts must sum"),
        ("member-opponents-unsorted", "opponents must be sorted"),
        ("members-unsorted", "members must be sorted"),
        ("members-unsorted-numeric", "members must be sorted"),
        ("opponent-member-unknown", "names a member the record does not hold"),
        ("opponent-played-exceeds-games", "played cannot exceed its games"),
        ("opponent-policy-is-not-the-members", "pair_policy_id"),
        ("self-entry-wrong-policy", "pair_policy_id"),
        ("symmetry-games-differ", "about each other must agree"),
        ("symmetry-missing", "about each other must agree"),
        ("symmetry-played-differ", "about each other must agree"),
        ("total-cause-above-members-sum", "between the largest member count"),
        ("total-cause-not-a-members", "between the largest member count"),
        ("total-causes-do-not-sum", "the record's forfeit causes' counts must sum"),
        ("total-causes-missing", "the record's forfeit_causes must be present"),
        ("total-causes-without-forfeits", "the record's forfeit_causes must be absent"),
        ("total-counts-disagree", r"the record's played \+ forfeits"),
        ("total-episodes-differs", "the record's episodes"),
        ("total-games-differs", "count distinct games"),
        ("total-games-is-the-members-sum", "count distinct games"),
        ("total-played-differs", "count distinct games"),
    ],
)
def test_the_version_2_reader_rules_the_profile_cannot_say(name: str, message: str) -> None:
    with pytest.raises(LeagueRecordError, match=message):
        read_league_run_record_v2(raw2(f"reader-invalid/{name}.json"), population_config())


def test_every_version_2_reader_invalid_sample_is_checked_above() -> None:
    assert len(list((RECORDS_2 / "reader-invalid").iterdir())) == 36


@pytest.mark.parametrize("name", sorted(p.name for p in (RECORDS_2 / "invalid").iterdir()))
def test_a_version_2_record_the_schema_refuses_is_refused(name: str) -> None:
    with pytest.raises(LeagueRecordError, match="league-run-record-2"):
        read_league_run_record_v2(raw2(f"invalid/{name}"), population_config())


def test_a_version_2_record_belongs_to_its_config() -> None:
    with pytest.raises(LeagueRecordError, match="run key"):
        read_league_run_record_v2(raw2() | {"run_id": "other"}, population_config())
    with pytest.raises(LeagueRecordError, match="config's hash"):
        read_league_run_record_v2(raw2() | {"run_config_hash": "0" * 64}, population_config())
    with pytest.raises(LeagueRecordError, match="has a population"):
        read_league_run_record_v2(
            raw2(), dataclasses.replace(tiny_config(), hash=population_config().hash)
        )
    fitted = population_config().hash
    more = dataclasses.replace(population_config(members=3), hash=fitted)
    with pytest.raises(LeagueRecordError, match=r"population\.members"):
        read_league_run_record_v2(raw2(), more)
    none = dataclasses.replace(population_config(exploiters=0), hash=fitted)
    with pytest.raises(LeagueRecordError, match=r"population\.exploiters"):
        read_league_run_record_v2(raw2(), none)
    gap = json.loads(json.dumps(raw2()).replace('"m1"', '"m3"'))
    with pytest.raises(LeagueRecordError, match="without gaps"):
        read_league_run_record_v2(gap, population_config())


# ADR-032 / ADR-031 erratum E31.1: the native counts, present exactly for a config with a
# native backend.
def native_config() -> Any:
    return read_run_config(
        json.loads((SAMPLES / "training-run-config/valid/native-backend-arm.json").read_text())
    )


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("native-games-do-not-sum.json", r"native_games \+ routed_games must equal games"),
        (
            "skips-do-not-sum.json",
            r"played \+ forfeits \+ reader_capacity_skips must equal games",
        ),
        (
            "refused-skips-do-not-sum.json",
            r"played \+ forfeits \+ refused_choice_skips must equal games",
        ),
        (
            "refused-skips-exceed-native.json",
            "refused_choice_skips cannot exceed native_games",
        ),
        ("native-shadow-exceeds-native.json", "shadow_games cannot exceed native_games"),
        ("native-divergences-exceed-shadow.json", "divergences cannot exceed shadow_games"),
        (
            "native-unadmitted-exceeds-native.json",
            "unadmitted_pair_games cannot exceed native_games",
        ),
        ("native-shadow-unadmitted-exceeds.json", "shadow_unadmitted_games cannot exceed"),
        ("native-sum-below-games.json", "unadmitted_pair_sum must be at least"),
        ("native-sum-without-games.json", "and 0 exactly when that is 0"),
    ],
)
def test_the_native_count_rules(name: str, message: str) -> None:
    with pytest.raises(LeagueRecordError, match=message):
        read_league_run_record(raw(f"reader-invalid/{name}"), native_config())


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("native-exposure-max-wrong.json", "max_expected_contaminated must be ceil"),
        (
            "native-exposure-half.json",
            "exposure_p_bound_ppb and max_expected_contaminated come together",
        ),
    ],
)
def test_the_bounded_exposure_rules(name: str, message: str) -> None:
    with pytest.raises(LeagueRecordError, match=message):
        read_league_run_record(raw(f"reader-invalid/{name}"), native_config())


def test_the_bounded_exposure_sample_reads() -> None:
    record = read_league_run_record(raw("valid/native-exposure.json"), native_config())
    assert record.native is not None
    assert record.native["max_expected_contaminated"] == 1
    assert record.native["exposure_p_bound_ppb"] == 150_000_000


def test_the_native_sample_reads_with_the_native_config_only() -> None:
    config = native_config()
    record = read_league_run_record(raw("valid/native.json"), config)
    assert record.native is not None
    assert record.native["native_games"] + record.native["routed_games"] == record.games
    with pytest.raises(LeagueRecordError, match="exist exactly for a config with a native"):
        read_league_run_record(raw("valid/native.json"), tiny_config())
    plain = raw() | {"run_config_hash": config.hash}
    with pytest.raises(LeagueRecordError, match="exist exactly for a config with a native"):
        read_league_run_record(plain, config)


def test_a_record_without_native_counts_reads_as_before() -> None:
    assert read_league_run_record(raw(), tiny_config()).native is None


@pytest.mark.parametrize("p_bound", [1, 150_000_000, 333_333_334, 500_000_000, 1_000_000_000])
@pytest.mark.parametrize("native_games", range(7))
def test_the_bounded_exposure_maximum_across_native_game_counts(
    native_games: int, p_bound: int
) -> None:
    """ceil(native_games x p / 10^9) is accepted for every split of six games, and only it."""
    sample = raw("valid/native-exposure.json")
    exact = -(-native_games * p_bound // 1_000_000_000)

    def with_max(value: int) -> dict[str, Any]:
        native = dict(sample["native"])
        native.update(
            native_games=native_games,
            routed_games=sample["games"] - native_games,
            shadow_games=0,
            divergences=0,
            unadmitted_pair_games=0,
            unadmitted_pair_sum=0,
            shadow_unadmitted_games=0,
            exposure_p_bound_ppb=p_bound,
            max_expected_contaminated=value,
        )
        return sample | {"native": native}

    record = read_league_run_record(with_max(exact), native_config())
    assert record.native is not None
    assert record.native["max_expected_contaminated"] == exact
    for wrong in {exact + 1, max(exact - 1, 0)} - {exact}:
        with pytest.raises(LeagueRecordError, match="max_expected_contaminated must be ceil"):
            read_league_run_record(with_max(wrong), native_config())


# Games the native host skipped for a reader capacity refusal: neither played nor forfeited.
def with_skips(skips: int) -> dict[str, Any]:
    sample = raw("valid/native.json")
    played = sample["played"] - skips
    return sample | {"played": played, "episodes": 2 * played, "reader_capacity_skips": skips}


def test_games_skipped_for_a_reader_capacity_refusal_are_counted_apart() -> None:
    sample = read_league_run_record(raw("valid/native-skipped.json"), native_config())
    assert (sample.played, sample.forfeits, sample.reader_capacity_skips) == (4, 1, 1)
    record = read_league_run_record(with_skips(1), native_config())
    assert record.reader_capacity_skips == 1
    assert record.played + record.forfeits + record.reader_capacity_skips == record.games
    assert record.episodes == 2 * record.played
    # every record that predates the field reads as before, with no skip
    plain = read_league_run_record(raw("valid/native.json"), native_config())
    assert plain.reader_capacity_skips == 0
    assert read_league_run_record(raw(), tiny_config()).reader_capacity_skips == 0


def test_games_skipped_for_a_refused_choice_have_a_count_of_their_own() -> None:
    sample = read_league_run_record(raw("valid/native-refused-choice.json"), native_config())
    assert (sample.played, sample.forfeits) == (4, 1)
    assert (sample.reader_capacity_skips, sample.refused_choice_skips) == (0, 1)
    both = with_skips(2) | {"reader_capacity_skips": 1, "refused_choice_skips": 1}
    record = read_league_run_record(both, native_config())
    assert (record.reader_capacity_skips, record.refused_choice_skips) == (1, 1)
    assert read_league_run_record(raw(), tiny_config()).refused_choice_skips == 0
    # a refused choice is the native engine's: it needs a native game
    native = dict(both["native"]) | {
        "native_games": 0,
        "routed_games": 6,
        "shadow_games": 0,
        "divergences": 0,
        "unadmitted_pair_games": 0,
        "unadmitted_pair_sum": 0,
        "shadow_unadmitted_games": 0,
    }
    with pytest.raises(LeagueRecordError, match="refused_choice_skips cannot exceed native_games"):
        read_league_run_record(both | {"native": native}, native_config())


def test_skips_that_do_not_add_up_are_refused() -> None:
    config = native_config()
    sums = r"played \+ forfeits \+ reader_capacity_skips must equal games"
    with pytest.raises(LeagueRecordError, match=sums):
        read_league_run_record(with_skips(1) | {"reader_capacity_skips": 2}, config)
    without = {k: v for k, v in with_skips(1).items() if k != "reader_capacity_skips"}
    with pytest.raises(LeagueRecordError, match=r"played \+ forfeits must equal games"):
        read_league_run_record(without, config)
    with pytest.raises(LeagueRecordError):  # a count of none is the absent field, not a zero
        read_league_run_record(raw("valid/native.json") | {"reader_capacity_skips": 0}, config)
    sample = with_skips(1)
    few = dict(sample["native"]) | {
        "native_games": 0,
        "routed_games": 6,
        "shadow_games": 0,
        "divergences": 0,
        "unadmitted_pair_games": 0,
        "unadmitted_pair_sum": 0,
        "shadow_unadmitted_games": 0,
    }
    # Showdown skips a game for the encoder's capacity too; a refused choice is the native engine's.
    assert read_league_run_record(sample | {"native": few}, config).reader_capacity_skips == 1
    refused = {k: v for k, v in sample.items() if k != "reader_capacity_skips"}
    refused |= {"refused_choice_skips": 1, "native": few}
    with pytest.raises(LeagueRecordError, match="refused_choice_skips cannot exceed native_games"):
        read_league_run_record(refused, config)
