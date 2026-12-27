"""The progress records, read in Python (ADR-017 section 3): the corpus and the reader rules."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop.records import policy_id
from areneon_ml.progress.records import (
    ORACLE_NOTICE,
    RANDOM_PREVIEW_POLICY,
    ProgressRecordError,
    game_manifest,
    is_open,
    is_oracle,
    log_hash,
    read_game_record,
    read_progress_record,
    record_hash,
)

from tests.ml.learner.support import tiny_config
from tests.ml.progress.support import SAMPLES, sample


def corpus(contract: str, kind: str) -> list[Path]:
    return sorted((SAMPLES / contract / kind).glob("*.json"))


EVALUATION = "progress-evaluation-record"
EVALUATION2 = "progress-evaluation-record-2"
GAME = "progress-game-record"


@pytest.mark.parametrize(
    "path",
    corpus(EVALUATION, "valid") + corpus(EVALUATION2, "valid"),
    ids=lambda p: p.parent.parent.name + "/" + p.stem,
)
def test_valid_evaluation_samples_are_read(path: Path) -> None:
    assert read_progress_record(json.loads(path.read_text()))["data_class"] == "synthetic"


@pytest.mark.parametrize("path", corpus(GAME, "valid"), ids=lambda p: p.stem)
def test_valid_game_samples_are_read(path: Path) -> None:
    assert read_game_record(json.loads(path.read_text()))["data_class"] == "synthetic"


@pytest.mark.parametrize(
    "path",
    corpus(EVALUATION, "invalid")
    + corpus(EVALUATION, "reader-invalid")
    + corpus(EVALUATION2, "invalid")
    + corpus(EVALUATION2, "reader-invalid"),
    ids=lambda p: p.parent.parent.name + "/" + p.stem,
)
def test_every_refused_evaluation_sample_is_refused(path: Path) -> None:
    with pytest.raises(ProgressRecordError):
        read_progress_record(json.loads(path.read_text()))


@pytest.mark.parametrize(
    "path", corpus(GAME, "invalid") + corpus(GAME, "reader-invalid"), ids=lambda p: p.stem
)
def test_every_refused_game_sample_is_refused(path: Path) -> None:
    with pytest.raises(ProgressRecordError):
        read_game_record(json.loads(path.read_text()))


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("counts-disagree", "wins + ties + losses must equal games"),
        ("forfeits-disagree", "forfeits must equal the forfeited game rows"),
        ("hash-count-wrong", "recorded_games_per_match long"),
        ("hashes-unsorted", "sorted, unique"),
        ("pairs-used-wrong", "pairs_used must equal"),
        ("rows-incomplete", "one game row per game"),
        ("seat-wrong", "seats alternating"),
        ("turn-cap-ties-wrong", "turn_cap_ties"),
        ("unsorted-matches", "sorted by match_id"),
    ],
)
def test_each_evaluation_rule_has_its_own_message(name: str, message: str) -> None:
    raw = json.loads((SAMPLES / EVALUATION / "reader-invalid" / f"{name}.json").read_text())
    with pytest.raises(ProgressRecordError, match=re.escape(message)):
        read_progress_record(raw)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("counts-disagree", "wins + ties + losses must equal games"),
        ("pair-is-game", "pair = game // 2"),
        ("seat-wrong", "seats alternating"),
        ("odd-games", "must be even"),
        ("pairs-used-wrong", "pairs_used must be half"),
        ("rows-incomplete", "one game row per game"),
        ("anchor-games-missing", "present exactly when"),
        ("anchor-plan-without-match", "present exactly when"),
        ("anchor-games-odd", "must be even"),
        ("anchor-not-earlier", "plays an earlier generation"),
        ("anchor-misnamed", "is named anchor-g<generation>-<mode>"),
        ("run-games-missing", "present exactly when"),
        ("run-plan-without-match", "present exactly when"),
        ("run-games-odd", "must be even"),
        ("run-misnamed", "is named run-<mode>"),
        ("run-same-run-id", "is named run-<mode>"),
        ("ablation-vs-anchor", "an ablation match plays a scripted baseline"),
        ("ablation-misnamed", "named preview-<variant>-<baseline>-<mode>"),
        ("ablation-not-earlier", "comes from an earlier generation"),
    ],
)
def test_each_version_2_rule_has_its_own_message(name: str, message: str) -> None:
    raw = json.loads((SAMPLES / EVALUATION2 / "reader-invalid" / f"{name}.json").read_text())
    with pytest.raises(ProgressRecordError, match=re.escape(message)):
        read_progress_record(raw)


def test_a_version_1_record_still_reads_as_it_did_and_a_version_2_is_a_different_contract() -> None:
    v1 = sample(f"{EVALUATION}/valid/baseline-match")
    assert read_progress_record(v1)["schema_version"] == 1
    v2 = sample(f"{EVALUATION2}/valid/baseline-match")
    assert read_progress_record(v2)["schema_version"] == 2
    with pytest.raises(ProgressRecordError):
        read_progress_record({**v2, "schema_version": 3})


def test_the_records_of_a_run_with_real_teams_are_versions_of_their_own() -> None:
    public = sample(f"{GAME}/valid/played")
    game = {**public, "schema_version": 2, "data_class": "private"}
    assert read_game_record(game, "private") == game
    for raw, data_class in ((game, "synthetic"), (public, "private")):
        with pytest.raises(ProgressRecordError, match="progress-game-record"):
            read_game_record(raw, data_class)
    with pytest.raises(ProgressRecordError, match="omniscient_log_sha256"):
        read_game_record({**game, "omniscient_log_sha256": "0" * 64}, "private")
    found = sample(f"{EVALUATION2}/valid/baseline-match")
    with pytest.raises(ProgressRecordError, match="data_class is not synthetic"):
        read_progress_record({**found, "schema_version": 3, "data_class": "private"})


def test_a_private_class_is_refused_by_the_schema() -> None:
    for name, contract, reader in (
        ("baseline-match", EVALUATION, read_progress_record),
        ("baseline-match", EVALUATION2, read_progress_record),
        ("played", GAME, read_game_record),
    ):
        raw = sample(f"{contract}/valid/{name}")
        raw["data_class"] = "private"
        with pytest.raises(ProgressRecordError):
            reader(raw)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("chosen-not-candidate", "not among its candidates"),
        ("log-hash-wrong", "omniscient_log_sha256"),
        ("seed-wrong", "progress-seed/1"),
        ("pair-seed-wrong", "progress-seed/1"),
        ("pair-wrong", "divided by two"),
        ("team-hash-wrong", "team hash of p1"),
    ],
)
def test_each_game_rule_has_its_own_message(name: str, message: str) -> None:
    raw = json.loads((SAMPLES / GAME / "reader-invalid" / f"{name}.json").read_text())
    with pytest.raises(ProgressRecordError, match=re.escape(message)):
        read_game_record(raw)


def edited(change: Any) -> dict[str, Any]:
    raw = copy.deepcopy(sample(f"{EVALUATION}/valid/baseline-match"))
    change(raw)
    return raw


def test_the_rules_the_samples_do_not_reach() -> None:
    with pytest.raises(ProgressRecordError, match="exceed games_per_match"):
        read_progress_record(edited(lambda r: r["plan"].update(recorded_games_per_match=3)))
    with pytest.raises(ProgressRecordError, match="unknown match"):
        read_progress_record(edited(lambda r: r["games"][0].update(match_id="zzz")))
    with pytest.raises(ProgressRecordError, match="seats alternating"):
        read_progress_record(edited(lambda r: r["games"].reverse()))
    with pytest.raises(ProgressRecordError, match="games must equal plan"):
        read_progress_record(edited(lambda r: r["matches"][0].update(games=3)))
    with pytest.raises(ProgressRecordError, match="turns_total"):
        read_progress_record(edited(lambda r: r["matches"][0].update(turns_total=1)))
    with pytest.raises(ProgressRecordError, match="forfeits must be sorted"):
        read_progress_record(
            edited(
                lambda r: r["matches"][0].update(
                    forfeits=[
                        {"side": "candidate", "cause": "x", "count": 1},
                        {"side": "candidate", "cause": "x", "count": 1},
                    ]
                )
            )
        )


def test_a_winner_by_forfeit_and_a_turn_cap_tie_are_counted() -> None:
    def change(raw: dict[str, Any]) -> None:
        match = raw["matches"][0]
        match.update(wins=1, ties=1, losses=0, forfeits=[], turn_cap_ties=1)
        match["turns_total"] = 120 + 7
        raw["games"][0]["outcome"] = {"kind": "played", "winner": "tie", "turns": 120}
        raw["games"][1]["outcome"] = {
            "kind": "forfeit",
            "loser": "opponent",
            "cause": "crash",
            "request_seq": 2,
            "turns": 7,
        }
        match["forfeits"] = [{"side": "opponent", "cause": "crash", "count": 1}]

    assert read_progress_record(edited(change))["matches"][0]["turn_cap_ties"] == 1


def test_the_record_is_tied_to_its_run_and_its_policy_ids() -> None:
    config = tiny_config()
    raw = sample(f"{EVALUATION}/valid/baseline-match")
    with pytest.raises(ProgressRecordError, match="another run or run config"):
        read_progress_record(raw, config)
    bound = copy.deepcopy(raw)
    bound["run_config_hash"] = config.hash
    with pytest.raises(ProgressRecordError, match="differ from the run config's"):
        read_progress_record(bound, config)  # the corpus sample's caps are not the tiny run's
    bound["plan"]["max_turns"] = config.generation.max_turns
    bound["plan"]["latency_budget_ms"] = {"preview_ms": 30000, "battle_ms": 30000}
    with pytest.raises(ProgressRecordError, match="not the frozen pair's"):
        read_progress_record(bound, config)  # the sample's placeholder policy id
    previous = copy.deepcopy(bound)
    previous["matches"][0]["policy_id"] = record_policy(bound)
    previous["matches"][0]["opponent"] = {
        "kind": "previous",
        "policy_id": "policy:" + "b" * 64,
        "checkpoints": {"preview": "6" * 64, "battle": "7" * 64},
    }
    with pytest.raises(ProgressRecordError, match="previous pair's policy_id"):
        read_progress_record(previous, config)


def test_an_anchor_pairs_policy_id_must_be_its_checkpoints() -> None:
    config = tiny_config()
    raw = copy.deepcopy(sample(f"{EVALUATION2}/valid/anchor-match"))
    raw["run_config_hash"] = config.hash
    raw["plan"]["max_turns"] = config.generation.max_turns
    raw["plan"]["latency_budget_ms"] = {"preview_ms": 30000, "battle_ms": 30000}
    raw["matches"][0]["policy_id"] = record_policy(raw)
    with pytest.raises(ProgressRecordError, match="anchor pair's policy_id"):
        read_progress_record(raw, config)
    opponent = raw["matches"][0]["opponent"]
    opponent["policy_id"] = policy_id(
        opponent["checkpoints"]["preview"], opponent["checkpoints"]["battle"], "sample"
    )
    assert read_progress_record(raw, config)["plan"]["anchor_games_per_match"] == 4


def test_a_cross_run_pairs_policy_id_is_left_to_the_evaluation() -> None:
    config = tiny_config()
    raw = copy.deepcopy(sample(f"{EVALUATION2}/valid/run-match"))
    raw["run_id"] = config.run_key
    raw["run_config_hash"] = config.hash
    raw["plan"]["max_turns"] = config.generation.max_turns
    raw["plan"]["latency_budget_ms"] = {"preview_ms": 30000, "battle_ms": 30000}
    raw["matches"][0]["policy_id"] = record_policy(raw)
    # The other run's config is not in the record (it may read a feature set of its own), so the
    # reader does not recompute its id; the evaluation checks it (`_check_versus`).
    opponent = raw["matches"][0]["opponent"]
    for features in (None, "d" * 64):
        opponent["policy_id"] = policy_id(
            opponent["checkpoints"]["preview"],
            opponent["checkpoints"]["battle"],
            "sample",
            features=features,
        )
        assert read_progress_record(raw, config)["plan"]["run_games_per_match"] == 4


def test_a_cross_run_match_has_the_run_games_of_the_plan() -> None:
    raw = copy.deepcopy(sample(f"{EVALUATION2}/valid/run-match"))
    raw["plan"]["run_games_per_match"] = 2
    raw["teams"]["pairs_used"] = 2  # the baselines' 4 games are still 2 pairs
    with pytest.raises(ProgressRecordError, match=r"plan\.run_games_per_match"):
        read_progress_record(raw)


def record_policy(raw: dict[str, Any]) -> str:
    pair = raw["checkpoints"]
    return policy_id(pair["preview"], pair["battle"], raw["matches"][0]["mode"])


def test_the_plan_must_name_this_seed_derivation_and_pairing() -> None:
    # The schema fixes both words; the reader repeats it for a record built by hand.
    raw = edited(lambda r: None)
    raw["plan"]["pairing"] = "progress-pairing/1"
    assert read_progress_record(raw)


def test_hashes_are_of_the_jcs_bytes() -> None:
    raw = sample(f"{GAME}/valid/played")
    assert log_hash(raw["omniscient_log"]) == raw["omniscient_log_sha256"]
    assert len(record_hash(raw)) == 64


def test_an_ablation_candidate_policy_id_is_built_from_its_preview() -> None:
    config = tiny_config()
    raw = copy.deepcopy(sample(f"{EVALUATION2}/valid/ablation-match"))
    raw["run_config_hash"] = config.hash
    raw["plan"]["max_turns"] = config.generation.max_turns
    raw["plan"]["latency_budget_ms"] = {"preview_ms": 30000, "battle_ms": 30000}
    battle = raw["checkpoints"]["battle"]
    with pytest.raises(ProgressRecordError, match="not the frozen pair's"):
        read_progress_record(raw, config)  # the sample's placeholder policy ids
    for match in raw["matches"]:
        preview = match["candidate_preview"]
        own = {"learned": raw["checkpoints"]["preview"], "random": RANDOM_PREVIEW_POLICY}.get(
            preview["kind"], preview.get("checkpoint")
        )
        match["policy_id"] = policy_id(own, battle, match["mode"])
    assert len(read_progress_record(raw, config)["matches"]) == 3
    raw["matches"][0]["policy_id"] = policy_id(raw["checkpoints"]["preview"], battle, "argmax")
    with pytest.raises(ProgressRecordError, match="not the frozen pair's"):
        read_progress_record(raw, config)  # generation 0's Preview with the learned one's id


def test_an_ablation_match_is_argmax_and_never_mixed_with_ordinary_matches() -> None:
    raw = copy.deepcopy(sample(f"{EVALUATION2}/valid/ablation-match"))
    raw["matches"][0]["mode"] = "sample"
    with pytest.raises(ProgressRecordError, match="played in argmax"):
        read_progress_record(raw)
    mixed = copy.deepcopy(sample(f"{EVALUATION2}/valid/ablation-match"))
    ordinary = copy.deepcopy(sample(f"{EVALUATION2}/valid/baseline-match"))
    mixed["matches"].insert(0, ordinary["matches"][0])
    mixed["games"] = ordinary["games"] + mixed["games"]
    with pytest.raises(ProgressRecordError, match="ablation matches only"):
        read_progress_record(mixed)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("open-stated-closed", "never stated"),
        ("open-misnamed", "named open-<name> exactly when"),
        ("open-name-without-field", "present exactly when the record has open-sheet matches"),
        ("open-manifests-missing", "present exactly when the record has open-sheet matches"),
        ("manifests-without-open-match", "present exactly when the record has open-sheet matches"),
        ("open-manifests-unsorted", "sorted by their JCS bytes"),
        ("open-manifests-lack-closed", "version_manifest must be one of game_manifests"),
        ("open-manifests-one-format", "must hold two formats"),
        ("open-manifests-other-commit", "share one engine commit and one regulation"),
        ("open-vs-anchor", "scripted baseline or another run's pair"),
        ("open-with-sheet-counts", "names its source engine-sheet"),
    ],
)
def test_each_open_sheet_rule_has_its_own_message(name: str, message: str) -> None:
    raw = json.loads((SAMPLES / EVALUATION2 / "reader-invalid" / f"{name}.json").read_text())
    with pytest.raises(ProgressRecordError, match=re.escape(message)):
        read_progress_record(raw)


def test_an_open_match_uses_the_open_manifest_of_game_manifests() -> None:
    raw = json.loads((SAMPLES / EVALUATION2 / "valid" / "open-match.json").read_text())
    record = read_progress_record(raw)
    closed, twin = record["matches"]
    assert game_manifest(record, closed) == record["version_manifest"]
    # the sample is read as it is: its own frozen open format, not the active one
    assert game_manifest(record, twin)["format_id"] == "gen9championsvgc2026regmcbo3"
    assert is_open(twin)
    assert not is_open(closed)


# ---- the block source of a match and the oracle-sheet diagnostic (ADR-027 sections 5a and 7) ----

HASH = "ab" * 32


def _closed(source: dict[str, str] | None = None) -> dict[str, Any]:
    record = copy.deepcopy(sample(f"{EVALUATION2}/valid/sheet-match"))
    if source is not None:
        record["matches"][0]["sheet_source"] = source
    return record


def _named(record: dict[str, Any], match_id: str) -> dict[str, Any]:
    record["matches"][0]["match_id"] = match_id
    for row in record["games"]:
        row["match_id"] = match_id
    return record


def _oracle(**change: Any) -> dict[str, Any]:
    record = _named(
        _closed({"kind": "oracle-diagnostic", "hash": HASH}), "oracle-actor-rule-argmax"
    )
    record["matches"][0]["diagnostic"] = ORACLE_NOTICE
    record["matches"][0].update(change)
    return record


def _open_with_sheet(source: dict[str, str] | None = None) -> dict[str, Any]:
    record = copy.deepcopy(sample(f"{EVALUATION2}/valid/open-match"))
    record["matches"][1]["sheet"] = {
        "requests": 40,
        "refused": 4,
        "refusals": [{"code": "reader_flagged", "count": 4}],
    }
    if source is not None:
        record["matches"][1]["sheet_source"] = source
    for row in record["games"]:
        if row["match_id"] == "open-actor-rule-argmax":
            row["sheet"] = {
                "requests": 10,
                "refused": 1,
                "refusals": [{"code": "reader_flagged", "count": 1}],
            }
    return record


def test_a_match_names_its_block_source() -> None:
    for kind in ("belief", "revealed-only"):
        found = read_progress_record(_closed({"kind": kind, "hash": HASH}))
        assert found["matches"][0]["sheet_source"]["kind"] == kind
    assert "sheet_source" not in read_progress_record(_closed())["matches"][0]
    opened = read_progress_record(_open_with_sheet({"kind": "engine-sheet", "hash": HASH}))
    assert opened["matches"][1]["sheet_source"]["kind"] == "engine-sheet"


def test_an_oracle_match_is_closed_labelled_and_named_oracle() -> None:
    found = read_progress_record(_oracle())["matches"][0]
    assert found["diagnostic"] == ORACLE_NOTICE
    assert is_oracle(found)
    assert not is_oracle(read_progress_record(_closed())["matches"][0])


def test_a_source_that_does_not_fit_its_match_is_refused() -> None:
    bare = copy.deepcopy(sample(f"{EVALUATION2}/valid/baseline-match"))
    bare["matches"][0]["sheet_source"] = {"kind": "belief", "hash": HASH}
    cases = [
        (bare, "sheet_source is present only with sheet counts"),
        (
            _open_with_sheet({"kind": "belief", "hash": HASH}),
            "names its source engine-sheet",
        ),
        (
            _closed({"kind": "engine-sheet", "hash": HASH}),
            "only an open-sheet match carries the engine-sheet source",
        ),
        (
            _closed({"kind": "oracle-diagnostic", "hash": HASH}),
            "only an oracle-<name> match carries the oracle-diagnostic source",
        ),
    ]
    for raw, message in cases:
        with pytest.raises(ProgressRecordError, match=re.escape(message)):
            read_progress_record(raw)


def test_the_oracle_notice_rules_are_each_refused() -> None:
    no_notice = _oracle()
    del no_notice["matches"][0]["diagnostic"]
    stray = _closed({"kind": "belief", "hash": HASH})
    stray["matches"][0]["diagnostic"] = ORACLE_NOTICE
    wrong_kind = _oracle()
    wrong_kind["matches"][0]["sheet_source"]["kind"] = "belief"
    other_opponent = _oracle()
    other_opponent["matches"][0]["opponent"] = {
        "kind": "previous",
        "policy_id": f"policy:{HASH}",
        "checkpoints": {"preview": "1" * 64, "battle": "2" * 64},
    }
    no_counts = _named(
        copy.deepcopy(sample(f"{EVALUATION2}/valid/baseline-match")), "oracle-actor-rule-argmax"
    )
    no_counts["matches"][0]["diagnostic"] = ORACLE_NOTICE
    mixed = _oracle()
    mixed["matches"][0]["candidate_preview"] = {"kind": "random"}
    with pytest.raises(ProgressRecordError, match="not a search, solver or ablation match"):
        read_progress_record(mixed)
    cases = [
        (no_notice, "the oracle notice is present exactly on an oracle-<name> match"),
        (stray, "the oracle notice is present exactly on an oracle-<name> match"),
        (wrong_kind, "carries sheet counts of source oracle-diagnostic"),
        (other_opponent, "plays a scripted baseline or another run's pair"),
        (no_counts, "carries sheet counts of source oracle-diagnostic"),
    ]
    for raw, message in cases:
        with pytest.raises(ProgressRecordError, match=re.escape(message)):
            read_progress_record(raw)
