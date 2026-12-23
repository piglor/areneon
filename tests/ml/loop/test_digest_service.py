"""The tensor audit's digest service (ADR-032 section 5.4, ADR-033 section 5.4).

The whole-query digest of a decision, recomputed by the Python reference encoder from the seat's
own channel and team."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import digest_service
from areneon_ml.loop.digest_service import DigestRefused, DigestService
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.options import read_options
from areneon_ml.model.query_digest import query_digest
from areneon_ml.regulation import ACTIVE_FORMAT, active_format_sample, engine_data_path

from scripts.native_encoder_options import config_with
from tests.ml.model.support import TINY_ENCODER, encoder, game, sample
from tests.ml.model.test_sheet import ON as SHEET_ENCODER
from tests.ml.model.test_sheet import block as sheet_block


def query_of(name: str) -> dict[str, Any]:
    """The audit's view of a committed policy query: own observation and the candidates."""
    full = sample(f"policy-query/valid/{name}.json")
    o = full["observation"]
    return {
        "observation": {
            "kind": o["kind"],
            "player": o["player"],
            "log": o["log"],
            "team": {"team": o["team"]["team"]},
        },
        "candidates": full["candidates"][:12],
    }


def test_the_digest_is_the_reference_encoders_whole_query_digest() -> None:
    service = DigestService(encoder())
    for name in ("preview", "battle", "battle-a2"):
        query = query_of(name)
        assert service.digest(query) == query_digest(encoder().encode(query))


AUDIT_QUERIES = Path(__file__).resolve().parents[3] / "fixtures/native-loop/audit-queries.json"


def test_the_queries_the_node_port_builds_digest_to_the_recorded_value() -> None:
    """The shared fixture is the TS ``auditQuery`` output (the Node test holds it equal) with the
    digest the reference encoder gives it, the value a record's ``tensor_sha256`` must be."""
    document = json.loads(AUDIT_QUERIES.read_text(encoding="utf-8"))
    service = DigestService(encoder())
    assert document["queries"]
    for item in document["queries"]:
        assert service.digest(item["query"]) == item["digest"]
        # the full enumerated candidate list is encoded, not a prefix of it
        assert len(item["query"]["candidates"]) > 12


def sheet_query() -> dict[str, Any]:
    """The audit's query of a seat whose encoder (``SHEET_ENCODER``) reads the opponent sheet."""
    query = query_of("battle")
    return {**query, "opponent_sheet": sheet_block(query)}


def test_the_opponent_sheet_is_part_of_the_digest_of_an_encoder_that_reads_it() -> None:
    query = sheet_query()
    reads = Encoder(game(), SHEET_ENCODER)
    digest = DigestService(reads).digest(query)
    assert digest == query_digest(reads.encode(query))
    # another block is another digest: the audit sees what the network was fed
    other = json.loads(json.dumps(query))
    other["opponent_sheet"]["slots"][0]["item"] = {
        "source": "unknown",
        "entries": [],
        "other_ppm": 0,
    }
    assert DigestService(reads).digest(other) != digest
    # the block and the option come together or not at all
    without = {k: v for k, v in query.items() if k != "opponent_sheet"}
    with pytest.raises(DigestRefused, match="the encoder refused"):
        DigestService(reads).digest(without)
    with pytest.raises(DigestRefused, match="the encoder refused"):
        DigestService(encoder()).digest(query)


def test_the_played_rows_are_part_of_the_digest_of_an_encoder_with_a_feature_set() -> None:
    full = sample("policy-query/valid/battle-features.json")
    rows = full["candidate_features"]
    named = {k: rows[k] for k in ("feature_set", "feature_set_hash")}
    options = read_options("encoder", {"candidate_features": named})
    reads = Encoder(game(), config_with(TINY_ENCODER, options))
    query = {
        **query_of("battle-features"),
        "candidates": full["candidates"],
        "candidate_features": rows,
    }
    digest = DigestService(reads).digest(query)
    assert digest == query_digest(reads.encode(query))
    # another row is another digest: the audit sees what the network was fed
    other = json.loads(json.dumps(query))
    row = next(r for r in other["candidate_features"]["rows"] if r["kind"] == "computed")
    row["mean_ppm"] += 1000
    assert DigestService(reads).digest(other) != digest
    # the rows and the option come together or not at all
    without = {k: v for k, v in query.items() if k != "candidate_features"}
    with pytest.raises(DigestRefused, match="the encoder refused"):
        DigestService(reads).digest(without)
    with pytest.raises(DigestRefused, match="the encoder refused"):
        DigestService(encoder()).digest(query)


def test_an_opponent_sheet_that_is_no_players_view_is_refused() -> None:
    query = sheet_query()
    service = DigestService(Encoder(game(), SHEET_ENCODER))
    block = query["opponent_sheet"]
    oracle = sample("policy-query/valid/battle-opponent-sheet-oracle.json")["opponent_sheet"]
    with pytest.raises(DigestRefused, match="hidden information"):
        service.digest({**query, "opponent_sheet": oracle})
    malformed: tuple[Any, ...] = (None, [], {**block, "team": []}, {"source": block["source"]})
    for bad in malformed:
        with pytest.raises(DigestRefused, match="not of its contract"):
            service.digest({**query, "opponent_sheet": bad})
    broken = json.loads(json.dumps(block))
    broken["slots"][0]["item"] = {"source": "unknown", "entries": [], "other_ppm": 1}
    with pytest.raises(DigestRefused, match="breaks a reader rule"):
        service.digest({**query, "opponent_sheet": broken})


def test_a_flipped_recorded_digest_differs_from_the_recomputation() -> None:
    document = json.loads(AUDIT_QUERIES.read_text(encoding="utf-8"))
    item = document["queries"][1]
    recorded = item["digest"]
    flipped = recorded[:-1] + ("0" if recorded[-1] != "0" else "1")
    assert flipped != recorded
    assert DigestService(encoder()).digest(item["query"]) == recorded
    assert DigestService(encoder()).digest(item["query"]) != flipped


def test_the_service_refuses_what_is_not_the_seats_own_view() -> None:
    service = DigestService(encoder())
    clean = query_of("battle")
    assert service.digest(clean)
    # The negative control: the very same query with a field the audit never reads is refused,
    # whatever it carries (the opponent's team above all).
    with pytest.raises(DigestRefused, match="the audit query holds only"):
        service.digest({**clean, "opponent_team": [{"species": "x"}]})
    with pytest.raises(DigestRefused, match="the observation holds only"):
        service.digest({**clean, "observation": {**clean["observation"], "opponent": {"team": []}}})
    with pytest.raises(DigestRefused, match="the team holds only"):
        service.digest(
            {**clean, "observation": {**clean["observation"], "team": {"team": [], "foe": []}}}
        )


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "arena"},
        {"kind": []},
        {"player": {}},
        {"team": {"team": [1]}},
        {"player": "p3"},
        {"log": []},
        {"log": [1]},
    ],
)
def test_a_malformed_observation_is_refused_by_rule(change: dict[str, Any]) -> None:
    clean = query_of("battle")
    with pytest.raises(DigestRefused):
        DigestService(encoder()).digest(
            {**clean, "observation": {**clean["observation"], **change}}
        )


def test_a_query_of_another_shape_is_refused() -> None:
    clean = query_of("battle")
    service = DigestService(encoder())
    observation = clean["observation"]
    shapes: list[Any] = [
        [],
        {**clean, "observation": []},
        {**clean, "observation": {**observation, "team": []}},
        {**clean, "observation": {**observation, "team": {"team": {}}}},
    ]
    for bad in shapes:
        with pytest.raises(DigestRefused):
            service.digest(bad)


def test_a_malformed_candidate_list_is_refused() -> None:
    clean = query_of("battle")
    service = DigestService(encoder())
    for bad in (
        "x",
        [{"choice": 1, "pending": False}],
        [{"choice": "a"}],
        [{"choice": "a", "pending": 0}],
    ):
        with pytest.raises(DigestRefused):
            service.digest({**clean, "candidates": bad})


def test_a_query_the_encoder_refuses_is_a_typed_refusal_that_names_no_value() -> None:
    clean = query_of("battle")
    broken = {**clean, "observation": {**clean["observation"], "log": ["|request|{"]}}
    with pytest.raises(DigestRefused) as caught:
        DigestService(encoder()).digest(broken)
    assert "|request|" not in str(caught.value)


def frames(*lines: dict[str, Any] | str) -> io.StringIO:
    return io.StringIO("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines))


def test_serve_says_ready_then_answers_each_line_in_order() -> None:
    service = DigestService(encoder())
    q1, q2 = query_of("preview"), query_of("battle")
    out = io.StringIO()
    code = digest_service.serve(
        service, frames({"id": 1, "query": q1}, {"id": 2, "query": q2}), out
    )
    assert code == 0
    ready, a, b = (json.loads(line) for line in out.getvalue().splitlines())
    assert ready == {"kind": "ready", "encoder_version": service.version}
    assert a == {"id": 1, "digest": service.digest(q1)}
    assert b == {"id": 2, "digest": service.digest(q2)}


def test_serve_answers_a_refused_query_with_its_rule_and_goes_on() -> None:
    service = DigestService(encoder())
    out = io.StringIO()
    bad = {**query_of("battle"), "opponent_team": []}
    digest_service.serve(
        service, frames({"id": 7, "query": bad}, {"id": 8, "query": query_of("preview")}), out
    )
    _, refused, fine = (json.loads(line) for line in out.getvalue().splitlines())
    assert refused["id"] == 7
    assert "digest" not in refused
    assert "the audit query holds only" in refused["error"]
    assert fine["id"] == 8
    assert "digest" in fine


@pytest.mark.parametrize("line", ["not json", "[]", '{"id": "x", "query": {}}', '{"id": 1}'])
def test_serve_ends_on_a_frame_it_cannot_read(line: str) -> None:
    out = io.StringIO()
    assert digest_service.serve(DigestService(encoder()), frames(line), out) == 2
    assert len(out.getvalue().splitlines()) == 1  # only the ready line


def test_main_builds_the_encoder_of_the_run_config(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    raw = active_format_sample(
        json.loads(
            (
                Path(__file__).resolve().parents[3]
                / "fixtures/contracts/v1/training-run-config/valid/tiny.json"
            ).read_text()
        )
    )
    config.write_text(json.dumps(raw))
    out = io.StringIO()
    code = digest_service.main(
        ["--config", str(config), "--engine-data", str(engine_data_path(ACTIVE_FORMAT))],
        stdin=frames({"id": 1, "query": query_of("preview")}),
        stdout=out,
    )
    assert code == 0
    ready, answer = (json.loads(line) for line in out.getvalue().splitlines())
    assert ready["kind"] == "ready"
    # The tiny run config's encoder is the tests' own tiny one.
    assert answer["digest"] == DigestService(encoder()).digest(query_of("preview"))


def test_main_refuses_an_unreadable_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = digest_service.main(
        [
            "--config",
            str(tmp_path / "none.json"),
            "--engine-data",
            str(engine_data_path(ACTIVE_FORMAT)),
        ],
        stdin=frames(),
        stdout=io.StringIO(),
    )
    assert code == 2
    assert "digest-service" in capsys.readouterr().err
