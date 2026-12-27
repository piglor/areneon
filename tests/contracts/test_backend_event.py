"""The BackendEvent log reader (ADR-031 section 4; #1544 item 7)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_event import (
    GENESIS,
    BackendEventError,
    backend_event_log_text,
    check_clear_heads,
    line_hash,
    log_head,
    read_backend_event_log,
    read_backend_events,
    reconcile,
    uncleared_taints,
)
from areneon_contracts.contracts import sha256_hex

H = "a" * 64
#: SHA-256 of ``backend_event_log_text(sample_log())``; the TS test pins the same bytes.
LOG_SHA256 = "8bfd6f3be95d73a28fb33f41d52e22d3905b97f2f9175e4c81819a6afe36af5e"


def chain(*specs: dict[str, Any]) -> list[dict[str, Any]]:
    """Events with seq, prev and a rising ``at`` filled in."""
    out: list[dict[str, Any]] = []
    prev = GENESIS
    for i, spec in enumerate(specs):
        event = {"schema_version": 1, "seq": i, "prev": prev, "at": 1_000 + i, "attempt": 1, **spec}
        out.append(event)
        prev = line_hash(event)
    return out


def sample_log() -> list[dict[str, Any]]:
    return chain(
        {"generation": 1, "kind": "ledger", "cause": "shadow_difference", "admission_hash": H},
        {"generation": 3, "kind": "taint", "cause": "shadow_difference", "generations": [1, 2]},
        {
            "generation": 4,
            "kind": "mode",
            "cause": "consecutive_differences",
            "backend_mode": "showdown",
        },
        {"generation": 5, "kind": "clear", "cause": "owner_decision", "generations": [1]},
    )


def refuse(events: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(BackendEventError, match=message):
        read_backend_events(events)


def test_a_well_formed_log_reads_and_round_trips() -> None:
    events = sample_log()
    text = backend_event_log_text(events)
    assert read_backend_event_log(text) == events
    assert read_backend_event_log("") == []
    assert log_head(events) == {"seq": 3, "hash": line_hash(events[3])}
    assert log_head([]) is None


def test_the_log_bytes_are_the_ts_ones() -> None:
    assert sha256_hex(backend_event_log_text(sample_log()).encode()) == LOG_SHA256


def test_uncleared_taints() -> None:
    assert uncleared_taints(sample_log()) == frozenset({2})
    assert uncleared_taints(sample_log()[:2]) == frozenset({1, 2})


CHECK_LOGS = json.loads(
    (
        Path(__file__).resolve().parents[2] / "fixtures/native-loop/backend-check-log-cases.json"
    ).read_text()
)["cases"]


@pytest.mark.parametrize("case", CHECK_LOGS, ids=lambda case: case["case"])
def test_the_model_check_keeps_to_its_causes_and_ways_back(case: dict[str, Any]) -> None:
    log = chain(*case["events"])
    if case["refused"] == "":
        assert read_backend_events(log) == log
    else:
        refuse(log, re.escape(case["refused"]))


def with_change(index: int, **change: Any) -> list[dict[str, Any]]:
    """The sample log with one event changed and the chain re-linked after it."""
    events = copy.deepcopy(sample_log())
    events[index].update(change)
    prev = line_hash(events[index])
    for later in events[index + 1 :]:
        later["prev"] = prev
        prev = line_hash(later)
    return events


@pytest.mark.parametrize(
    ("events", "message"),
    [
        (lambda: [{**sample_log()[0], "seq": 1}], "seq must count"),
        (lambda: [{**sample_log()[0], "prev": H}], "prev must be"),
        (lambda: with_change(1, prev=H), "prev must be"),
        (lambda: with_change(1, at=5), "time must not go back"),
        (lambda: with_change(1, generation=0, generations=[0]), "generation and attempt"),
        (lambda: with_change(0, cause="owner_decision"), "does not take that cause"),
        (lambda: with_change(1, cause="reference_limit"), "does not take that cause"),
        (lambda: with_change(2, cause="owner_decision", backend_mode="native"), "ok"),
        (lambda: with_change(2, backend_mode="native"), "switches to showdown"),
        (lambda: with_change(2, cause="arm_single_difference"), "ok"),
        (
            lambda: with_change(2, cause="arm_single_difference", backend_mode="native"),
            "switches to showdown",
        ),
        (lambda: with_change(0, cause="arm_single_difference"), "does not take that cause"),
        (lambda: with_change(1, cause="arm_single_difference"), "does not take that cause"),
        (lambda: with_change(2, cause="canary_failure"), "ok"),
        (
            lambda: with_change(2, cause="canary_failure", backend_mode="native"),
            "switches to showdown",
        ),
        (lambda: with_change(2, cause="host_failure"), "ok"),
        (lambda: with_change(0, cause="host_failure"), "does not take that cause"),
        (lambda: with_change(0, cause="canary_failure"), "does not take that cause"),
        (lambda: with_change(1, cause="canary_failure"), "does not take that cause"),
        (lambda: with_change(1, generations=[2, 1]), "sorted and unique"),
        (lambda: with_change(1, generations=[1, 1]), "sorted and unique"),
        (lambda: with_change(1, generations=[1, 3]), "earlier generations only"),
        (lambda: with_change(3, generations=[7]), "earlier generations only"),
        (lambda: with_change(3, generations=[3]), "tainted"),
        (lambda: with_change(0, generations=[1]), "carries admission_hash"),
        (lambda: with_change(1, admission_hash=H), "carries generations"),
        (lambda: with_change(2, generations=[1]), "carries backend_mode"),
        (lambda: with_change(3, attempt=0), "backend-event"),
        (lambda: with_change(0, kind="other"), "backend-event"),
        (lambda: with_change(0, note="x"), "backend-event"),
    ],
)
def test_doctored_logs_are_refused(events: Any, message: str) -> None:
    if message == "ok":
        read_backend_events(events())
        return
    refuse(events(), message)


def test_a_clear_of_an_uncleared_generation_twice_is_refused() -> None:
    events = chain(
        {"generation": 3, "kind": "taint", "cause": "shadow_difference", "generations": [1]},
        {"generation": 4, "kind": "clear", "cause": "owner_decision", "generations": [1]},
        {"generation": 5, "kind": "clear", "cause": "owner_decision", "generations": [1]},
    )
    refuse(events, "tainted")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{}", "ends with a newline"),
        ("nope\n", "not JSON"),
        ("[]\n", "an object"),
        ('{"seq": 0}\n', "backend-event"),
    ],
)
def test_text_refusals(text: str, message: str) -> None:
    with pytest.raises(BackendEventError, match=message):
        read_backend_event_log(text)


def test_a_non_canonical_line_is_refused() -> None:
    line = backend_event_log_text(sample_log()[:1])
    spaced = line.replace('":', '": ', 1)
    with pytest.raises(BackendEventError, match="not canonical"):
        read_backend_event_log(spaced)


def test_the_clear_head_must_be_journaled() -> None:
    events = sample_log()
    head = log_head(events)
    assert head is not None
    check_clear_heads(events, [head])
    check_clear_heads(events[:3], [])
    with pytest.raises(BackendEventError, match="needs its chain head journaled"):
        check_clear_heads(events, [])
    with pytest.raises(BackendEventError, match="rollback or fork"):
        check_clear_heads(events[:2], [head])
    with pytest.raises(BackendEventError, match="rollback or fork"):
        check_clear_heads(events, [{"seq": 3, "hash": H}])


def test_reconcile_is_idempotent_by_seq_and_hash() -> None:
    events = sample_log()
    assert reconcile(events[:2], events[:3]) == events[2:3]
    assert reconcile(events, events[1:]) == []
    assert reconcile([], events) == events
    other = with_change(1, generations=[1])
    with pytest.raises(BackendEventError, match="conflicts"):
        reconcile(events[:2], other[1:3])
    with pytest.raises(BackendEventError, match="seq must count"):
        reconcile(events[:1], events[2:3])


SAMPLES = Path(__file__).resolve().parents[2] / "fixtures/contracts"
HASHES: dict[str, str] = json.loads((SAMPLES / "hashes.json").read_text(encoding="utf-8"))
DIR = "v1/backend-event"
READER_INVALID = {
    "arm-single-difference-native": "switches to showdown",
    "arm-single-difference-on-ledger": "does not take that cause",
    "canary-failure-native": "switches to showdown",
    "canary-failure-on-ledger": "does not take that cause",
    "cause-for-another-kind": "does not take that cause",
    "check-of-a-mode-cause": "does not take that cause",
    "check-overdue-native": "switches to showdown",
    "check-overdue-on-ledger": "does not take that cause",
    "check-without-its-state": "carries state_hash",
    "clear-of-untainted": "tainted",
    "journal-without-owner-decision": "only an owner_decision names a journal",
    "ledger-without-hash": "carries admission_hash",
    "mode-native-on-showdown-cause": "switches to showdown",
    "mode-with-a-state": "no other kind's field",
    "recorded-on-mode": "does not take that cause",
    "taint-of-later-generation": "earlier generations only",
    "taint-unsorted": "sorted and unique",
}


def load(path: str) -> Any:
    return json.loads((SAMPLES / path).read_text(encoding="utf-8"))


def listed(kind: str) -> list[str]:
    return sorted(
        p.split("/")[-1].removesuffix(".json") for p in HASHES if p.startswith(f"{DIR}/{kind}/")
    )


@pytest.mark.parametrize("name", listed("valid"))
def test_valid_samples_read_as_one_line_logs_and_hash_as_on_the_ts_side(name: str) -> None:
    event = load(f"{DIR}/valid/{name}.json")
    assert read_backend_events([event]) == [event]
    assert line_hash(event) == HASHES[f"{DIR}/valid/{name}.json"]


@pytest.mark.parametrize("name", listed("invalid"))
def test_invalid_samples_are_refused_by_the_schema(name: str) -> None:
    with pytest.raises(BackendEventError, match="backend-event"):
        read_backend_events([load(f"{DIR}/invalid/{name}.json")])


def test_every_reader_invalid_sample_is_listed() -> None:
    assert listed("reader-invalid") == sorted(READER_INVALID)


@pytest.mark.parametrize("name", sorted(READER_INVALID))
def test_reader_invalid_samples_are_refused(name: str) -> None:
    with pytest.raises(BackendEventError, match=READER_INVALID[name]):
        read_backend_events([load(f"{DIR}/reader-invalid/{name}.json")])
