"""The binding's damage-aware seat reports as typed values (ADR-032 L4b, MC-DA, #1588)."""

from __future__ import annotations

import json

import pytest
from areneon_ml.native_play.host import DriverError
from areneon_ml.native_play.rust_host import (
    SEAT_COUNT_KEYS,
    SEAT_SHADOW_KEYS,
    BindingHostError,
    BindingShapeError,
    RustHostPort,
    seat_report,
)


def report(**mend: object) -> dict[str, object]:
    found: dict[str, object] = {
        "plan_index": 7,
        "seat": "p2",
        "counts": {key: i for i, key in enumerate(sorted(SEAT_COUNT_KEYS))},
        "routing": {"native": 2, "unadmitted": 1, "abstained": {"move:counter": 4}},
        "shadow": {key: 3 for key in SEAT_SHADOW_KEYS},
    }
    found.update(mend)
    return found


def test_a_seat_report_is_read_into_integers_and_words() -> None:
    read = seat_report(json.dumps(report()))
    assert read["plan_index"] == 7
    assert read["seat"] == "p2"
    assert read["routing"] == {"native": 2, "unadmitted": 1, "abstained": {"move:counter": 4}}
    assert set(read["counts"]) == SEAT_COUNT_KEYS
    assert set(read["shadow"]) == SEAT_SHADOW_KEYS


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        json.dumps({"plan_index": 1}),
        json.dumps(report(extra=1)),
        json.dumps(report(seat="p3")),
        json.dumps(report(plan_index=True)),
        json.dumps(report(counts={"decisions": 1})),
        json.dumps(report(counts={key: -1 for key in SEAT_COUNT_KEYS})),
        json.dumps(report(counts={key: 1.5 for key in SEAT_COUNT_KEYS})),
        json.dumps(report(counts=[1])),
        json.dumps(report(routing={"native": 1})),
        json.dumps(report(routing={"native": 1, "unadmitted": 0, "abstained": [1]})),
        json.dumps(report(shadow={"decisions": 1})),
    ],
)
def test_a_seat_report_of_another_shape_is_refused(text: str) -> None:
    with pytest.raises(BindingShapeError):
        seat_report(text)
    assert issubclass(BindingShapeError, DriverError)


class StubHost:
    def seat_reports(self) -> list[str]:
        return [json.dumps(report(plan_index=1)), json.dumps(report(plan_index=2, seat="p1"))]


def test_the_port_hands_the_reports_on_in_the_binding_order() -> None:
    reports = RustHostPort(StubHost()).seat_reports()
    assert [(r["plan_index"], r["seat"]) for r in reports] == [(1, "p2"), (2, "p1")]


class HostError(Exception):
    """Named as the binding's exception is."""


class FailingHost:
    def advance(self, half: int) -> bool:
        raise HostError("the seat's channel only grows")

    def apply(self, half: int) -> None:
        raise ValueError("another failure")


def test_a_host_error_keeps_the_rule_it_states_and_other_errors_pass_unchanged() -> None:
    port = RustHostPort(FailingHost())
    with pytest.raises(BindingHostError, match="channel only grows") as caught:
        port.advance(0)
    assert isinstance(caught.value, DriverError)
    with pytest.raises(ValueError, match="another failure"):
        port.apply(0)
