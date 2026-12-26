"""The issuing driver against the Python fake of the play host (ADR-032 L3d, CPU twin)."""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.model.encoder import EncodedQuery
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv
from areneon_ml.native_play.__main__ import main
from areneon_ml.native_play.fake_host import FakeHost, FakeHostError, PoolQuerySource
from areneon_ml.native_play.host import (
    AttemptFailed,
    EnvironmentChanged,
    NativeDriver,
    NullRegistrar,
    RinvFailed,
    RowInfo,
    make_registrar,
)
from areneon_ml.native_play.inference import BucketedInference

from .support import inference, pool, tiny_config

WIDTHS = (16, 32, 64, 128, 384)
GRAMMAR = re.compile(r"A(?:W(?:RSP|A))*")
LETTER = {"advance": "A", "wait": "W", "rows": "R", "answers": "S", "apply": "P"}


class Registrar:
    """Records the registrations a driver makes."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int, int]] = []

    def register(self, address: int, nbytes: int) -> None:
        self.events.append(("register", address, nbytes))

    def unregister(self, address: int) -> None:
        self.events.append(("unregister", address, 0))


def queries() -> list[EncodedQuery]:
    return [q for q in pool() if q.pending.shape[0] <= WIDTHS[-1]]


def fake(slots: int = 4, games: int = 7, **kw: Any) -> FakeHost:
    return FakeHost.from_pool(
        queries(), games=games, decisions=3, slots=slots, seed=5, buckets=WIDTHS, **kw
    )


def driver(registrar: Registrar | None = None) -> NativeDriver:
    return NativeDriver(
        inference(), PoolQuerySource(queries()), registrar or NullRegistrar(), False
    )


def identity(host: FakeHost) -> FakeHost:
    return host


def sorted_records(records: Sequence[Any]) -> list[Any]:
    return sorted(records, key=lambda r: r["plan_index"])


def test_the_driver_follows_the_two_half_wave_order(monkeypatch: pytest.MonkeyPatch) -> None:
    host = fake()
    states: list[tuple[str, str]] = []
    inf = inference()
    original = inf.forward_rows

    def spy(role: str, index: int, items: Sequence[EncodedQuery]) -> Any:
        states.append(host.states())
        return original(role, index, items)

    monkeypatch.setattr(inf, "forward_rows", spy)
    result = NativeDriver(inf, PoolQuerySource(queries()), NullRegistrar(), False).run_attempt(
        lambda: host
    )
    assert len(result.records) == 7
    calls = [(c, h) for c, h in host.calls if c in LETTER]
    assert calls[:2] == [("advance", 0), ("advance", 1)]
    assert [h for c, h in calls if c == "wait"][:4] == [0, 1, 0, 1]
    for half in (0, 1):
        sequence = "".join(LETTER[c] for c, h in calls if h == half)
        assert GRAMMAR.fullmatch(sequence), sequence
    # every forward happens with exactly one half parked and the other one running or retired
    assert states
    assert all(sorted(s) in (["parked", "retired"], ["parked", "running"]) for s in states)
    assert any("running" in s for s in states)


def test_records_do_not_depend_on_the_slot_count() -> None:
    drv = driver()
    runs = [
        sorted_records(drv.run_attempt(partial(fake, slots=s, games=6)).records)
        for s in (1, 2, 3, 5)
    ]
    assert len(runs[0]) == 6
    assert all(run == runs[0] for run in runs)
    assert [r["plan_index"] for r in runs[0]] == list(range(6))


def test_the_answer_buffers_are_registered_once_and_reused() -> None:
    registrar = Registrar()
    host = fake()
    result = driver(registrar).run_attempt(lambda: host)
    assert result.replays > 2
    assert [c for c in host.calls if c[0] == "buffer"] == [("buffer", 0), ("buffer", 1)]
    handles = [host.buffer(0), host.buffer(1)]
    assert [e[0] for e in registrar.events] == ["register", "register", "unregister", "unregister"]
    assert {e[1]: e[2] for e in registrar.events[:2]} == {
        h.address: h.capacity * 4 for h in handles
    }
    assert {e[1] for e in registrar.events[2:]} == {h.address for h in handles}
    # the driver asked for each buffer's handle once; it wrote into the host's own memory every time
    assert host.applied_values >= result.rows
    assert host.buffer(0).address == handles[0].address


def test_an_empty_half_is_not_registered_nor_driven() -> None:
    registrar = Registrar()
    host = fake(slots=1, games=2)
    result = driver(registrar).run_attempt(lambda: host)
    assert len(result.records) == 2
    assert len([e for e in registrar.events if e[0] == "register"]) == 1
    assert all(h == 0 for c, h in host.calls if c in LETTER)


def test_an_empty_plan_plays_nothing() -> None:
    registrar = Registrar()
    host = fake(games=0)
    result = driver(registrar).run_attempt(lambda: host)
    assert result.records == []
    assert result.rows == 0
    assert result.replays == 0
    assert registrar.events == []


def test_a_host_failure_fails_the_attempt_and_releases_the_buffers_and_a_replay_is_clean() -> None:
    registrar = Registrar()
    drv = driver(registrar)
    clean = sorted_records(drv.run_attempt(fake).records)
    registrar.events.clear()
    with pytest.raises(AttemptFailed) as caught:
        drv.run_attempt(lambda: fake(fail_at=("apply", 3)))
    assert caught.value.phase == "apply"
    assert isinstance(caught.value.__cause__, FakeHostError)
    assert [e[0] for e in registrar.events] == ["register", "register", "unregister", "unregister"]
    again = sorted_records(drv.run_attempt(fake).records)
    assert again == clean
    assert drv.attempts == 3


def test_a_failed_attempt_returns_no_records() -> None:
    drv = driver()
    with pytest.raises(AttemptFailed):
        drv.run_attempt(lambda: fake(fail_at=("wait", 5)))


def test_a_failing_factory_and_a_failing_release_are_attempt_failures() -> None:
    drv = driver()

    def broken() -> FakeHost:
        raise FakeHostError("no host")

    with pytest.raises(AttemptFailed) as caught:
        drv.run_attempt(broken)
    assert caught.value.phase == "start"

    class Bad(Registrar):
        def unregister(self, address: int) -> None:
            raise OSError("driver said no")

    with pytest.raises(AttemptFailed) as released:
        driver(Bad()).run_attempt(fake)
    assert released.value.phase == "unregister"


def test_a_failing_registration_unwinds_the_halves_already_registered() -> None:
    class Second(Registrar):
        def register(self, address: int, nbytes: int) -> None:
            if any(e[0] == "register" for e in self.events):
                raise OSError("cannot pin")
            super().register(address, nbytes)

    registrar = Second()
    with pytest.raises(AttemptFailed) as caught:
        driver(registrar).run_attempt(fake)
    assert caught.value.phase == "register"
    assert [e[0] for e in registrar.events] == ["register", "unregister"]


def test_nonfinite_probabilities_fail_before_they_reach_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inf = inference()
    original = inf.forward_rows

    def nan(role: str, index: int, items: Sequence[EncodedQuery]) -> Any:
        logits, value, probabilities = original(role, index, items)
        return logits, value, probabilities * float("nan")

    monkeypatch.setattr(inf, "forward_rows", nan)
    host = fake()
    with pytest.raises(AttemptFailed) as caught:
        NativeDriver(inf, PoolQuerySource(queries()), NullRegistrar(), False).run_attempt(
            lambda: host
        )
    assert caught.value.phase == "answers"
    assert "apply" not in [c for c, _ in host.calls]


class Corrupt(FakeHost):
    """A host whose row descriptions break one rule of the contract."""

    mode = ""

    def rows(self, half: int) -> list[RowInfo]:
        rows = super().rows(half)
        if self.mode == "count":
            return rows[:-1]
        if self.mode == "offset":
            return [dataclasses.replace(rows[0], offset=rows[0].offset + 1), *rows[1:]]
        if self.mode == "bucket":
            return [dataclasses.replace(rows[0], bucket=7), *rows[1:]]
        return rows


@pytest.mark.parametrize("mode", ["count", "offset", "bucket"])
def test_rows_that_break_the_contract_fail_the_attempt(mode: str) -> None:
    def make() -> Corrupt:
        host = Corrupt.from_pool(queries(), games=4, decisions=2, slots=4, seed=2, buckets=WIDTHS)
        host.mode = mode
        return host

    with pytest.raises(AttemptFailed) as caught:
        driver().run_attempt(make)
    assert caught.value.phase == "rows"


def test_a_query_that_does_not_match_its_row_fails_the_attempt() -> None:
    class Wrong:
        def queries(self, half: int, rows: Sequence[Any]) -> list[EncodedQuery]:
            return [queries()[0]] * len(rows)

    class Short:
        def queries(self, half: int, rows: Sequence[Any]) -> list[EncodedQuery]:
            return []

    for source in (Wrong(), Short()):
        with pytest.raises(AttemptFailed) as caught:
            NativeDriver(inference(), source, NullRegistrar(), False).run_attempt(fake)
        assert caught.value.phase == "queries"


def test_a_short_answer_buffer_fails_the_attempt() -> None:
    class Small(FakeHost):
        def answers(self, half: int) -> memoryview:
            return super().answers(half)[:1]

    with pytest.raises(AttemptFailed) as caught:
        driver().run_attempt(
            lambda: Small.from_pool(
                queries(), games=4, decisions=2, slots=4, seed=1, buckets=WIDTHS
            )
        )
    assert caught.value.phase == "answers"


def test_the_fake_enforces_the_hosts_state_machine() -> None:
    host = fake()
    with pytest.raises(FakeHostError, match="wait while idle"):
        host.wait(0)
    with pytest.raises(FakeHostError, match="no half-wave"):
        host.advance(2)
    assert host.advance(0) is True
    with pytest.raises(FakeHostError, match="advance while running"):
        host.advance(0)
    waited = host.wait(0)
    assert waited.rows == len(host.rows(0)) > 0
    assert waited.live >= waited.rows
    with pytest.raises(FakeHostError, match="invalid probabilities"):
        host.apply(0)
    wide = FakeHost([[("battle", 99)]], slots=1, buckets=(16,))
    wide.advance(0)
    with pytest.raises(FakeHostError, match="out of range"):
        wide.wait(0)
    with pytest.raises(FakeHostError, match="at least one decision"):
        FakeHost([[]], slots=1, buckets=(16,))


def test_the_pool_source_refuses_a_row_it_has_no_query_for() -> None:
    source = PoolQuerySource(queries())
    row = RowInfo("battle", 16, 0, 0, 0, 10_000, 0)
    with pytest.raises(KeyError):
        source.queries(0, [row])


def test_registrars_on_the_cpu_twin() -> None:
    assert isinstance(make_registrar(torch.device("cpu")), NullRegistrar)
    reg = NullRegistrar()
    reg.register(1, 4)
    reg.unregister(1)


def test_every_row_is_answered_with_its_own_probabilities() -> None:
    inf = inference()
    host = fake(slots=2, games=2)
    NativeDriver(inf, PoolQuerySource(queries()), NullRegistrar(), False).run_attempt(lambda: host)
    assert host.applied_values > 0
    assert host.last_row_sums
    assert all(abs(s - 1.0) < 1e-3 for s in host.last_row_sums)


# -- environment: R-inv and the fingerprint ---------------------------------------------------


def counting_rinv(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = rinv.run_rinv

    def run(
        inf: BucketedInference,
        items: Sequence[EncodedQuery],
        checks: int,
        seed: int,
        graph_queries: Sequence[EncodedQuery],
    ) -> Any:
        calls.append(checks)
        return original(inf, items, checks, seed, graph_queries)

    monkeypatch.setattr(rinv, "run_rinv", run)
    return calls


def test_the_environment_is_checked_once_and_written_into_each_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = counting_rinv(monkeypatch)
    drv = driver()
    first = tmp_path / "g1"
    second = tmp_path / "g2"
    first.mkdir()
    second.mkdir()
    one = drv.ensure_environment(first, pool(), checks=40, seed=1)
    assert one["r_inv"]["result"] == "passed"
    assert one["graph_config_hash"] == drv.inference.config_hash
    assert fp.read_fingerprint(first / fp.FINGERPRINT_FILE) == one
    two = drv.ensure_environment(
        second, pool(), checks=40, seed=1, committed=first / fp.FINGERPRINT_FILE
    )
    assert two == one
    assert calls == [40]  # the same environment: R-inv is not run again


def test_r_inv_runs_again_when_the_fingerprint_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = counting_rinv(monkeypatch)
    drv = driver()
    original = fp.fingerprint
    state = {"calls": 0}

    def changing(graph_hash: str, r_inv: Any) -> dict[str, Any]:
        state["calls"] += 1
        document = original(graph_hash, r_inv)
        if state["calls"] > 2:
            document["torch_version"] = "other"
        return document

    monkeypatch.setattr(fp, "fingerprint", changing)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        drv.ensure_environment(tmp_path / name, pool(), checks=20, seed=1)
    assert calls == [20, 20]
    written = fp.read_fingerprint(tmp_path / "b" / fp.FINGERPRINT_FILE)
    assert written["torch_version"] == "other"


def test_a_changed_environment_is_refused_unless_accepted(tmp_path: Path) -> None:
    drv = driver()
    (tmp_path / "g1").mkdir()
    document = drv.ensure_environment(tmp_path / "g1", pool(), checks=20, seed=1)
    document["torch_version"] = "elsewhere"
    (tmp_path / "old").mkdir()
    committed = fp.write_fingerprint(tmp_path / "old", document)
    (tmp_path / "g2").mkdir()
    with pytest.raises(EnvironmentChanged):
        drv.ensure_environment(
            tmp_path / "g2", pool(), checks=20, seed=1, committed=Path(committed)
        )
    assert not (tmp_path / "g2" / fp.FINGERPRINT_FILE).exists()
    accepted = drv.ensure_environment(
        tmp_path / "g2", pool(), checks=20, seed=1, committed=Path(committed), accept_change=True
    )
    assert accepted["torch_version"] == torch.__version__


def test_a_failed_r_inv_writes_nothing_and_stops_native_play(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rinv, "run_rinv", lambda *a, **k: rinv.RinvReport())
    (tmp_path / "g").mkdir()
    with pytest.raises(RinvFailed):
        driver().ensure_environment(tmp_path / "g", pool(), checks=20, seed=1)
    assert not (tmp_path / "g" / fp.FINGERPRINT_FILE).exists()


def test_the_host_smoke_command_runs_the_driver_twice_on_the_fake_host(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tiny_config(tmp_path / "c.json")
    out = tmp_path / "smoke.json"
    code = main(
        [
            "host-smoke",
            "--device",
            "cpu",
            "--config",
            str(config),
            "--rows",
            "2",
            "--views",
            "6",
            "--games",
            "6",
            "--decisions",
            "2",
            "--slots",
            "3",
            "--checks",
            "30",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    document = json.loads(out.read_text())
    assert document["identical_rerun"] is True
    assert document["games"] == 6
    assert document["fingerprint"]["r_inv"]["result"] == "passed"
    assert json.loads(capsys.readouterr().out)["identical_rerun"] is True


def test_play_needs_the_environment_gate_by_default(tmp_path: Path) -> None:
    gated = NativeDriver(inference(), PoolQuerySource(queries()), NullRegistrar())
    with pytest.raises(EnvironmentChanged, match="ensure_environment"):
        gated.run_attempt(fake)
    assert gated.attempts == 0
    (tmp_path / "g").mkdir()
    gated.ensure_environment(tmp_path / "g", pool(), checks=20, seed=1)
    assert len(gated.run_attempt(fake).records) == 7


def test_a_failure_keeps_the_rule_that_broke_and_the_factory_runs_once() -> None:
    built: list[int] = []

    def make() -> Corrupt:
        built.append(1)
        host = Corrupt.from_pool(queries(), games=4, decisions=2, slots=4, seed=2, buckets=WIDTHS)
        host.mode = "offset"
        return host

    with pytest.raises(AttemptFailed, match="offsets are not contiguous"):
        driver().run_attempt(make)
    assert built == [1]


def test_duplicate_rows_and_unknown_roles_fail_the_attempt() -> None:
    class Twice(Corrupt):
        def rows(self, half: int) -> list[RowInfo]:
            rows = FakeHost.rows(self, half)
            if self.mode == "twice":
                return [rows[0], dataclasses.replace(rows[0], offset=rows[0].candidates)]
            return [dataclasses.replace(r, role="other") for r in rows]

    for mode in ("twice", "role"):
        host = Twice.from_pool(queries(), games=4, decisions=2, slots=4, seed=2, buckets=WIDTHS)
        host.mode = mode
        with pytest.raises(AttemptFailed) as caught:
            driver().run_attempt(partial(identity, host))
        assert caught.value.phase == "rows"


def test_an_unwritable_or_wrongly_typed_answer_view_fails_the_attempt() -> None:
    class Bytes(FakeHost):
        def answers(self, half: int) -> memoryview:
            return super().answers(half).cast("B")

    class Frozen(FakeHost):
        def answers(self, half: int) -> memoryview:
            return super().answers(half).toreadonly()

    for cls in (Bytes, Frozen):
        with pytest.raises(AttemptFailed, match="writable float32") as caught:
            driver().run_attempt(
                partial(
                    cls.from_pool, queries(), games=4, decisions=2, slots=4, seed=1, buckets=WIDTHS
                )
            )
        assert caught.value.phase == "answers"


def test_probabilities_that_do_not_sum_to_one_fail_before_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inf = inference()
    original = inf.forward_rows

    def skewed(role: str, index: int, items: Sequence[EncodedQuery]) -> Any:
        logits, value, probabilities = original(role, index, items)
        return logits, value, probabilities * 0.5

    monkeypatch.setattr(inf, "forward_rows", skewed)
    host = fake()
    with pytest.raises(AttemptFailed, match="sum to one"):
        NativeDriver(inf, PoolQuerySource(queries()), NullRegistrar(), False).run_attempt(
            lambda: host
        )
    assert "apply" not in [c for c, _ in host.calls]


def test_a_failure_with_the_other_half_running_and_a_failing_release_keeps_the_cause() -> None:
    class Bad(Registrar):
        def unregister(self, address: int) -> None:
            raise OSError("driver said no")

    with pytest.raises(AttemptFailed) as caught:
        driver(Bad()).run_attempt(partial(fake, fail_at=("advance", 2)))
    assert caught.value.phase == "advance"
    assert isinstance(caught.value.__cause__, FakeHostError)


def test_the_smoke_command_reports_a_failed_environment_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rinv, "run_rinv", lambda *a, **k: rinv.RinvReport())
    code = main(
        [
            "host-smoke",
            "--device",
            "cpu",
            "--config",
            str(tiny_config(tmp_path / "c.json")),
            "--rows",
            "2",
            "--views",
            "4",
            "--games",
            "2",
            "--decisions",
            "1",
            "--slots",
            "2",
        ]
    )
    assert code == 1
