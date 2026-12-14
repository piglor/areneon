"""The R-inv result cache: a hit adopts the entry, any changed input is a miss (K1 round 2)."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import rinv, setup
from areneon_ml.native_play import startup_cache as sc
from areneon_ml.native_play import wave_host as wh
from areneon_ml.native_play.fake_host import PoolQuerySource
from areneon_ml.native_play.host import NativeDriver

from tests.ml.model.support import game
from tests.ml.native_play import test_wave_host as twh
from tests.ml.native_play.support import inference, networks, pool

PASSED = fp.r_inv_entry(True, 20, "a" * 64)
FAILED = fp.r_inv_entry(False, 5, "a" * 64)


def key(**changes: Any) -> str:
    base = fp.fingerprint("b" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    args: dict[str, Any] = {
        "base": base,
        "networks": networks(),
        "fillers": setup.fillers(networks(), game()),
        "pool_identity": "pool",
        "checks": 20,
        "seed": 1,
    }
    args.update(changes)
    return sc.rinv_key(**args)


def test_the_key_is_stable_for_the_same_inputs() -> None:
    assert key() == key()


def test_the_key_covers_checks_seed_and_pool() -> None:
    assert len({key(), key(checks=21), key(seed=2), key(pool_identity="other")}) == 4


def test_the_key_covers_the_environment_fingerprint() -> None:
    other = fp.fingerprint("c" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    assert key(base=other) != key()
    changed = copy.deepcopy(other)
    changed["torch_version"] = "0.0.0"
    assert key(base=changed) != key(base=other)


def test_the_key_ignores_only_the_r_inv_entry_of_the_fingerprint() -> None:
    a = fp.fingerprint("b" * 64, fp.r_inv_entry(False, 0, "0" * 64))
    b = fp.fingerprint("b" * 64, PASSED)
    assert key(base=a) == key(base=b)


def test_the_key_covers_the_weights() -> None:
    nets = {role: copy.deepcopy(net) for role, net in networks().items()}
    with torch.no_grad():
        next(iter(nets["battle"].parameters())).add_(1.0)
    assert key(networks=nets) != key()


def test_the_key_covers_the_fillers() -> None:
    fillers = setup.fillers(networks(), game())
    fillers["battle"] = pool()[-1]
    assert key(fillers=fillers) != key()


def test_the_key_covers_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    before = key()
    monkeypatch.setattr(sc, "code_digest", lambda: "changed")
    assert key() != before


def test_the_code_digest_names_every_module_source() -> None:
    assert len(sc.code_digest()) == 64


def test_a_stored_entry_is_found_and_other_keys_miss(tmp_path: Path) -> None:
    cache = sc.RinvCache(tmp_path / "cache")
    cache.store(key(), PASSED)
    assert cache.lookup(key()) == PASSED
    assert cache.lookup(key(seed=2)) is None


def entry(r_inv: dict[str, Any], **more: Any) -> str:
    return json.dumps({"format": sc.CACHE_FORMAT, "key": "K", "r_inv": r_inv, **more})


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "[]",
        json.dumps({"format": "other", "key": "K", "r_inv": PASSED}),
        json.dumps({"format": sc.CACHE_FORMAT, "key": "other", "r_inv": PASSED}),
        json.dumps(
            {"format": sc.CACHE_FORMAT, "key": "K", "r_inv": fp.r_inv_entry(False, 5, "a" * 64)}
        ),
        json.dumps({"format": sc.CACHE_FORMAT, "key": "K", "r_inv": {**PASSED, "queries": 0}}),
        json.dumps(
            {"format": sc.CACHE_FORMAT, "key": "K", "r_inv": {**PASSED, "report_sha256": "x"}}
        ),
        json.dumps({"format": sc.CACHE_FORMAT, "key": "K", "r_inv": {"result": "passed"}}),
        json.dumps({"format": sc.CACHE_FORMAT, "key": "K", "r_inv": PASSED, "extra": 1}),
    ],
)
def test_a_malformed_or_failed_entry_is_a_miss(tmp_path: Path, body: str) -> None:
    cache = sc.RinvCache(tmp_path)
    (tmp_path / f"{key()}.json").write_text(body.replace('"K"', f'"{key()}"'), encoding="utf-8")
    assert cache.lookup(key()) is None


def test_a_failed_entry_is_never_stored(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="passed"):
        sc.RinvCache(tmp_path).store(key(), fp.r_inv_entry(False, 5, "a" * 64))


def test_a_bad_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="64"):
        sc.RinvCache(tmp_path).lookup("../x")


def test_the_driver_adopts_a_cached_entry_without_running_rinv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = NativeDriver(inference(rows=1), PoolQuerySource(pool()))

    def refuse(*_: Any) -> None:
        raise AssertionError("R-inv ran")

    monkeypatch.setattr(rinv, "run_rinv", refuse)
    environment = driver.ensure_environment(tmp_path, [], 20, 1, cached=PASSED)
    assert environment["r_inv"] == PASSED
    assert fp.read_fingerprint(tmp_path / fp.FINGERPRINT_FILE)["r_inv"] == PASSED


def test_the_driver_runs_rinv_without_a_cached_entry(tmp_path: Path) -> None:
    driver = NativeDriver(inference(rows=1), PoolQuerySource(pool()))
    environment = driver.ensure_environment(tmp_path, pool(), 20, 1)
    assert environment["r_inv"]["result"] == "passed"


# -- the wave host with a cache ------------------------------------------------------------------


def cached_ports(calls: list[str], identity: str = "pool") -> wh.Ports:
    base = twh.ports()

    def pool_of(*args: Any) -> Any:
        calls.append("pool")
        return base.pool_of(*args)

    return wh.Ports(base.networks_of, pool_of, base.make_port, lambda *_: identity)


def play(
    tmp_path: Path, env_name: str, ports: wh.Ports, *extra: str
) -> tuple[int, str, str, bytes]:
    env = tmp_path / env_name / "inference-env.json"
    out, err = io.StringIO(), io.StringIO()
    argv = ["--dex", "dex.json", "--rows", "1", "--rinv-checks", "20", *extra]
    text = json.dumps(twh.request(3, env)) + "\n"
    code = wh.run(argv, io.StringIO(text), out, err, ports)
    return code, out.getvalue(), err.getvalue(), env.read_bytes() if env.exists() else b""


def counting(ran: list[int], real: Any) -> Any:
    def run(*args: Any) -> Any:
        ran.append(1)
        return real(*args)

    return run


def without_timing(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k != "stages"}


def test_a_second_host_with_the_same_inputs_adopts_the_result_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = str(tmp_path / "cache")
    calls: list[str] = []
    first = play(tmp_path, "a", cached_ports(calls), "--rinv-cache", cache)
    assert first[0] == 0, first[2]
    assert calls == ["pool"]
    real = rinv.run_rinv
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, real))
    second = play(tmp_path, "b", cached_ports(calls), "--rinv-cache", cache)
    assert second[0] == 0, second[2]
    assert calls == ["pool"], "the pool was encoded again"
    assert ran == [], "R-inv ran on a hit"
    assert [without_timing(e) for e in twh.lines_of(second[1])] == [
        without_timing(e) for e in twh.lines_of(first[1])
    ]
    assert second[3] == first[3]


@pytest.mark.parametrize(
    ("extra", "identity"),
    [(("--rinv-checks", "21"), "pool"), (("--seed", "2"), "pool"), ((), "other-pool")],
)
def test_a_changed_input_misses_the_cache_and_runs_rinv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: tuple[str, ...], identity: str
) -> None:
    cache = str(tmp_path / "cache")
    calls: list[str] = []
    assert play(tmp_path, "a", cached_ports(calls), "--rinv-cache", cache)[0] == 0
    real = rinv.run_rinv
    ran: list[int] = []
    monkeypatch.setattr(rinv, "run_rinv", counting(ran, real))
    code, _, err, _ = play(
        tmp_path, "b", cached_ports(calls, identity), "--rinv-cache", cache, *extra
    )
    assert code == 0, err
    assert ran == [1]
    assert calls == ["pool", "pool"]


def test_without_a_cache_directory_rinv_always_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(sc.CACHE_ENV, raising=False)
    calls: list[str] = []
    for name in ("a", "b"):
        assert play(tmp_path, name, cached_ports(calls))[0] == 0
    assert calls == ["pool", "pool"]


def test_the_environment_variable_names_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(sc.CACHE_ENV, str(tmp_path / "cache"))
    calls: list[str] = []
    for name in ("a", "b"):
        assert play(tmp_path, name, cached_ports(calls))[0] == 0
    assert calls == ["pool"]


def test_ports_without_a_pool_identity_never_use_the_cache(tmp_path: Path) -> None:
    calls: list[str] = []
    ports = cached_ports(calls)
    bare = wh.Ports(ports.networks_of, ports.pool_of, ports.make_port)
    for name in ("a", "b"):
        assert play(tmp_path, name, bare, "--rinv-cache", str(tmp_path / "cache"))[0] == 0
    assert calls == ["pool", "pool"]
    assert not (tmp_path / "cache").exists()


def test_a_corrupt_cache_entry_is_measured_again_and_rewritten(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    calls: list[str] = []
    assert play(tmp_path, "a", cached_ports(calls), "--rinv-cache", str(cache))[0] == 0
    for entry in cache.glob("*.json"):
        entry.write_text("{}", encoding="utf-8")
    assert play(tmp_path, "b", cached_ports(calls), "--rinv-cache", str(cache))[0] == 0
    assert calls == ["pool", "pool"]
    assert play(tmp_path, "c", cached_ports(calls), "--rinv-cache", str(cache))[0] == 0
    assert calls == ["pool", "pool"]


def test_the_default_pool_identity_covers_views_seed_and_encoders() -> None:
    args = wh.parse_args(["--dex", "d", "--rinv-views", "5"])
    nets, g = networks(), game()
    base = wh.rinv_pool_identity(args, nets, g)
    assert wh.rinv_pool_identity(args, nets, g) == base
    assert (
        wh.rinv_pool_identity(wh.parse_args(["--dex", "d", "--rinv-views", "6"]), nets, g) != base
    )
    assert (
        wh.rinv_pool_identity(
            wh.parse_args(["--dex", "d", "--rinv-views", "5", "--seed", "2"]), nets, g
        )
        != base
    )


# -- bucket rows sized to the wave ----------------------------------------------------------------


def seen_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, games: int = 5
) -> list[int]:
    # the row counts are under test here, not R-inv (the CPU twin passes it only at one row)
    monkeypatch.setattr(
        rinv, "run_rinv", lambda *_: rinv.RinvReport(queries=1, distinct=1, replays=1)
    )
    found: list[int] = []
    base = twh.fake_port()

    def make(req: wh.WaveRequest, context: wh.PortContext) -> Any:
        found.extend(b.rows for b in context.buckets)
        return base(req, context)

    out, err = io.StringIO(), io.StringIO()
    argv = ["--dex", "dex.json", "--rinv-checks", "20", *extra]
    text = json.dumps(twh.request(games, tmp_path / "inference-env.json")) + "\n"
    ports = twh.ports(make)
    code = wh.run(argv, io.StringIO(text), out, err, ports)
    assert code == 0, err.getvalue()
    return found


def test_rows_auto_is_two_rows_per_slot_of_the_wave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5 games: 3 slots (the two half-waves share the games), at most 2 seats each: 6 rows
    assert set(seen_rows(tmp_path, monkeypatch, "--rows", "auto")) == {6}


def test_rows_auto_follows_the_slot_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(seen_rows(tmp_path, monkeypatch, "--rows", "auto", "--slots", "2")) == {4}


def test_a_given_row_count_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(seen_rows(tmp_path, monkeypatch, "--rows", "3")) == {3}


def test_the_rows_are_never_more_than_the_default() -> None:
    assert wh.auto_rows(10_000) == 512
    assert wh.auto_rows(1) == 2


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_a_bad_rows_value_is_refused(value: str) -> None:
    with pytest.raises(SystemExit):
        wh.parse_args(["--dex", "d", "--rows", value])
