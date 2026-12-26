"""The wave host entry point against fakes: the request, the half-wave loop, the events (MC-8)."""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.native_play import fingerprint as fp
from areneon_ml.native_play import queries, rinv
from areneon_ml.native_play import wave_host as wh
from areneon_ml.native_play.arena import ArenaQuerySource
from areneon_ml.native_play.buckets import DEFAULT_CANDIDATE_BUCKETS, bucket_index, make_buckets
from areneon_ml.native_play.fake_host import FakeHost, PoolQuerySource
from areneon_ml.native_play.host import HostPort, QuerySource
from areneon_ml.native_play.inference import token_rows_of

from tests.ml.model.support import game
from tests.ml.native_play.support import networks, pool
from tests.ml.native_play.support import views as support_views

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = json.loads((REPO / "fixtures" / "native-loop" / "wave-request.json").read_text())


def request(games: int = 5, env: Path | None = None) -> dict[str, Any]:
    entries = [
        {
            "game": g,
            "seed": f"sodium,{g + 1:032x}",
            "teams": {"p1": 0, "p2": 1},
            "seats": {"p1": 0, "p2": 0},
            "baseline_seed": 0,
        }
        for g in range(games)
    ]
    teams = [
        {"index": i, "hash": f"{i:064x}", "packed": f"packed{i}", "sets": [{"species": "A"}]}
        for i in (0, 1)
    ]
    return {
        "request_format": "wave-request/1",
        "generation": 1,
        "attempt": 1,
        "ledger_hash": "ledger",
        "policy_id": "policy:test",
        "threads": 2,
        "sampling": {"mode": "argmax", "temperature_ppm": 1_000_000, "truncation_min_ppm": 0},
        "inference_env_path": str(env or "inference-env.json"),
        "teams": teams,
        "entries": entries,
    }


class Complete(FakeHost):
    """The fake host with the record fields the wave host reads (the Rust record's own)."""

    def take_records(self) -> list[Any]:
        return [
            {**r, "team_indices": {"p1": 0, "p2": 1}, "seed": "s", "attempt": 1}
            for r in super().take_records()
        ]

    def stats(self) -> dict[str, int]:
        return {"games_finished": 3, "engine_ns": 11, "reducer_encoder_ns": 22, "sampler_ns": 33}


def fake_port(
    fail_at: tuple[str, int] | None = None, wrong_pool_index: bool = False
) -> wh.PortFactory:
    def make(req: wh.WaveRequest, context: wh.PortContext) -> tuple[HostPort, QuerySource]:
        queries = [q for q in pool() if q.pending.shape[0] <= context.buckets[-1].max_candidates]
        host = Complete.from_pool(
            queries,
            games=len(req.entries),
            decisions=3,
            slots=context.slots,
            seed=5,
            buckets=[b.max_candidates for b in context.buckets],
            fail_at=fail_at,
        )
        return host, PoolQuerySource(queries)

    return make


def ports(make: wh.PortFactory | None = None) -> wh.Ports:
    def pool_of(*_: Any) -> list[EncodedQuery]:
        return pool()

    return wh.Ports(lambda _args: (networks(), game()), pool_of, make or fake_port())


def run(
    tmp_path: Path, text: str, make: wh.PortFactory | None = None, *extra: str
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    argv = ["--dex", "dex.json", "--rows", "1", "--rinv-checks", "20", *extra]
    code = wh.run(argv, io.StringIO(text), out, err, ports(make))
    return code, out.getvalue(), err.getvalue()


def lines_of(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines()]


def test_the_example_request_parses() -> None:
    parsed = wh.parse_request(json.dumps(EXAMPLE))
    assert parsed.generation == 3
    assert parsed.entries[1].seats == (1, 0)
    assert parsed.sampling.temperature_ppm == 500_000
    assert "max_turns" not in EXAMPLE
    assert parsed.max_turns == wh.DEFAULT_MAX_TURNS == 100


def test_a_request_names_the_limit_it_plays() -> None:
    document = copy.deepcopy(EXAMPLE)
    document["max_turns"] = 6
    assert wh.parse_request(json.dumps(document)).max_turns == 6


@pytest.mark.parametrize("bad", [0, -1, 1.5, "6", None, True, 2**32])
def test_a_max_turns_that_is_not_a_positive_whole_number_is_refused(bad: Any) -> None:
    document = copy.deepcopy(EXAMPLE)
    document["max_turns"] = bad
    with pytest.raises(wh.WaveRequestError, match="max_turns"):
        wh.parse_request(json.dumps(document))


def test_an_open_entry_is_parsed_and_the_python_host_refuses_to_play_it() -> None:
    document = copy.deepcopy(EXAMPLE)
    assert not any(entry.open for entry in wh.parse_request(json.dumps(document)).entries)
    document["entries"][0]["regime"] = "open"
    with pytest.raises(wh.WaveRequestError, match="closed-sheet entries only"):
        wh.parse_request(json.dumps(document))


@pytest.mark.parametrize("bad", ["closed", "", 1, None])
def test_an_entry_regime_is_open_or_absent(bad: Any) -> None:
    document = copy.deepcopy(EXAMPLE)
    document["entries"][0]["regime"] = bad
    with pytest.raises(wh.WaveRequestError, match="regime is open"):
        wh.parse_request(json.dumps(document))


def mutate(path: str, value: Any) -> str:
    document = copy.deepcopy(EXAMPLE)
    target: Any = document
    *head, last = path.split(".")
    for part in head:
        target = target[int(part)] if part.isdigit() else target[part]
    if value is KeyError:
        del target[last]
    else:
        target[int(last) if last.isdigit() else last] = value
    return json.dumps(document)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        json.dumps({**EXAMPLE, "request_format": "wave-request/2"}),
        json.dumps({**EXAMPLE, "extra": 1}),
        mutate("generation", 1.5),
        mutate("generation", True),
        mutate("threads", 0),
        mutate("policy_id", ""),
        mutate("sampling.mode", "greedy"),
        mutate("sampling.temperature_ppm", 0),
        mutate("sampling.truncation_min_ppm", 1_000_000),
        mutate("sampling.extra", 1),
        mutate("entries.0.seats.p1", 4),
        mutate("entries.0.seats.p2", "0"),
        mutate("entries.0.baseline_seed", 2**32),
        mutate("entries.0.teams.p1", 99),
        mutate("entries.0.extra", 1),
        mutate("entries.0.seed", ""),
        mutate("teams.0.sets", []),
        mutate("teams.1.index", 0),
        mutate("teams", []),
        mutate("teams.0.extra", 1),
        mutate("entries", {}),
        mutate("entries.1.game", 0),
    ],
)
def test_a_malformed_request_is_refused_with_a_rule(text: str) -> None:
    with pytest.raises(wh.WaveRequestError):
        wh.parse_request(text)


def test_an_argmax_request_has_no_temperature() -> None:
    document = copy.deepcopy(EXAMPLE)
    document["sampling"] = {"mode": "argmax", "temperature_ppm": 500_000, "truncation_min_ppm": 0}
    with pytest.raises(wh.WaveRequestError):
        wh.parse_request(json.dumps(document))


def test_a_wave_plays_and_emits_records_then_done(tmp_path: Path) -> None:
    env = tmp_path / "inference-env.json"
    code, out, err = run(tmp_path, json.dumps(request(5, env)) + "\n")
    assert code == 0, err
    events = lines_of(out)
    assert [e["kind"] for e in events] == ["record"] * 5 + ["done"]
    assert sorted(e["record"]["plan_index"] for e in events[:5]) == [0, 1, 2, 3, 4]
    done = events[-1]
    assert done["games"] == 5
    assert done["stats"]["games_finished"] == 3
    assert done["stats"]["policy_rows"] > 0
    assert all(not name.endswith("_ns") for name in done["stats"])
    stages = done["stages"]
    assert set(stages) == {"engine_ns", "reducer_encoder_ns", "policy_ns", "sampler_ns"}
    assert (stages["engine_ns"], stages["reducer_encoder_ns"], stages["sampler_ns"]) == (11, 22, 33)
    assert stages["policy_ns"] > 0
    assert env.exists()
    assert fp.read_fingerprint(env)["r_inv"]["result"] is not None
    # a JCS line: sorted keys, no spaces
    assert out.splitlines()[0] == json.dumps(events[0], sort_keys=True, separators=(",", ":"))


def test_a_rerun_of_the_attempt_accepts_the_same_environment(tmp_path: Path) -> None:
    text = json.dumps(request(2, tmp_path / "inference-env.json"))
    assert run(tmp_path, text)[0] == 0
    assert run(tmp_path, text)[0] == 0


def test_a_different_environment_file_is_refused(tmp_path: Path) -> None:
    env = tmp_path / "inference-env.json"
    env.write_text(json.dumps({"gpu_name": "elsewhere"}), encoding="utf-8")
    code, out, err = run(tmp_path, json.dumps(request(2, env)))
    assert code == 1
    assert out == ""
    assert "inference environment" in err


def test_the_environment_file_has_its_own_name(tmp_path: Path) -> None:
    code, out, err = run(tmp_path, json.dumps(request(2, tmp_path / "other.json")))
    assert code == 2
    assert out == ""
    assert "inference-env.json" in err


def test_a_malformed_request_exits_non_zero_with_nothing_on_stdout(tmp_path: Path) -> None:
    for text in ("", "not json\n", json.dumps({**request(), "extra": 1})):
        code, out, err = run(tmp_path, text)
        assert code == 2
        assert out == ""
        assert err.startswith("areneon wave host:")


def test_a_host_error_mid_wave_emits_no_record(tmp_path: Path) -> None:
    env = tmp_path / "inference-env.json"
    code, out, err = run(tmp_path, json.dumps(request(6, env)), fake_port(("apply", 3)))
    assert code == 1
    assert out == ""
    assert "attempt failed" in err


def test_an_unexpected_error_names_only_its_type(tmp_path: Path) -> None:
    def boom(req: wh.WaveRequest, context: wh.PortContext) -> tuple[HostPort, QuerySource]:
        raise ZeroDivisionError("secret value 1234")

    code, out, err = run(tmp_path, json.dumps(request(2, tmp_path / "inference-env.json")), boom)
    assert code == 1
    assert out == ""
    assert "1234" not in err


def test_a_record_the_plan_did_not_ask_for_fails_the_attempt(tmp_path: Path) -> None:
    class Extra(Complete):
        def take_records(self) -> list[Any]:
            return [*super().take_records(), {"plan_index": 99, "team_indices": {"p1": 0, "p2": 1}}]

    def make(req: wh.WaveRequest, context: wh.PortContext) -> tuple[HostPort, QuerySource]:
        port, source = fake_port()(req, context)
        extra = Extra.__new__(Extra)
        extra.__dict__.update(port.__dict__)
        return extra, source

    env = tmp_path / "inference-env.json"
    code, out, err = run(tmp_path, json.dumps(request(3, env)), make)
    assert code == 1
    assert out == ""
    assert "plan" in err


def test_a_record_with_another_team_pair_shape_fails(tmp_path: Path) -> None:
    class Odd(Complete):
        def take_records(self) -> list[Any]:
            return [{**r, "team_indices": {"p1": 7, "p2": 1}} for r in super().take_records()]

    def make(req: wh.WaveRequest, context: wh.PortContext) -> tuple[HostPort, QuerySource]:
        queries = [q for q in pool() if q.pending.shape[0] <= context.buckets[-1].max_candidates]
        host = Odd.from_pool(
            queries, 2, 3, context.slots, 5, buckets=[b.max_candidates for b in context.buckets]
        )
        return host, PoolQuerySource(queries)

    code, out, _ = run(tmp_path, json.dumps(request(2, tmp_path / "inference-env.json")), make)
    assert code == 1
    assert out == ""


def test_an_empty_request_plays_nothing(tmp_path: Path) -> None:
    document = request(0, tmp_path / "inference-env.json")
    document["teams"] = []
    code, out, err = run(tmp_path, json.dumps(document))
    assert code == 0, err
    assert lines_of(out) == [{"games": 0, "kind": "done"}]


def test_the_slots_are_the_games_in_flight() -> None:
    assert wh.slots_for(1, 64) == 1
    assert wh.slots_for(5, 64) == 3
    assert wh.slots_for(1000, 64) == 64


def test_stats_split_into_counters_and_stages() -> None:
    counters, stages = wh.split_stats({"games_finished": 4, "engine_ns": 5}, policy_ns=9)
    assert counters == {"games_finished": 4}
    assert stages == {"engine_ns": 5, "reducer_encoder_ns": 0, "policy_ns": 9, "sampler_ns": 0}
    with pytest.raises(wh.WaveHostError):
        wh.split_stats({"Bad Name": 1}, policy_ns=0)
    with pytest.raises(wh.WaveHostError):
        wh.split_stats({"x": -1}, policy_ns=0)


def test_the_plan_row_of_an_entry() -> None:
    parsed = wh.parse_request(json.dumps(request(1)))
    row = wh.plan_row(parsed, parsed.entries[0], {0: 0, 1: 1})
    assert row == (
        0,
        "sodium," + "0" * 31 + "1",
        1,
        "ledger",
        [0, 1],
        [f"{0:064x}", f"{1:064x}"],
        [0, 0],
        None,
    )
    document = request(1)
    document["entries"][0]["seats"]["p2"] = 2
    document["entries"][0]["baseline_seed"] = 77
    random_legal = wh.parse_request(json.dumps(document))
    row = wh.plan_row(random_legal, random_legal.entries[0], {0: 0, 1: 1})
    assert row[6:] == ([0, 2], 77)


class FakeNative(types.ModuleType):
    """``areneon_loop_py`` as far as construction goes: remembers its arguments."""

    class Host:
        built: ClassVar[list[tuple[Any, ...]]] = []
        keywords: ClassVar[list[dict[str, Any]]] = []

        def __init__(self, *args: Any, **keywords: Any) -> None:
            FakeNative.Host.built.append(args)
            FakeNative.Host.keywords.append(keywords)

        def buffer(self, half: int) -> tuple[int, int]:
            return 0, 0


def test_the_native_port_builds_the_host_from_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = FakeNative("areneon_loop_py")
    monkeypatch.setitem(sys.modules, "areneon_loop_py", native)
    FakeNative.Host.built.clear()
    FakeNative.Host.keywords.clear()
    document = request(3)
    document["sampling"] = {
        "mode": "sample",
        "temperature_ppm": 500_000,
        "truncation_min_ppm": 20_000,
    }
    document["max_turns"] = 6
    parsed = wh.parse_request(json.dumps(document))
    inference_networks = networks()
    from areneon_ml.model.encoder import Encoder  # noqa: PLC0415

    encoder = Encoder(game(), inference_networks["battle"].config.encoder)
    context = wh.PortContext(
        dex=Path("dex.json"),
        root=REPO,
        regime="closed",
        slots=2,
        buckets=make_buckets((16, 32), 1),
        encoder_config=inference_networks["battle"].config.encoder.as_dict(),
        layout=encoder.layout,
        max_picks=inference_networks["battle"].config.encoder.max_picks,
    )
    port, source = wh.native_port(parsed, context)
    assert isinstance(source, ArenaQuerySource)
    assert port.buffer(0).capacity == 0
    (args,) = FakeNative.Host.built
    (
        dex,
        teams,
        plan,
        slots,
        threads,
        max_turns,
        policy_id,
        record,
        argmax,
        truncation,
        buckets,
        enc,
    ) = args
    assert (dex, teams, slots, threads, policy_id, record) == (
        "dex.json",
        ["packed0", "packed1"],
        2,
        2,
        "policy:test",
        "closed",
    )
    assert (argmax, truncation, buckets) == (False, 20_000, [(16, 1), (32, 1)])
    assert max_turns == 6
    assert len(plan) == 3
    assert enc[0] == str(REPO)
    assert json.loads(enc[1])["max_picks"] == context.max_picks
    assert json.loads(enc[2]) == [[{"species": "A"}], [{"species": "A"}]]
    assert enc[3] == 2 * 2 * 32
    # the host is told where to leave its played priors, beside the environment file
    (keywords,) = FakeNative.Host.keywords
    assert keywords == {"priors_dir": str(Path("rescore-priors") / "1")}
    elsewhere = wh.parse_request(json.dumps(request(3, Path("/out/inference-env.json"))))
    assert wh.priors_dir(elsewhere) == Path("/out/rescore-priors/1")


def test_the_arguments_choose_the_networks(tmp_path: Path) -> None:
    with pytest.raises(wh.WaveHostError):
        wh.load_networks(wh.parse_args(["--dex", "d"]))
    args = wh.parse_args(["--dex", "d", "--seeded-config", "c", "--run-dir", "r"])
    with pytest.raises(wh.WaveHostError):
        wh.load_networks(args)


def test_a_team_no_entry_uses_is_refused() -> None:
    document = request(2)
    for entry in document["entries"]:
        entry["teams"] = {"p1": 0, "p2": 0}
    with pytest.raises(wh.WaveRequestError):
        wh.parse_request(json.dumps(document))


def test_the_same_request_gives_the_same_records(tmp_path: Path) -> None:
    results = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        env = tmp_path / name / "inference-env.json"
        code, out, err = run(tmp_path, json.dumps(request(4, env)))
        assert code == 0, err
        results.append([e for e in lines_of(out) if e["kind"] == "record"])
    assert results[0] == results[1]
    assert len(results[0]) == 4


def test_more_than_one_line_is_refused(tmp_path: Path) -> None:
    text = json.dumps(request(2, tmp_path / "inference-env.json"))
    code, out, _ = run(tmp_path, text + "\n" + text + "\n")
    assert code == 2
    assert out == ""


def test_the_counter_cap_leaves_room_for_the_drivers_own(tmp_path: Path) -> None:
    wh.split_stats({f"c{i}": 1 for i in range(62)}, policy_ns=0)
    with pytest.raises(wh.WaveHostError):
        wh.split_stats({f"c{i}": 1 for i in range(63)}, policy_ns=0)


def test_the_environment_directory_is_made(tmp_path: Path) -> None:
    env = tmp_path / "new" / "gen" / "inference-env.json"
    code, _, err = run(tmp_path, json.dumps(request(2, env)))
    assert code == 0, err
    assert env.exists()


# -- the native damage-aware seat (MC-DA): configured, or refused ---------------------------------


def damage_request(tmp_path: Path) -> str:
    document = request(2, tmp_path / "inference-env.json")
    document["entries"][1]["seats"] = {"p1": 0, "p2": 3}
    return json.dumps(document)


def test_a_damage_aware_seat_is_a_seat_code_of_the_request() -> None:
    document = copy.deepcopy(EXAMPLE)
    document["entries"][0]["seats"]["p2"] = 3
    assert wh.parse_request(json.dumps(document)).entries[0].seats == (0, 3)
    document["entries"][0]["seats"]["p2"] = 4
    with pytest.raises(wh.WaveRequestError, match="3 \\(damage-aware\\)"):
        wh.parse_request(json.dumps(document))


def test_a_plan_that_seats_the_damage_aware_without_its_configuration_is_refused(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def make(req: wh.WaveRequest, context: wh.PortContext) -> tuple[HostPort, QuerySource]:
        calls.append("built")
        return fake_port()(req, context)

    code, out, err = run(tmp_path, damage_request(tmp_path) + "\n", make)
    assert code == 1
    assert out == ""
    assert "admission" in err
    assert "no admitted record, no seat" in err
    assert calls == []  # before any host is built


def test_the_configuration_is_a_readable_json_object_without_team_sets(tmp_path: Path) -> None:
    text = damage_request(tmp_path) + "\n"
    for body in ("not json", "[]", json.dumps({"team_sets": []})):
        config = tmp_path / "damage.json"
        config.write_text(body, encoding="utf-8")
        code, out, err = run(tmp_path, text, None, "--damage-aware-config", str(config))
        assert (code, out) == (1, "")
        assert "damage-aware configuration" in err
        assert str(tmp_path) not in err
    code, _, err = run(tmp_path, text, None, "--damage-aware-config", str(tmp_path / "missing"))
    assert code == 1
    assert "no admitted record, no seat" in err
    assert str(tmp_path) not in err


class Reporting(Complete):
    def seat_reports(self) -> list[Any]:
        return [{"plan_index": 1, "seat": "p2", "counts": {"decisions": 3}}]


def test_a_configured_damage_aware_wave_reports_its_seats_in_done(tmp_path: Path) -> None:
    config = tmp_path / "damage.json"
    config.write_text(json.dumps({"admission": "x"}), encoding="utf-8")
    seen: list[str | None] = []

    def make(req: wh.WaveRequest, context: wh.PortContext) -> tuple[HostPort, QuerySource]:
        seen.append(context.damage_aware)
        queries = [q for q in pool() if q.pending.shape[0] <= context.buckets[-1].max_candidates]
        host = Reporting.from_pool(
            queries,
            games=len(req.entries),
            decisions=3,
            slots=context.slots,
            seed=5,
            buckets=[b.max_candidates for b in context.buckets],
        )
        return host, PoolQuerySource(queries)

    code, out, err = run(
        tmp_path, damage_request(tmp_path) + "\n", make, "--damage-aware-config", str(config)
    )
    assert code == 0, err
    done = lines_of(out)[-1]
    assert done["kind"] == "done"
    assert done["seat_reports"] == [{"plan_index": 1, "seat": "p2", "counts": {"decisions": 3}}]
    assert seen == [json.dumps({"admission": "x"})]


def test_a_host_that_cannot_report_its_damage_aware_seats_fails_the_wave(tmp_path: Path) -> None:
    config = tmp_path / "damage.json"
    config.write_text(json.dumps({"admission": "x"}), encoding="utf-8")
    code, out, err = run(
        tmp_path, damage_request(tmp_path) + "\n", None, "--damage-aware-config", str(config)
    )
    assert (code, out) == (1, "")
    assert "reports no damage-aware seats" in err


def test_a_wave_without_a_damage_aware_seat_keeps_its_bytes(tmp_path: Path) -> None:
    text = json.dumps(request(2, tmp_path / "inference-env.json")) + "\n"
    code, out, err = run(tmp_path, text)
    assert code == 0, err
    assert "seat_reports" not in lines_of(out)[-1]


def test_a_wave_asks_for_blocking_sync_before_its_context_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from areneon_ml.native_play import cuda_sync  # noqa: PLC0415

    asked: list[str] = []
    event = {"kind": "cuda_sync", "device": 0, "sync": "blocking"}

    def fake(device: Any, loader: Any = None) -> dict[str, Any]:
        asked.append(str(device))
        return event

    monkeypatch.setattr(cuda_sync, "set_blocking_sync", fake)
    code, _out, err = run(tmp_path, json.dumps(request(2, tmp_path / "inference-env.json")) + "\n")
    assert code == 0, err
    assert len(asked) == 1
    assert wh.EVIDENCE_PREFIX + '{"device":0,"kind":"cuda_sync","sync":"blocking"}' in err


def widened(query: EncodedQuery) -> EncodedQuery:
    """``query`` with one Pokémon row more than both teams (an Illusion phantom's shape)."""
    extra = 2 * networks()[query.kind].config.encoder.max_team + 1 - query.mon_cat.shape[0]
    return dataclasses.replace(
        query,
        mon_cat=torch.cat([query.mon_cat, query.mon_cat[-1:].repeat(extra, 1)]),
        mon_num=torch.cat([query.mon_num, query.mon_num[-1:].repeat(extra, 1)]),
    )


def test_the_start_check_is_given_the_ports_graph_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[Any] = []
    real = rinv.run_rinv

    def recorded(*args: Any) -> Any:
        given.append(args[-1])
        return real(*args)

    monkeypatch.setattr(rinv, "run_rinv", recorded)
    made = dataclasses.replace(ports(), graph_queries_of=lambda *_: pool()[:3])
    text = json.dumps(request(2, tmp_path / "inference-env.json")) + "\n"
    argv = ["--dex", "dex.json", "--rows", "1", "--rinv-checks", "20"]
    assert wh.run(argv, io.StringIO(text), io.StringIO(), io.StringIO(), made) == 0
    assert given == [pool()[:3]]


def test_the_graph_queries_reach_every_graph_of_the_default_buckets() -> None:
    args = wh.parse_args(["--dex", "d", "--rinv-views", "1"])
    assert wh.DEFAULT_PORTS.graph_queries_of is wh.rinv_graph_queries
    buckets = make_buckets(DEFAULT_CANDIDATE_BUCKETS)
    found = {
        (q.kind, bucket_index(q.pending.shape[0], buckets))
        for q in wh.rinv_graph_queries(args, networks(), game())
    }
    assert found == {(role, i) for role in networks() for i in range(len(buckets))}


def test_the_rinv_pool_leaves_out_queries_beyond_the_fixed_token_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fits = pool()[:2]
    monkeypatch.setattr(wh, "_rinv_views", lambda _args: [])
    monkeypatch.setattr(queries, "encode_pool", lambda *_: [*fits, widened(fits[0])])
    args = types.SimpleNamespace(rinv_cache=None, seed=3)
    found = wh.rinv_pool(args, networks(), game())  # type: ignore[arg-type]
    assert len(found) == 2 * len(fits)  # each role's call: the two that fit, never the widened one
    assert all(q.mon_cat.shape[0] <= inference_token_rows() for q in found)


def test_the_cache_probe_leaves_out_queries_beyond_the_fixed_token_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    views = [v for v in support_views() if v["observation"]["kind"] == "battle"][:3]
    monkeypatch.setattr(queries, "sample_views", lambda: views)
    monkeypatch.setattr(queries, "corpus_views", lambda _limit: [])
    real = Encoder.encode
    calls: list[int] = []

    def encode(self: Any, view: dict[str, Any]) -> EncodedQuery:
        calls.append(1)
        query = real(self, view)
        return widened(query) if len(calls) == 1 else query

    monkeypatch.setattr(Encoder, "encode", encode)
    args = types.SimpleNamespace(rinv_views=None)
    probe = wh.rinv_probe(args, {"battle": networks()["battle"]}, game())  # type: ignore[arg-type]
    assert len(calls) == len(views)
    assert len(probe) == len(views) - 1
    assert all(q.mon_cat.shape[0] <= inference_token_rows() for q in probe)


def inference_token_rows() -> int:
    return token_rows_of(networks())
