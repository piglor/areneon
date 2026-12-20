"""The wave host over the real ``areneon_loop_py`` module on the real engine (MC-8).

Needs the built extension (``make native-loop-py``, on ``PYTHONPATH``), the format export that
``make ninjask`` wrote (``ARENEON_NINJASK_DATA``) and the two synthetic teams of
``make native-loop-py-teams`` (``ARENEON_LOOP_TEAMS``). It is skipped where those are absent
(the ordinary Python job) and required where ``ARENEON_REQUIRE_NINJASK=1`` (the ``ninjask`` job).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs
from areneon_ml.native_play import wave_host as wh
from areneon_ml.regulation import ACTIVE_FORMAT

from tests.native_ledger_names import native_ledger_name

REPO = Path(__file__).resolve().parents[3]
FORMAT = ACTIVE_FORMAT
TEAMS = os.environ.get("ARENEON_LOOP_TEAMS")
DATA = os.environ.get("ARENEON_NINJASK_DATA")
HAVE = (
    importlib.util.find_spec("areneon_loop_py") is not None
    and TEAMS is not None
    and DATA is not None
)
if not HAVE and os.environ.get("ARENEON_REQUIRE_NINJASK") == "1":
    raise RuntimeError("ARENEON_REQUIRE_NINJASK=1: the built module and the engine data are needed")
pytestmark = pytest.mark.skipif(not HAVE, reason="needs the built extension and the engine data")


def request(env: Path, games: int = 4) -> dict[str, Any]:
    assert TEAMS is not None
    packed = [t for t in Path(TEAMS).read_text(encoding="utf-8").splitlines() if t]
    sets = json.loads(Path(TEAMS).with_name("team-sets.json").read_text(encoding="utf-8"))
    return {
        "request_format": "wave-request/1",
        "generation": 1,
        "attempt": 1,
        "ledger_hash": "ledger",
        "policy_id": "policy:test",
        "threads": 2,
        "sampling": {"mode": "argmax", "temperature_ppm": 1_000_000, "truncation_min_ppm": 0},
        "inference_env_path": str(env),
        "teams": [
            {"index": i, "hash": f"{i:064x}", "packed": packed[i], "sets": sets[i]}
            for i in range(2)
        ],
        "entries": [
            {
                "game": g,
                "seed": f"sodium,{g + 1:032x}",
                "teams": {"p1": g % 2, "p2": (g + 1) % 2},
                "seats": {"p1": 0, "p2": 0},
                "baseline_seed": 0,
            }
            for g in range(games)
        ],
    }


def play(
    env: Path, document: dict[str, Any], extra: Sequence[str] = ()
) -> tuple[int, list[dict[str, Any]], str]:
    assert DATA is not None
    out, err = io.StringIO(), io.StringIO()
    argv = [
        "--dex",
        f"{DATA}/format/{FORMAT}.json",
        "--seeded-config",
        str(REPO / "fixtures" / "native-loop" / "wave-host-tiny.json"),
        "--rows",
        "1",
        "--rinv-checks",
        "50",
        "--rinv-views",
        "4",
        "--device",
        "cpu",
        *extra,
    ]
    code = wh.run(argv, io.StringIO(json.dumps(document) + "\n"), out, err)
    return code, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()


def test_a_real_wave_plays_and_is_repeatable(tmp_path: Path) -> None:
    runs = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        code, events, err = play(
            tmp_path / name / "inference-env.json", request(tmp_path / name / "inference-env.json")
        )
        assert code == 0, err
        runs.append(events)
    first = runs[0]
    assert [e["kind"] for e in first] == ["record"] * 4 + ["done"]
    assert [e["record"]["plan_index"] for e in first[:4]] == [0, 1, 2, 3]
    for event in first[:4]:
        record = event["record"]
        assert record["team_indices"]["p1"] in (0, 1)
        assert record["channels"]["p1"]
        assert record["channels"]["p2"]
        assert record["decisions"]
    done = first[-1]
    assert done["games"] == 4
    assert set(done["stages"]) == {"engine_ns", "reducer_encoder_ns", "policy_ns", "sampler_ns"}
    assert all(done["stages"][key] > 0 for key in wh.STAGE_KEYS)
    assert done["stats"]["policy_rows"] > 0
    assert [e for e in runs[1] if e["kind"] == "record"] == first[:4]


def test_the_requests_max_turns_stops_the_games_on_the_real_engine(tmp_path: Path) -> None:
    def turns(limit: int | None) -> list[int]:
        document = request(tmp_path / "inference-env.json", games=6)
        for entry in document["entries"]:
            entry["seats"]["p2"] = wh.SEAT_RANDOM_LEGAL
            entry["baseline_seed"] = 11 + entry["game"]
        if limit is not None:
            document["max_turns"] = limit
        code, events, err = play(tmp_path / "inference-env.json", document)
        assert code == 0, err
        return [e["record"]["turns"] for e in events if e["kind"] == "record"]

    short = turns(3)
    assert len(short) == 6
    assert max(short) <= 3, short
    # A request without the field plays the default limit, as before: its games run past turn 3.
    assert max(turns(None)) > 3


@pytest.mark.parametrize("games", [1, 2, 3])
def test_a_small_wave_plays_though_a_half_wave_has_no_games(tmp_path: Path, games: int) -> None:
    # one slot (a wave of 1 or 2 games) leaves half-wave 1 retired from the start
    env = tmp_path / "inference-env.json"
    code, events, err = play(env, request(env, games))
    assert code == 0, err
    assert [e["kind"] for e in events] == ["record"] * games + ["done"]
    assert [e["record"]["plan_index"] for e in events[:games]] == list(range(games))
    assert events[-1]["games"] == games
    assert all(e["record"]["decisions"] for e in events[:games])


def test_a_random_legal_seat_plays_on_the_real_engine(tmp_path: Path) -> None:
    document = request(tmp_path / "inference-env.json")
    for entry in document["entries"]:
        entry["seats"]["p2"] = wh.SEAT_RANDOM_LEGAL
        entry["baseline_seed"] = 7 + entry["game"]
    code, events, err = play(tmp_path / "inference-env.json", document)
    assert code == 0, err
    assert [e["kind"] for e in events] == ["record"] * 4 + ["done"]
    done = events[-1]
    assert done["stats"]["scripted_decisions"] > 0
    assert done["stats"]["policy_decisions"] > 0
    assert all(done["stages"][key] > 0 for key in wh.STAGE_KEYS)
    for event in events[:4]:
        assert event["record"]["decisions"]
        assert "p1" in {d["player"] for d in event["record"]["decisions"]}


def test_a_malformed_request_is_refused_by_the_real_host(tmp_path: Path) -> None:
    document = request(tmp_path / "inference-env.json")
    document["entries"][0]["teams"]["p1"] = 9
    code, events, err = play(tmp_path / "inference-env.json", document)
    assert code == wh.EXIT_REQUEST
    assert events == []
    assert "team" in err


# -- the native damage-aware seat on the real engine (MC-DA) ---------------------------------------

PROBE = os.environ.get("ARENEON_NINJASK_PROBE")
NINJASK_COMMIT = os.environ.get("ARENEON_NINJASK_COMMIT")
SHOWDOWN_COMMIT = os.environ.get("ARENEON_SHOWDOWN_COMMIT")
HAVE_SEAT = HAVE and None not in (PROBE, NINJASK_COMMIT, SHOWDOWN_COMMIT)
if HAVE and not HAVE_SEAT and os.environ.get("ARENEON_REQUIRE_NINJASK") == "1":
    raise RuntimeError("ARENEON_REQUIRE_NINJASK=1: the native probe process and both commits")
LEDGER = REPO / "config" / "backends" / native_ledger_name(FORMAT, "probe-ledger")
BACKEND_COMMIT = "b" * 40


def admission_line(
    tamper: bool = False, admitted: bool = True, form_table: Path | None = None
) -> str:
    """A self-consistent test record (the real one is the 200,000-decision admission run)."""
    record: dict[str, Any] = {
        "rule": "admission/1",
        "policy_id": "damage-aware@v3",
        "backend": {
            "kind": "native-damage-aware",
            "backend_commit": BACKEND_COMMIT,
            "probe_commit": NINJASK_COMMIT,
        },
        "ledger_sha256": hashlib.sha256(LEDGER.read_bytes()).hexdigest(),
        "showdown_commit": SHOWDOWN_COMMIT,
        "decisions": 200_000,
        "choice_differences": 0,
        "count_differences": 0,
        "query_sequence_differences": 0,
        "structure_differences": 0,
        "queries": {"compared": 10, "abstained": 1, "differing": 0},
        "routing": {"native": 90, "unadmitted": 5, "abstained": {"move:counter": 10}},
        "shadow": {"sampled": 100, "equal": 100, "differences": 0, "reference_errors": 0},
        "min_decisions": 200_000,
        "admitted": admitted,
    }
    if form_table is not None:
        record["form_table_sha256"] = hashlib.sha256(form_table.read_bytes()).hexdigest()
    digest = hashlib.sha256(jcs(record)).hexdigest()
    if tamper:
        record["decisions"] = 1
    return json.dumps({"record": record, "record_hash": digest})


def damage_config(tmp_path: Path, admission: str | None, form_table: object = None) -> Path:
    assert DATA is not None
    path = tmp_path / "damage-aware.json"
    config: dict[str, Any] = {
        "root": str(REPO),
        "backend_commit": BACKEND_COMMIT,
        "probe_commit": NINJASK_COMMIT,
        "showdown_commit": SHOWDOWN_COMMIT,
        "probe_bin": PROBE,
        "probe_dex": f"{DATA}/format/{FORMAT}.json",
        "mechanics": str(REPO / "config" / "mechanics" / f"{FORMAT}.json"),
        "ledger": str(LEDGER),
        "pinned": {
            "program": "node",
            "args": [str(REPO / "packages" / "showdown-bridge" / "scripts" / "probe-service.ts")],
        },
        "legality": {
            "program": "node",
            "args": ["packages/showdown-bridge/scripts/legality-service.ts"],
        },
    }
    if form_table is not None:
        config["form_table"] = form_table
    if admission is not None:
        record = tmp_path / "admission.json"
        record.write_text(admission + "\n", encoding="utf-8")
        config["admission"] = str(record)
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def seat_request(env: Path) -> dict[str, Any]:
    # four games: two slots, so both half-waves hold a game (one slot retires half 1 from the start)
    document = request(env, games=4)
    for entry in document["entries"]:
        entry["seats"] = {"p1": 0, "p2": 3}
    return document


def play_seat(
    tmp_path: Path, config: Path | None, name: str
) -> tuple[int, list[dict[str, Any]], str]:
    (tmp_path / name).mkdir()
    env = tmp_path / name / "inference-env.json"
    extra = ["--damage-aware-config", str(config)] if config else []
    return play(env, seat_request(env), extra)


@pytest.mark.skipif(not HAVE_SEAT, reason="needs the native probe process and both commits")
def test_a_wave_with_the_admitted_damage_aware_seat_plays_and_is_repeatable(tmp_path: Path) -> None:
    config = damage_config(tmp_path, admission_line())
    runs = []
    for name in ("a", "b"):
        code, events, err = play_seat(tmp_path, config, name)
        assert code == 0, err
        runs.append(events)
    first = runs[0]
    assert [e["kind"] for e in first] == ["record"] * 4 + ["done"]
    reports = first[-1]["seat_reports"]
    assert [(r["plan_index"], r["seat"]) for r in reports] == [(g, "p2") for g in range(4)]
    for report in reports:
        assert report["counts"]["decisions"] > 0
        assert report["shadow"]["sampled"] == report["shadow"]["decisions"] > 0
        assert report["shadow"]["differences"] == 0
        assert report["shadow"]["reference_errors"] == 0
    # the records and the seats' reports are those of a rerun
    assert [e for e in runs[0] if e["kind"] != "done"] == [
        e for e in runs[1] if e["kind"] != "done"
    ]
    assert runs[0][-1]["seat_reports"] == runs[1][-1]["seat_reports"]


@pytest.mark.skipif(not HAVE_SEAT, reason="needs the native probe process and both commits")
def test_a_wave_seating_the_damage_aware_without_an_admitted_record_is_refused(
    tmp_path: Path,
) -> None:
    """The negative control: each way of having no admitted record is refused, nothing is played."""
    cases: dict[str, Path | None] = {"none": None}
    for name, line in (
        ("tampered", admission_line(tamper=True)),
        ("refusing", admission_line(admitted=False)),
        ("absent", None),
    ):
        (tmp_path / f"c-{name}").mkdir()
        cases[name] = damage_config(tmp_path / f"c-{name}", line)
    for name, config in cases.items():
        code, events, err = play_seat(tmp_path, config, f"run-{name}")
        assert code == 1, name
        assert events == [], name
        assert "admission" in err, (name, err)
        assert str(tmp_path) not in err, name


FORM_TABLE = REPO / "fixtures" / "showdown" / FORMAT / "form-table.json"


@pytest.mark.skipif(not HAVE_SEAT, reason="needs the native probe process and both commits")
def test_a_configured_form_table_is_read_and_bound_by_the_admission_record(tmp_path: Path) -> None:
    """With `form_table` the ledger holds the engine's forme table (a declared Mega is named by
    its Mega forme and answered natively where the ledger admits it); the record must then bind
    the table's hash, which only a table that was read has."""
    config = damage_config(tmp_path, admission_line(form_table=FORM_TABLE), str(FORM_TABLE))
    code, events, err = play_seat(tmp_path, config, "forms")
    assert code == 0, err
    assert [e["kind"] for e in events] == ["record"] * 4 + ["done"]
    assert len(events[-1]["seat_reports"]) == 4
    # a record that does not bind the table, or binds one the config omits, is refused
    (tmp_path / "unbound").mkdir()
    unbound = damage_config(tmp_path / "unbound", admission_line(), str(FORM_TABLE))
    code, events, err = play_seat(tmp_path, unbound, "run-unbound")
    assert (code, events) == (1, [])
    assert "admission" in err
    (tmp_path / "absent").mkdir()
    absent = damage_config(tmp_path / "absent", admission_line(form_table=FORM_TABLE))
    code, events, err = play_seat(tmp_path, absent, "run-absent")
    assert (code, events) == (1, [])
    assert "admission" in err


@pytest.mark.skipif(not HAVE_SEAT, reason="needs the native probe process and both commits")
def test_a_form_table_that_is_not_a_readable_path_is_refused(tmp_path: Path) -> None:
    for name, value, rule in (
        ("number", 7, "form_table is a string"),
        ("list", [str(FORM_TABLE)], "form_table is a string"),
        ("missing", str(tmp_path / "no-such-table.json"), "the form table does not read"),
    ):
        (tmp_path / name).mkdir()
        config = damage_config(tmp_path / name, admission_line(form_table=FORM_TABLE), value)
        code, events, err = play_seat(tmp_path, config, f"run-{name}")
        assert (code, events) == (1, []), name
        assert rule in err, (name, err)
        assert str(tmp_path) not in err, name
