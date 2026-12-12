"""The wave host over the real ``areneon_loop_py`` module on the real engine (MC-8).

Needs the built extension (``make native-loop-py``, on ``PYTHONPATH``), the format export that
``make ninjask`` wrote (``ARENEON_NINJASK_DATA``) and the two synthetic teams of
``make native-loop-py-teams`` (``ARENEON_LOOP_TEAMS``). It is skipped where those are absent
(the ordinary Python job) and required where ``ARENEON_REQUIRE_NINJASK=1`` (the ``ninjask`` job).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.native_play import wave_host as wh

REPO = Path(__file__).resolve().parents[3]
FORMAT = "gen9championsvgc2026regmc"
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


def play(env: Path, document: dict[str, Any]) -> tuple[int, list[dict[str, Any]], str]:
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
    # The runner forces the tie at the `|turn|` past the limit, and so does the engine's.
    assert max(short) == 4, short
    # A request without the field plays the default limit, as before: its games run past turn 4.
    assert max(turns(None)) > 4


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
