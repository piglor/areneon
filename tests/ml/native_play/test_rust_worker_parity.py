"""The Python-free Rust worker against the Python wave host, on one request (ADR-034 I3).

Both play the same plan on the real engine with the same deterministic fake policy (integer
weights over their sum, a function of a row's own counts and ids: ``fake_weights`` of
``crates/areneon-loop-py/src/worker/policy.rs``). The Python side is the real ``wave_host`` code
(request, port, record checks, counters, events) with the forwards replaced by the fake; the Rust
side is the ``areneon-wave-worker`` binary. Their record lines are byte-equal and the counters of
``done`` equal. Needs the built extension, the engine data, the teams and the worker binary
(``ARENEON_WAVE_WORKER``); skipped where absent, required where ``ARENEON_REQUIRE_NINJASK=1``.
"""

from __future__ import annotations

import argparse
import array
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.model.encoder import Encoder
from areneon_ml.native_play import wave_host as wh
from areneon_ml.native_play.buckets import make_buckets
from areneon_ml.regulation import ACTIVE_FORMAT

from .test_wave_host_real import HAVE_SEAT, admission_line, damage_config

REPO = Path(__file__).resolve().parents[3]
FORMAT = ACTIVE_FORMAT
TEAMS = os.environ.get("ARENEON_LOOP_TEAMS")
DATA = os.environ.get("ARENEON_NINJASK_DATA")
WORKER = os.environ.get("ARENEON_WAVE_WORKER")
HAVE = (
    importlib.util.find_spec("areneon_loop_py") is not None
    and None not in (TEAMS, DATA, WORKER)
    and Path(WORKER or "").is_file()
)
if not HAVE and os.environ.get("ARENEON_REQUIRE_NINJASK") == "1":
    raise RuntimeError("ARENEON_REQUIRE_NINJASK=1: the extension, the engine data and the worker")
pytestmark = pytest.mark.skipif(
    not HAVE, reason="needs the extension, the engine data and the worker"
)


def request(
    env: Path, games: int, seats: tuple[int, int] = (0, 0), offset: int = 0
) -> dict[str, Any]:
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
                "seed": f"sodium,{g + 1 + offset:032x}",
                "teams": {"p1": g % 2, "p2": (g + 1) % 2},
                "seats": {"p1": seats[0], "p2": seats[1]},
                "baseline_seed": 7 + g + offset,
            }
            for g in range(games)
        ],
    }


def fake_probabilities(row: Any) -> list[float]:
    role = 0 if row.role == "preview" else 1
    n = row.candidates
    weights = [
        1 + (i * 31 + row.seat * 17 + row.request_seq * 13 + n * 7 + role * 5) % 8 for i in range(n)
    ]
    total = sum(weights)
    return [w / total for w in weights]


def python_events(
    document: dict[str, Any], encoder_text: str, args: argparse.Namespace, rows: int | None
) -> list[Any]:
    """The Python host's events with the fake policy in place of the forwards."""
    nets, game = wh.load_networks(args)
    encoder = nets["battle"].config.encoder
    assert encoder.as_dict() == json.loads(encoder_text)
    buckets = make_buckets(rows=rows)
    req = wh.parse_request(json.dumps(document))
    context = wh.PortContext(
        dex=Path(args.dex),
        root=Path(args.root),
        regime="closed",
        slots=wh.slots_for(len(req.entries), wh.DEFAULT_SLOTS),
        buckets=buckets,
        encoder_config=encoder.as_dict(),
        layout=Encoder(game, encoder).layout,
        max_picks=encoder.max_picks,
    )
    port, _ = wh.native_port(req, context)
    index = {b.max_candidates: i for i, b in enumerate(buckets)}
    retired = set()
    records: list[Any] = []
    rows_done = replays = 0
    for half in range(wh.HALVES):
        if not port.advance(half):
            retired.add(half)
    turn = 0
    while len(retired) < wh.HALVES:
        half = turn % wh.HALVES
        turn += 1
        if half in retired:
            continue
        waited = port.wait(half)
        records.extend(port.take_records())
        if waited.rows == 0:
            if not port.advance(half):
                retired.add(half)
            continue
        parked = port.rows(half)
        out = port.answers(half)
        groups: dict[tuple[str, int], int] = {}
        for row in parked:
            out[row.offset : row.offset + row.candidates] = memoryview(
                _f32(fake_probabilities(row))
            )
            key = (row.role, index[row.bucket])
            groups[key] = groups.get(key, 0) + 1
        replays += sum(-(-n // buckets[i].rows) for (_, i), n in groups.items())
        rows_done += len(parked)
        port.apply(half)
    records.extend(port.take_records())
    checked = wh.checked_records(req, records)
    counters, stages = wh.split_stats(port.stats(), 0)
    stats = {**counters, "policy_rows": rows_done, "replays": replays}
    return [json.loads(line) for line in wh.events_of(checked, stats, stages)]


def _f32(values: list[float]) -> Any:
    return array.array("f", values)


def worker_events(
    tmp_path: Path, document: dict[str, Any], encoder_text: str, rows: int | None = 1
) -> tuple[int, list[Any], str]:
    assert DATA is not None
    assert WORKER is not None
    config = tmp_path / "encoder.json"
    config.write_text(encoder_text, encoding="utf-8")
    done = subprocess.run(
        [
            WORKER,
            "--dex", f"{DATA}/format/{FORMAT}.json",
            "--root", str(REPO),
            "--encoder-config", str(config),
            "--policy", "fake",
            *(["--rows", str(rows)] if rows is not None else []),
        ],
        input=json.dumps(document) + "\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )  # fmt: skip
    return done.returncode, [json.loads(line) for line in done.stdout.splitlines()], done.stderr


def setup_args() -> tuple[argparse.Namespace, str]:
    assert DATA is not None
    args = wh.parse_args(
        [
            "--dex", f"{DATA}/format/{FORMAT}.json",
            "--seeded-config", str(REPO / "fixtures" / "native-loop" / "wave-host-tiny.json"),
            "--device", "cpu",
        ]
    )  # fmt: skip
    nets, _ = wh.load_networks(args)
    return args, json.dumps(nets["battle"].config.encoder.as_dict(), sort_keys=True)


@pytest.mark.parametrize("rows", [1, None])
@pytest.mark.parametrize(("games", "seats"), [(4, (0, 0)), (3, (0, 2)), (1, (0, 1))])
def test_the_rust_worker_equals_the_python_host_on_the_fake_policy(
    tmp_path: Path, games: int, seats: tuple[int, int], rows: int | None
) -> None:
    args, encoder_text = setup_args()
    (tmp_path / "py").mkdir()
    (tmp_path / "rs").mkdir()
    py = python_events(
        request(tmp_path / "py" / "inference-env.json", games, seats), encoder_text, args, rows
    )
    code, rs, err = worker_events(
        tmp_path, request(tmp_path / "rs" / "inference-env.json", games, seats), encoder_text, rows
    )
    assert code == 0, err
    # The worker writes a game's one record when the game ends, the Python host all of them by plan
    # index. A record holds every line of its game in order: equal records are equal games.
    assert [e["kind"] for e in rs] == ["record"] * games + ["done"]
    ended = [e["record"]["plan_index"] for e in rs[:-1]]
    wanted = {e["record"]["plan_index"]: e for e in py[:-1]}
    assert len(wanted) == games
    assert sorted(ended) == sorted(wanted), "a game is missing, or came twice"
    for event in rs[:-1]:
        assert event == wanted[event["record"]["plan_index"]]
    assert rs[-1]["games"] == py[-1]["games"] == games
    assert rs[-1]["stats"] == py[-1]["stats"]
    assert rs[-1]["stats"]["policy_rows"] > 0
    assert set(rs[-1]["stages"]) == set(py[-1]["stages"])
    assert (tmp_path / "rs" / "inference-env.json").is_file()


def test_a_bad_environment_file_name_exits_two(tmp_path: Path) -> None:
    _, encoder_text = setup_args()
    code, events, err = worker_events(tmp_path, request(tmp_path / "env.json", 2), encoder_text)
    assert code == 2
    assert events == []
    assert "inference-env.json" in err


def test_a_bad_request_exits_two_and_writes_nothing(tmp_path: Path) -> None:
    _, encoder_text = setup_args()
    document = request(tmp_path / "inference-env.json", 2)
    document["entries"][0]["teams"]["p1"] = 9
    code, events, err = worker_events(tmp_path, document, encoder_text)
    assert code == 2
    assert events == []
    assert "team" in err


def test_a_damage_aware_seat_without_its_record_exits_one(tmp_path: Path) -> None:
    _, encoder_text = setup_args()
    code, events, err = worker_events(
        tmp_path, request(tmp_path / "inference-env.json", 2, (0, 3)), encoder_text
    )
    assert code == 1
    assert events == []
    assert "admission" in err


def run_worker(
    tmp_path: Path, documents: list[dict[str, Any]], encoder_text: str, extra: list[str]
) -> tuple[int, list[str], str]:
    """One worker process over `documents`, one request line each; its output lines and stderr."""
    assert DATA is not None
    assert WORKER is not None
    config = tmp_path / "encoder.json"
    config.write_text(encoder_text, encoding="utf-8")
    done = subprocess.run(
        [
            WORKER,
            "--dex", f"{DATA}/format/{FORMAT}.json",
            "--root", str(REPO),
            "--encoder-config", str(config),
            "--policy", "fake",
            "--rows", "1",
            *extra,
        ],
        input="".join(json.dumps(document) + "\n" for document in documents),
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )  # fmt: skip
    return done.returncode, done.stdout.splitlines(), done.stderr


def same_output(session: list[str], single: list[str]) -> None:
    """A session request's lines equal those of its own process but for the timings of `done`."""
    assert len(session) == len(single)
    assert session[:-1] == single[:-1]
    got, want = json.loads(session[-1]), json.loads(single[-1])
    assert got["kind"] == want["kind"] == "done"
    for key in ("games", "stats", "seat_reports"):
        assert got.get(key) == want.get(key)
    assert set(got["stages"]) == set(want["stages"])


def session_equals_single_runs(
    tmp_path: Path, build: list[dict[str, Any]], extra: list[str]
) -> list[int]:
    """Each request in one session process equals the same request in its own process."""
    _, encoder_text = setup_args()
    singles = []
    for i, name in enumerate(("one", "two")):
        (tmp_path / "single" / name).mkdir(parents=True)
        document = build[i] | {
            "inference_env_path": str(tmp_path / "single" / name / "inference-env.json")
        }
        code, lines, err = run_worker(tmp_path, [document], encoder_text, extra)
        assert code == 0, err
        singles.append(lines)
    sessions = []
    for i, name in enumerate(("one", "two")):
        (tmp_path / "session" / name).mkdir(parents=True)
        sessions.append(
            build[i]
            | {"inference_env_path": str(tmp_path / "session" / name / "inference-env.json")}
        )
    code, lines, err = run_worker(
        tmp_path, sessions, encoder_text, [*extra, "--requests", "session"]
    )
    assert code == 0, err
    first = len(singles[0])
    same_output(lines[:first], singles[0])
    same_output(lines[first:], singles[1])
    assert (tmp_path / "session" / "one" / "inference-env.json").is_file()
    assert (tmp_path / "session" / "two" / "inference-env.json").is_file()
    return [first, len(lines) - first]


def test_two_requests_in_one_session_are_the_output_of_two_processes(tmp_path: Path) -> None:
    dummy = tmp_path / "inference-env.json"
    counts = session_equals_single_runs(
        tmp_path, [request(dummy, 4, (0, 0)), request(dummy, 3, (0, 2), offset=40)], []
    )
    assert counts == [5, 4]


@pytest.mark.skipif(not HAVE_SEAT, reason="needs the native probe process and both commits")
def test_a_session_with_a_damage_aware_request_equals_its_single_runs(tmp_path: Path) -> None:
    config = damage_config(tmp_path, admission_line())
    dummy = tmp_path / "inference-env.json"
    counts = session_equals_single_runs(
        tmp_path,
        [request(dummy, 3, (0, 0)), request(dummy, 4, (0, 3), offset=60)],
        ["--damage-aware-config", str(config)],
    )
    assert counts == [4, 5]


def test_games_in_flight_threads_and_halves_that_go_on_change_no_record(tmp_path: Path) -> None:
    """Every record of a play is the same bytes however its games are spread over time."""
    _, encoder_text = setup_args()
    environment = tmp_path / "inference-env.json"

    def play(extra: list[str], threads: int, offset: int = 0) -> tuple[list[str], dict[str, Any]]:
        document = request(environment, 6, (0, 2), offset) | {"threads": threads}
        code, lines, err = run_worker(tmp_path, [document], encoder_text, extra)
        assert code == 0, err
        return sorted(lines[:-1]), json.loads(lines[-1])["stats"]

    wanted, half = play([], 1)
    assert len(wanted) == 6
    assert play([], 1, offset=90)[0] != wanted  # other games are other bytes
    every = ["--in-flight", "all"]
    for threads in (1, 2, 4):
        for extra in ([], every, ["--halves", "go-on"], [*every, "--halves", "go-on"]):
            records, stats = play(extra, threads)
            assert records == wanted, (threads, extra)
            assert stats["policy_rows"] == half["policy_rows"]
            # twice the slots: 3 in flight for 6 games, or all 6
            slots = stats["total_slots"] / stats["advances"]
            assert slots <= 2 if "all" not in extra else slots == 3
