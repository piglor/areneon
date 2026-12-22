"""The loop driver's backend event writer (ADR-031 section 4, crash consistency; N7).

One writer, under the run lock: a generation's events are staged in its partial directory and
committed with it; after the rename they are appended to ``<run>/backend-events.jsonl``, idempotent
by seq and hash; a resume appends what a committed generation's staged file has that the log lacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_event import (
    BackendEventError,
    backend_event_log_text,
    line_hash,
    read_backend_event_log,
)
from areneon_ml.loop.backend_events import (
    EVENT_LOG,
    STAGED,
    append_committed,
    read_run_log,
    reconcile_run,
    stage_events,
)
from areneon_ml.loop.layout import RunDirError, run_lock

from tests.contracts.test_backend_event import H, chain


def events() -> list[dict[str, Any]]:
    return chain(
        {"generation": 1, "kind": "ledger", "cause": "shadow_difference", "admission_hash": H},
        {"generation": 2, "kind": "taint", "cause": "shadow_difference", "generations": [1]},
        {"generation": 3, "kind": "mode", "cause": "operator_off", "backend_mode": "showdown"},
    )


def generation(run: Path, n: int, staged: list[dict[str, Any]]) -> Path:
    """A committed generation directory holding its staged events."""
    path = run / "generations" / f"g{n:06d}"
    path.mkdir(parents=True)
    stage_events(path, staged)
    return path


def test_stage_writes_the_canonical_lines_and_nothing_for_no_event(tmp_path: Path) -> None:
    stage_events(tmp_path, events()[:2])
    assert (tmp_path / "backend-events.jsonl").read_text() == backend_event_log_text(events()[:2])
    other = tmp_path / "empty"
    other.mkdir()
    stage_events(other, [])
    assert list(other.iterdir()) == []


def test_append_needs_the_run_lock(tmp_path: Path) -> None:
    g = generation(tmp_path, 1, events()[:1])
    with pytest.raises(RunDirError, match="run lock"):
        append_committed(tmp_path, g)
    assert not (tmp_path / EVENT_LOG).exists()
    with run_lock(tmp_path):
        assert append_committed(tmp_path, g) == 1


def test_append_is_idempotent_by_seq_and_hash(tmp_path: Path) -> None:
    g = generation(tmp_path, 1, events()[:2])
    with run_lock(tmp_path):
        assert append_committed(tmp_path, g) == 2
        assert append_committed(tmp_path, g) == 0
    assert read_run_log(tmp_path) == events()[:2]


def test_a_later_generation_continues_the_chain(tmp_path: Path) -> None:
    g1 = generation(tmp_path, 1, events()[:2])
    g2 = generation(tmp_path, 2, events())  # a staged file holds the whole chain so far
    with run_lock(tmp_path):
        append_committed(tmp_path, g1)
        append_committed(tmp_path, g2)
    assert read_run_log(tmp_path) == events()


def test_a_staged_event_that_conflicts_with_the_log_is_refused(tmp_path: Path) -> None:
    g1 = generation(tmp_path, 1, events()[:1])
    forked = chain(
        {"generation": 1, "kind": "ledger", "cause": "reference_limit", "admission_hash": H}
    )
    g2 = generation(tmp_path, 2, forked)
    with run_lock(tmp_path):
        append_committed(tmp_path, g1)
        with pytest.raises(BackendEventError, match="conflicts"):
            append_committed(tmp_path, g2)
    assert read_run_log(tmp_path) == events()[:1]


def test_a_gap_in_the_chain_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    g = tmp_path / "generations" / "g000002"
    g.mkdir(parents=True)
    # Written directly: stage_events refuses a gapped chain. The staged events start at seq 1.
    (g / STAGED).write_text(backend_event_log_text(events()[1:]))
    with run_lock(tmp_path), pytest.raises(BackendEventError):
        append_committed(tmp_path, g)
    assert not (tmp_path / EVENT_LOG).exists()


def test_a_generation_with_no_staged_events_appends_nothing(tmp_path: Path) -> None:
    g = tmp_path / "generations" / "g000001"
    g.mkdir(parents=True)
    with run_lock(tmp_path):
        assert append_committed(tmp_path, g) == 0
    assert read_run_log(tmp_path) == []


def test_a_torn_last_line_is_dropped_and_its_event_appended_again(tmp_path: Path) -> None:
    g = generation(tmp_path, 1, events())
    full = backend_event_log_text(events())
    # A crash mid-append: the log holds two whole lines and half of the third.
    cut = full.index("\n", full.index("\n") + 1) + 1
    (tmp_path / EVENT_LOG).write_text(full[: cut + 20])
    with pytest.raises(BackendEventError):
        read_backend_event_log((tmp_path / EVENT_LOG).read_text())
    with run_lock(tmp_path):
        assert append_committed(tmp_path, g) == 1
    assert read_run_log(tmp_path) == events()


def test_a_torn_first_and_only_line_is_dropped(tmp_path: Path) -> None:
    g = generation(tmp_path, 1, events()[:1])
    (tmp_path / EVENT_LOG).write_text('{"seq":0')  # no newline anywhere
    with run_lock(tmp_path):
        assert append_committed(tmp_path, g) == 1
    assert read_run_log(tmp_path) == events()[:1]


def test_stage_refuses_an_invalid_chain_and_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(BackendEventError):
        stage_events(tmp_path, events()[1:])
    assert not (tmp_path / STAGED).exists()


def test_reconcile_needs_the_run_lock_even_with_no_generation(tmp_path: Path) -> None:
    with pytest.raises(RunDirError, match="run lock"):
        reconcile_run(tmp_path, [])


def test_a_torn_line_inside_the_log_is_not_repaired(tmp_path: Path) -> None:
    (tmp_path / EVENT_LOG).write_text('{"not":"an event"}\n{"x"')
    g = generation(tmp_path, 1, events()[:1])
    with run_lock(tmp_path), pytest.raises(BackendEventError):
        append_committed(tmp_path, g)


def test_reconcile_appends_what_committed_generations_staged_and_the_log_lacks(
    tmp_path: Path,
) -> None:
    generation(tmp_path, 1, events()[:2])
    generation(tmp_path, 2, events())
    # The driver died after committing generation 2 and before appending its events.
    with run_lock(tmp_path):
        append_committed(tmp_path, tmp_path / "generations" / "g000001")
        assert (
            reconcile_run(tmp_path, [tmp_path / "generations" / f"g{n:06d}" for n in (1, 2)]) == 1
        )
        assert (
            reconcile_run(tmp_path, [tmp_path / "generations" / f"g{n:06d}" for n in (1, 2)]) == 0
        )
    assert read_run_log(tmp_path) == events()
    assert line_hash(read_run_log(tmp_path)[-1]) == line_hash(events()[-1])


def test_an_uncommitted_generation_leaves_nothing_in_the_log(tmp_path: Path) -> None:
    partial = tmp_path / "generations" / ".g000002.partial"
    partial.mkdir(parents=True)
    stage_events(partial, events()[:1])
    with run_lock(tmp_path):
        assert reconcile_run(tmp_path, []) == 0
    assert read_run_log(tmp_path) == []


# -- a run rebuilt from an archive: its log may hold what a generation it lacks wrote ------------


def difference(generation: int, attempt: int, earlier: list[int]) -> dict[str, Any]:
    return {
        "generation": generation,
        "attempt": attempt,
        "kind": "taint",
        "cause": "shadow_difference",
        "generations": earlier,
    }


def rebuilt(run: Path, *lost: dict[str, Any]) -> list[dict[str, Any]]:
    """A run rebuilt up to generation 2, with the log as it was while that was the newest."""
    committed = {"generation": 1, "kind": "ledger", "cause": "shadow_difference"}
    log = chain(committed | {"admission_hash": H}, *lost)
    generation(run, 1, log[:1])
    generation(run, 2, log[:1])
    (run / EVENT_LOG).write_text(backend_event_log_text(log))
    return log


def bare(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k not in ("schema_version", "seq", "prev")}


def test_a_lost_generation_is_played_again_with_other_events(tmp_path: Path) -> None:
    """The attempts of generation 3 went with the old machine; its replay finds something else.

    The attempt machine counts on from the generation's last logged attempt, so the replay's
    events follow the lost ones: both stay in the log, and nothing is stuck.
    """
    log = rebuilt(tmp_path, difference(3, 1, [1]), difference(3, 2, [2]))
    again = chain(*map(bare, log), difference(3, 3, [1, 2]))
    g3 = generation(tmp_path, 3, again)
    there = [tmp_path / "generations" / f"g{n:06d}" for n in (1, 2)]
    with run_lock(tmp_path):
        assert reconcile_run(tmp_path, there) == 0
        assert append_committed(tmp_path, g3) == 1
    assert read_run_log(tmp_path) == again


def test_a_log_two_generations_ahead_would_be_stuck(tmp_path: Path) -> None:
    """Why an archive holds the log only from the time its generation was the newest."""
    log = rebuilt(tmp_path, difference(4, 1, [1]))
    again = chain(*map(bare, log), difference(3, 1, [2]))
    with pytest.raises(BackendEventError, match="must not go back"):
        read_backend_event_log(backend_event_log_text(again))
