"""scripts/service_memory.py: the service's batches set up in both orders, and the hash of what they answer."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.native_play.buckets import make_buckets
from areneon_ml.native_play.inference import capture_order
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import service_memory as sm
from scripts.learner_memory_check import MIB
from tests.ml.native_play.support import inference, pool, tiny_config


def run(tmp_path: Path, *more: str) -> dict[str, Any]:
    out = tmp_path / "out.json"
    argv = [str(out), "--config", str(tiny_config(tmp_path / "config.json"))]
    argv += ["--engine-data", str(engine_data_path(ACTIVE_FORMAT)), "--device", "cpu"]
    assert sm.main([*argv, "--rows", "2", *more]) == 0
    found: dict[str, Any] = json.loads(out.read_text())
    return found


def test_both_orders_set_up_the_same_batches_and_give_the_same_answers(tmp_path: Path) -> None:
    usual, largest = run(tmp_path), run(tmp_path, "--largest-first")
    assert usual["answers"] == largest["answers"] and usual["repeats"] and largest["repeats"]
    assert [b["max_candidates"] for b in usual["batches"][:6]] == [16, 32, 64, 128, 384, 1024]
    assert largest["batches"][0]["max_candidates"] == 1024
    key = json.dumps
    assert sorted(map(key, usual["batches"])) == sorted(map(key, largest["batches"]))
    assert "peak_mib" not in usual, "nothing is measured without a GPU"


def test_another_answer_changes_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    small = inference(rows=2, widths=(16, 32))
    asked = {role: [q for q in pool() if q.kind == role][:3] for role in ("battle", "preview")}
    there, back = sm.answers(small, asked)
    assert there == back
    real = small.forward_rows

    def other(role: str, index: int, rows: Any) -> Any:
        logits, value, shares = real(role, index, rows)
        return logits, value + (index == 1), shares

    monkeypatch.setattr(small, "forward_rows", other)
    assert sm.answers(small, asked)[0] != there


def test_the_largest_batch_is_the_one_with_the_most_candidates_in_all_rows() -> None:
    buckets = make_buckets()
    assert capture_order(("preview", "battle"), buckets, False)[:2] == [
        ("battle", 0),
        ("battle", 1),
    ]
    order = capture_order(("preview", "battle"), buckets, True)
    sizes = [buckets[index].rows * buckets[index].max_candidates for _, index in order]
    assert sizes == sorted(sizes, reverse=True) and len(set(order)) == 2 * len(buckets)
    assert sizes[0] == 512 * 384, "not the widest one, which has fewer rows"


def test_the_peak_is_what_all_hold_and_what_this_one_gave_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked: list[Any] = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (12_000 * MIB, 22_000 * MIB))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 14_000 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 9_000 * MIB)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", looked.append)
    found = sm.on_the_card(torch.device("cuda"))
    assert found == {"held_mib": 10_000, "peak_mib": 15_000, "total_mib": 22_000}
    assert len(looked) == 1, "the next look begins anew"


def test_the_most_any_batch_needed_is_the_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    looks = iter([5, *range(100, 112), 50])
    monkeypatch.setattr(
        sm, "on_the_card", lambda _d: {"held_mib": 1, "peak_mib": next(looks), "total_mib": 999}
    )
    found = run(tmp_path)
    assert found["peak_mib"] == 111 and found["before"]["peak_mib"] == 5
