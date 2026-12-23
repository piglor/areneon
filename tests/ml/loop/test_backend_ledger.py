"""The driver's check of a native battle backend against its root ledger (ADR-031, E31.1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_admission import admission_hash, backend_admission_lines
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop.backend_ledger import (
    declared_admission_hash,
    load_backend_ledger,
    routing_of,
)
from areneon_ml.loop.driver import LoopError
from areneon_ml.regulation import active_format_sample

from tests.contracts.test_backend_admission_scale import big_ledger

ROOT = Path(__file__).resolve().parents[3]
PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa"
SAMPLES = ROOT / "fixtures/contracts/v1"
LEARNED = "policy:" + "ab" * 32


def ledger(tier: str = "provisional", mix: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(
        (SAMPLES / "backend-admission/valid/battle-step-provisional.json").read_text()
    )
    out["tier"] = tier
    if tier == "full":
        fresh = next(c for c in out["corpora"] if c["kind"] == "fresh")
        fresh["battles"] = 200_000
        fresh["items"] = fresh["distinct_items"] = max(fresh["items"], 200_000)
    if mix is not None:
        next(c for c in out["corpora"] if c["kind"] == "fresh")["actor_mix"] = mix
    return out


def config(
    led: dict[str, Any],
    *,
    routing_format: int | None = 2,
    arm: bool = True,
    tier: str | None = None,
) -> Any:
    raw = json.loads((SAMPLES / "training-run-config/valid/native-backend-arm.json").read_text())
    entry: dict[str, Any] = {
        "kind": "battle-native",
        "backend_format": led["backend"]["backend_format"],
        "backend_commit": led["backend"]["backend_commit"],
        "admission_hash": admission_hash(led),
        "tier": tier or led["tier"],
    }
    if routing_format is not None:
        entry["routing_format"] = routing_format
    raw["generation"]["backends"] = [entry]
    if arm:
        raw["experiment_arm"] = True
    else:
        raw.pop("experiment_arm", None)
    return read_run_config(raw)


def test_a_run_that_names_a_probe_is_refused_until_native_play_serves_it(tmp_path: Path) -> None:
    """The battle ledger is the right one, so the probe entry is what refuses the run."""
    led = ledger()
    raw = json.loads(json.dumps(config(led).raw))
    raw["model"]["encoder"]["options"] = {
        "candidate_features": {"feature_set": "probe-damage/1", "feature_set_hash": "c" * 64}
    }
    path = write(tmp_path, led)
    assert load_backend_ledger(read_run_config(raw), path, PIN)
    raw["generation"]["backends"].append(
        {
            "kind": "probe-native",
            "backend_format": 1,
            "backend_commit": led["backend"]["backend_commit"],
            "admission_hash": "b" * 64,
        }
    )
    named = read_run_config(raw)
    # What the run says of its battle backend is the battle entry's, with a probe beside it too.
    assert declared_admission_hash(named) == admission_hash(led)
    routing = routing_of(named)
    assert routing is not None
    assert routing["tier"] == led["tier"]
    with pytest.raises(LoopError, match="does not serve yet"):
        load_backend_ledger(named, path, PIN)


def write(tmp_path: Path, led: dict[str, Any]) -> Path:
    path = tmp_path / "ledger.jsonl"
    path.write_text(backend_admission_lines(led))
    return path


def test_a_run_without_a_backend_has_no_routing() -> None:
    plain = read_run_config(
        active_format_sample(
            json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
        )
    )
    assert routing_of(plain) is None


def test_the_routing_a_run_declares() -> None:
    led = ledger()
    assert routing_of(config(led)) == {
        "routing_format": 2,
        "tier": "provisional",
        "experiment_arm": True,
    }
    # an absent routing_format means 1, an absent experiment_arm means false
    assert routing_of(config(led, routing_format=None, arm=False)) == {
        "routing_format": 1,
        "tier": "provisional",
        "experiment_arm": False,
    }


def test_the_ledger_a_run_names_loads_and_passes(tmp_path: Path) -> None:
    led = ledger()
    assert load_backend_ledger(config(led), write(tmp_path, led), PIN) == led


def test_a_run_that_declares_another_tier_than_its_ledger_is_refused(tmp_path: Path) -> None:
    led = ledger()
    cfg = config(led, tier="full", arm=False, routing_format=1)
    with pytest.raises(LoopError, match="declares tier full"):
        load_backend_ledger(cfg, write(tmp_path, led), PIN)


def test_a_ledger_that_is_not_the_one_named_is_refused(tmp_path: Path) -> None:
    led = ledger()
    cfg = config(led)
    other = copy.deepcopy(led)
    other["audits"] = ["a" * 64, "b" * 64, "d" * 64]
    with pytest.raises(LoopError, match="admission_hash"):
        load_backend_ledger(cfg, write(tmp_path, other), PIN)


def test_a_ledger_of_another_backend_version_is_refused(tmp_path: Path) -> None:
    led = ledger()
    cfg = config(led)
    raw = copy.deepcopy(cfg.raw)
    raw["generation"]["backends"][0]["backend_format"] += 1
    with pytest.raises(LoopError, match="backend"):
        load_backend_ledger(read_run_config(raw), write(tmp_path, led), PIN)


def test_format_2_outside_an_arm_needs_a_learned_pair_in_the_corpus(tmp_path: Path) -> None:
    provisional = ledger()
    # the config reader itself refuses it first; build the declaration by hand
    raw = copy.deepcopy(config(provisional).raw)
    raw.pop("experiment_arm")
    path = write(tmp_path, provisional)
    with pytest.raises(LoopError, match="experiment arm"):
        load_backend_ledger(_unchecked(raw), path, PIN)


def _unchecked(raw: dict[str, Any]) -> Any:
    """A config object whose raw dict skips the reader's own rule, to reach the driver's check."""

    class Fake:
        pass

    fake = Fake()
    fake.raw = raw  # type: ignore[attr-defined]
    return fake


def test_a_ledger_pin_other_than_the_runs_is_refused(tmp_path: Path) -> None:
    led = ledger()
    with pytest.raises(LoopError, match="another pinned engine"):
        load_backend_ledger(config(led), write(tmp_path, led), "0" * 40)


def test_a_run_without_a_backend_has_no_ledger_to_load(tmp_path: Path) -> None:
    plain = read_run_config(
        active_format_sample(
            json.loads((SAMPLES / "training-run-config/valid/tiny.json").read_text())
        )
    )
    with pytest.raises(LoopError, match="declares no native battle backend"):
        load_backend_ledger(plain, write(tmp_path, ledger()), PIN)


def full_ledger(mix: list[str] | None) -> dict[str, Any]:
    """A small full-tier ledger (200,000 fresh battles), valid for the reader."""
    out = big_ledger(4)
    out["tier"] = "full"
    out["corpora"][0]["battles"] = 200_000
    if mix is not None:
        out["corpora"][0]["actor_mix"] = mix
    return out


def test_a_full_tier_ledger_with_a_learned_pair_serves_format_2_outside_an_arm(
    tmp_path: Path,
) -> None:
    led = full_ledger(["policy:" + "ab" * 32, "uniform-all"])
    cfg = config(led, routing_format=2, arm=False)
    assert routing_of(cfg) == {"routing_format": 2, "tier": "full", "experiment_arm": False}
    assert load_backend_ledger(cfg, write(tmp_path, led), PIN) == led


@pytest.mark.parametrize("mix", [None, ["uniform-all"]])
def test_a_full_tier_ledger_without_a_learned_pair_is_refused_for_format_2_outside_an_arm(
    tmp_path: Path, mix: list[str] | None
) -> None:
    led = full_ledger(mix)
    with pytest.raises(LoopError, match="learned pair"):
        load_backend_ledger(config(led, routing_format=2, arm=False), write(tmp_path, led), PIN)
    # format 1, or an arm, needs no learned pair
    load_backend_ledger(config(led, routing_format=1, arm=False), write(tmp_path, led), PIN)
    load_backend_ledger(config(led, routing_format=2, arm=True), write(tmp_path, led), PIN)
