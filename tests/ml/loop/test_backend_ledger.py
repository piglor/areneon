"""The driver's check of a native battle backend against its root ledger (ADR-031, E31.1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.backend_admission import (
    admission_hash,
    backend_admission_lines,
    fresh_seed,
)
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop.backend_ledger import (
    check_probe_ledger,
    declared_admission_hash,
    load_backend_ledger,
    probe_ledger_file,
    routing_of,
)
from areneon_ml.loop.driver import LoopError
from areneon_ml.loop.native_eligible import native_wave_refusals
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


def probe_ledger() -> dict[str, Any]:
    """A small ledger of the native probe at the battle ledger's pin."""
    out: dict[str, Any] = json.loads(
        (SAMPLES / "backend-admission/valid/admitted.json").read_text()
    )
    out["backend"]["kind"] = "native-probe"
    return out


def with_probe(led: dict[str, Any], probe: dict[str, Any], **change: Any) -> Any:
    """The run of ``config(led)`` that reads feature rows and names ``probe``'s ledger."""
    raw = json.loads(json.dumps(config(led).raw))
    raw["model"]["encoder"]["options"] = {
        "candidate_features": {"feature_set": "probe-damage/1", "feature_set_hash": "c" * 64}
    }
    raw["generation"]["backends"].append(
        {
            "kind": "probe-native",
            "backend_format": probe["backend"]["backend_format"],
            "backend_commit": probe["backend"]["backend_commit"],
            "admission_hash": admission_hash(probe),
        }
        | change
    )
    return read_run_config(raw)


def test_a_run_that_names_a_probe_is_held_to_that_committed_ledger(
    tmp_path: Path,
) -> None:
    led, probe = ledger(), probe_ledger()
    named = with_probe(led, probe)
    # What the run says of its battle backend is the battle entry's, with a probe beside it too.
    assert declared_admission_hash(named) == admission_hash(led)
    routing = routing_of(named)
    assert routing is not None
    assert routing["tier"] == led["tier"]
    path = write(tmp_path, led)
    # No committed file of the run's engine commits.
    with pytest.raises(LoopError, match="no committed ledger"):
        load_backend_ledger(named, path, PIN)

    committed = tmp_path / "backends"
    committed.mkdir()
    pin = probe["showdown_commit"]

    def commit(content: dict[str, Any], run: Any) -> None:
        for old in committed.iterdir():
            old.unlink()
        entry = run.raw["generation"]["backends"][1]
        pins = f"{pin[:8]}-{entry['backend_commit'][:8]}"
        name = f"{run.raw['format_id']}.native-probe.admission.{pins}"
        (committed / f"{name}.jsonl").write_text(backend_admission_lines(content))

    commit(probe, named)
    check_probe_ledger(named, pin, committed)
    assert probe_ledger_file(named, pin, committed) == next(committed.iterdir())
    with pytest.raises(LoopError, match="no committed ledger"):
        check_probe_ledger(named, "0" * 40, committed)
    with pytest.raises(LoopError, match="another pinned engine"):
        check_probe_ledger(named, pin[:8] + "0" * 32, committed)
    # Another ledger under the name, a ledger of another kind, and another version of the probe.
    another = copy.deepcopy(probe)
    another["corpora"][0]["pool_hash"] = "b" * 64
    commit(another, named)
    with pytest.raises(
        LoopError, match="probe ledger: it is not the one the run's admission_hash names"
    ):
        check_probe_ledger(named, pin, committed)
    kernel = copy.deepcopy(probe)
    kernel["backend"]["kind"] = "damage-kernel"
    other = with_probe(led, kernel)
    commit(kernel, other)
    with pytest.raises(LoopError, match="not a ledger of the native probe"):
        check_probe_ledger(other, pin, committed)
    version = with_probe(led, probe, backend_commit="9" * 40)
    commit(probe, version)
    with pytest.raises(LoopError, match="another backend version"):
        check_probe_ledger(version, pin, committed)


def test_a_run_on_damage_rows_starts_with_the_probe_ledger_of_its_own_engine_only(
    tmp_path: Path,
) -> None:
    """The start checks of a native run with open and closed sheets that reads damage rows."""
    led = ledger()
    committed = tmp_path / "backends"
    committed.mkdir()

    def run(probe: dict[str, Any]) -> Any:
        raw = with_probe(led, probe).raw
        raw["model"]["encoder"]["options"] = {
            "candidate_features": {
                "feature_set": "probe-damage-sheet/1",
                "feature_set_hash": "c" * 64,
            },
            "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": "d" * 64},
        }
        sample = json.loads(
            (SAMPLES / "training-run-config/valid/sheet-regimes.json").read_text(encoding="utf-8")
        )
        raw["sheet_regimes"] = sample["sheet_regimes"] | {"closed_sheet_source": "belief"}
        pins = f"{PIN[:8]}-{probe['backend']['backend_commit'][:8]}"
        name = f"{raw['format_id']}.native-probe.admission.{pins}.jsonl"
        (committed / name).write_text(backend_admission_lines(probe))
        return read_run_config(raw)

    path = write(tmp_path, led)
    own = run(probe_ledger())
    assert native_wave_refusals(own.raw) == []
    assert load_backend_ledger(own, path, PIN, directory=committed) == led
    # A committed and valid ledger that the run declares truthfully, but of another engine commit.
    older = probe_ledger()
    older["backend"]["backend_commit"] = "9" * 40
    fresh = next(c for c in older["corpora"] if c["kind"] == "fresh")
    fresh["seed"] = fresh_seed("9" * 40, older["backend"]["backend_format"])
    with pytest.raises(LoopError, match="another engine commit than the run's battle ledger"):
        load_backend_ledger(run(older), path, PIN, directory=committed)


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
