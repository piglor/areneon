"""A start from a stored generation of an earlier run (``TrainingRunConfig.start_from``).

Two branches that start from one stored generation and differ in one setting can be compared
fairly. Each is a new run: its own run key, config hash and generations from 0. Generation 0 is
the earlier generation's frozen pair with no learner step, so generation 1 is played by exactly
those networks. Adam's moments and step counts go on (``optimiser: carried``) or start at zero
(``fresh``).

``start_point_import.py`` copies what the start needs into ``start-point/`` of the new run
directory. Nothing is read from the earlier run after that:

* ``learner.safetensors`` and ``learner.json``: the stored learner state;
* ``run-config.json``: the earlier run's config, which the settings of the new one are held to;
* ``team-set.json``: every team the earlier run had drawn, so the new run's list goes on from it;
* ``records/<checkpoint id>.json`` and ``sources.json``: the earlier run's checkpoint records and
  sources registry up to that generation, so the C1/C6 checker knows the whole ancestry;
* ``adoption.json``: for a pair with natively played games in its ancestry, whether it may be
  adopted;
* ``provenance.json``: the binding of the three before. Its hash is ``start_from.ancestry_hash``;
* ``training-teams.json``: for a run on real teams that played with a training teams file, that
  file's hash. The new run plays with the same file only.

Every other file is held to a hash that the config names, directly or through a record. Generation 0
keeps the earlier records byte for byte: a checkpoint has one record.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.checkpoint.binding import (
    BINDING_NAME,
    BindingError,
    read_adoption,
    record_files,
    verify_binding,
)
from areneon_ml.checkpoint.record import CheckpointRecord, RecordError, read_record
from areneon_ml.learner.config import LinearSchedule, RunConfig, RunConfigError, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.training_teams import TrainingTeamsError, recorded
from areneon_ml.model.network import ROLES
from areneon_ml.private.private_run import is_private_run

START_DIR = "start-point"
STATE_TENSORS, STATE_SIDECAR = "learner.safetensors", "learner.json"
TEAM_SET, SOURCES = "team-set.json", "sources.json"

#: What a new run may set otherwise than the earlier one, by path in the config.
FREE = (
    # Which run it is, and where it finds the same dataset.
    "lineage_id",
    "seeds",
    "start_from",
    "warm_start",
    "experiment_arm",
    "team_dataset.path",
    # What a branch is made to compare.
    "generation.games",
    "generation.baseline_games",
    "ppo.epochs",
    "ppo.minibatch_size",
    "ppo.gae_lambda_micro",
    "ppo.learning_rate_micro",
    "ppo.learning_rate_schedule",
    "ppo.entropy_coef_micro",
    "ppo.entropy_schedule",
    "ppo.mirrored_passes",
    # Counted in generations, which start again: held to the rules of ``_check_counted``.
    "ppo.value_warmup",
    "sheet_regimes.open_only_generations",
)
#: What the networks are and read.
_NETWORK = ("model", "format_id")


class StartPointError(ValueError):
    """The stored generation is missing, damaged or not one this run may start from."""


@dataclass(frozen=True)
class StartPoint:
    """A checked start: what generation 0 of the new run is made from."""

    tensors: bytes
    sidecar: bytes
    records: dict[str, CheckpointRecord]
    teams: tuple[str, ...]
    #: The training teams file the earlier run played with; None when it read the snapshots.
    training_teams: str | None = None


@dataclass(frozen=True)
class Ancestry:
    """The earlier run's part of a run's provenance."""

    #: The record files, without those of the pair the run starts from: its generation 0 has them.
    records: tuple[Path, ...]
    sources: dict[str, list[str]]
    #: Why the pair the run starts from may not be adopted.
    not_adoptable: tuple[str, ...]


def folder(run_dir: Path) -> Path:
    return run_dir / START_DIR


# -- settings ------------------------------------------------------------------------------------


def _without_free(raw: Mapping[str, Any]) -> dict[str, Any]:
    left = copy.deepcopy(dict(raw))
    for path in FREE:
        *parents, name = path.split(".")
        section: Any = left
        for parent in parents:
            section = section.get(parent, {})
        section.pop(name, None)
    return left


def _differences(before: Any, after: Any, path: str = "") -> Iterator[str]:
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            yield from _differences(before.get(key), after.get(key), f"{path}.{key}".lstrip("."))
    elif before != after:
        yield path


def refuse_private(data_class: str, *, owners: bool = False) -> None:
    """Refuse real teams in the ancestry, unless this is about a run on the owner's own teams
    (``owners``): only such a run may start from another one."""
    if data_class != "synthetic" and not owners:
        raise StartPointError(
            "the earlier run, or one it descends from, was trained on real teams: only a run on "
            "the owner's own teams may start from another such run"
        )


def check_tier(record: CheckpointRecord, config: RunConfig) -> None:
    """Games of a native simulator below the full tier are for experiment arms, and so is every run
    that starts from a pair that learnt from them. The records say so for good, so no pair of
    such a run is adopted."""
    below = any(simulator.get("tier") != "full" for simulator in record.simulators or ())
    if below and config.raw.get("experiment_arm") is not True:
        raise StartPointError(
            "the earlier run learnt from a native simulator below the full tier: only a run "
            "declared experiment_arm may start from it"
        )


def check_settings(earlier: RunConfig, config: RunConfig) -> None:
    """Refuse a new run whose settings differ from the earlier run's in more than ``FREE``."""
    refuse_private(
        earlier.data_class, owners=is_private_run(earlier.raw) and is_private_run(config.raw)
    )
    if config.run_key == earlier.run_key:
        raise StartPointError("seeds.run_key is the earlier run's: the new run needs its own")
    if config.games_key == earlier.games_key:
        raise StartPointError(
            "seeds.games_key is what the earlier run's games were drawn from: the new run would "
            "play that run's first games again"
        )
    changed = list(_differences(_without_free(earlier.raw), _without_free(config.raw)))
    network = [path for path in changed if path.split(".")[0] in _NETWORK]
    if network:
        raise StartPointError(
            f"{', '.join(network)}: differs from the earlier run's and changes what the networks "
            "are or read, so its networks do not fit"
        )
    if changed:
        raise StartPointError(
            f"{', '.join(changed)}: differs from the earlier run's, and is no setting that a run "
            f"with start_from may change ({', '.join(FREE)})"
        )
    assert config.start_from is not None
    _check_counted(earlier, config, config.start_from["generation"])


def _check_counted(earlier: RunConfig, config: RunConfig, generation: int) -> None:
    """Settings that count generations count from 0 again: none may go back without a word."""
    schedules: tuple[tuple[str, str, LinearSchedule | None], ...] = (
        ("learning_rate_micro", "learning_rate_schedule", earlier.ppo.schedule),
        ("entropy_coef_micro", "entropy_schedule", earlier.ppo.entropy_schedule),
    )
    before, after = earlier.raw["ppo"], config.raw["ppo"]
    for value, name, schedule in schedules:
        if schedule is None or any(before[key] != after.get(key) for key in (value, name)):
            continue
        raise StartPointError(
            f"ppo.{name}: the earlier run's schedule would start again at {before[value]}, and it "
            f"has reached {schedule.rate_micro(generation)}: set ppo.{value} to that without a "
            "schedule, or give a schedule for the generations of this run"
        )
    uniform = earlier.ppo.uniform_kl
    if uniform is not None and uniform.schedule is not None:
        raise StartPointError(
            "ppo.uniform_kl: the earlier run's linear schedule would start again, and a run with "
            "start_from may not change it"
        )
    if (earlier.ppo.value_warmup or 0) > generation:
        raise StartPointError("the earlier run's value warm-up was not over at this generation")
    sheet = earlier.sheet_regimes
    if sheet is not None:
        left = max(0, sheet.open_only_generations - generation)
        assert config.sheet_regimes is not None  # the same section but for this field
        if config.sheet_regimes.open_only_generations != left:
            raise StartPointError(
                f"sheet_regimes.open_only_generations must be {left}: what the earlier run had "
                "left at this generation"
            )


# -- the files -----------------------------------------------------------------------------------


def _verified(run_dir: Path, start: Mapping[str, Any]) -> tuple[dict[str, bytes], bytes, Any]:
    """The bound records by checkpoint id, the sources registry and the adoption answer."""
    base = folder(run_dir)
    if not (base / BINDING_NAME).is_file():
        raise StartPointError(
            "the start point is not in the run directory: run "
            "`python -m areneon_ml.loop import-start-point` first"
        )
    if layout.sha256_file(base / BINDING_NAME) != start["ancestry_hash"]:
        raise StartPointError(f"{START_DIR}/{BINDING_NAME} is not the one start_from names")
    try:
        registry = (base / SOURCES).read_bytes()
        records = record_files(base / "records")
        raw_adoption, adoption = read_adoption(base)
        verify_binding(base / BINDING_NAME, registry, records, raw_adoption)
    except (BindingError, RecordError, OSError, ValueError) as exc:
        raise StartPointError(f"{START_DIR}: {exc}") from exc
    return records, registry, adoption


def _json(path: Path) -> Any:
    try:
        return layout.read_json(path)
    except (OSError, layout.RunDirError) as exc:
        raise StartPointError(f"{START_DIR}/{path.name} is missing or damaged: {exc}") from exc


def earlier_config(run_dir: Path, start: Mapping[str, Any]) -> RunConfig:
    """The earlier run's config, as ``start_from`` names it."""
    try:
        found = read_run_config(_json(folder(run_dir) / layout.CONFIG))
    except RunConfigError as exc:
        raise StartPointError(f"the earlier run's config: {exc}") from exc
    if (found.hash, found.run_key) != (start["run_config_hash"], start["run_key"]):
        raise StartPointError(f"{START_DIR}/{layout.CONFIG} is not the config start_from names")
    return found


def load_start_point(config: RunConfig, run_dir: Path, encoder_version: str) -> StartPoint:
    """Read and check everything generation 0 is made from; the learner state itself is held to
    ``start_from.learner_state_hash`` when it is loaded (``learner.state.adopt_state``)."""
    start = config.start_from
    assert start is not None
    files, _registry, _adoption = _verified(run_dir, start)
    check_settings(earlier_config(run_dir, start), config)
    parsed = {key: read_record(json.loads(data)) for key, data in files.items()}
    for record in parsed.values():
        refuse_private(record.data_class, owners=is_private_run(config.raw))
        check_tier(record, config)
    records = {}
    for role in ROLES:
        found = parsed.get(start[role])
        if (
            found is None
            or found.role != role
            or found.run_config_hash != start["run_config_hash"]
            or found.learner_state_hash != start["learner_state_hash"]
        ):
            raise StartPointError(
                f"the {role} checkpoint that start_from names is not one of the stated generation"
            )
        if found.encoder_version != encoder_version:
            raise StartPointError(
                f"the {role} network was trained under another encoder version: its inputs would "
                "change"
            )
        records[role] = found
    teams = _json(folder(run_dir) / TEAM_SET)
    if any(sha256_hex(jcs(teams)) != r.team_set_manifest_hash for r in records.values()):
        raise StartPointError(f"{START_DIR}/{TEAM_SET} is not the one the records name")
    try:
        tensors = (folder(run_dir) / STATE_TENSORS).read_bytes()
        sidecar = (folder(run_dir) / STATE_SIDECAR).read_bytes()
    except OSError as exc:
        raise StartPointError(f"the stored learner state cannot be read: {exc}") from exc
    try:
        played_with = recorded(folder(run_dir))
    except (OSError, layout.RunDirError, TrainingTeamsError) as exc:
        raise StartPointError(f"{START_DIR}: {exc}") from exc
    return StartPoint(tensors, sidecar, records, tuple(teams["teams"]), played_with)


def ancestry(run_dir: Path) -> Ancestry | None:
    """What a run that started from another one brings into its provenance; None for others."""
    path = run_dir / layout.CONFIG
    start = layout.read_json(path).get("start_from") if path.is_file() else None
    if start is None:
        return None
    files, registry, adoption = _verified(run_dir, start)
    given = {start[role] for role in ROLES}
    reasons = [] if adoption is None or adoption["adoptable"] else adoption["reasons"]
    return Ancestry(
        tuple(folder(run_dir) / "records" / f"{key}.json" for key in sorted(files.keys() - given)),
        json.loads(registry),  # the bytes the import wrote: their hash is bound
        tuple(reasons),
    )
