"""Copy a stored generation of an earlier run into a new run directory as its start.

``describe`` prints the ``start_from`` block for the new run's config; ``import_start_point`` copies
the files that block names (``start_point.py`` says which). The earlier run is only read: every
manifest up to the generation is verified, as ``loop provenance`` does, but older games may be gone.
A run on the owner's own teams is a start only for another such run. Then the owner alone calls
both commands, in their own terminal, and both runs lie below their ``private-data/``. Refused is
any other run with real teams, a population, a tainted generation in the ancestry and, unless the
new run is an experiment arm, a native engine below the full tier.
A pair that may not be adopted for another reason may still be a start, for an experiment; the
reasons go with it and hold for every pair of the new run.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.checkpoint.binding import (
    ADOPTION_FORMAT,
    ADOPTION_NAME,
    BINDING_NAME,
    binding_bytes,
)
from areneon_ml.checkpoint.record import read_record
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.adoption import adoption_answer
from areneon_ml.loop.backend_events import known_events
from areneon_ml.loop.driver import lineage_paths, provenance_graph, sources_registry
from areneon_ml.loop.start_point import (
    SOURCES,
    STATE_SIDECAR,
    STATE_TENSORS,
    TEAM_SET,
    StartPointError,
    check_settings,
    check_tier,
    folder,
    refuse_private,
)
from areneon_ml.loop.training_teams import RECORD as TRAINING_TEAMS
from areneon_ml.model.network import ROLES
from areneon_ml.private.owner_session import OwnerSession
from areneon_ml.private.private_root import PrivateRootError, write_private_file
from areneon_ml.private.private_run import guarded_run, guarded_start, is_private_run


def _adoption(earlier: Path, generation: int, pair: list[str]) -> bytes | None:
    """The stored answer for a pair with natively played games in its ancestry; None for others."""
    if known_events(earlier).lost:
        raise StartPointError(
            "this copy of the run lacks lines of its backend event log, so nobody can say whether "
            "a generation of it was tainted"
        )
    if provenance_graph(earlier, allow_pruned=True).tainted_ancestry(pair):
        raise StartPointError("the lineage up to this generation holds an uncleared taint")
    answer = adoption_answer(earlier, generation, allow_pruned=True)
    if not answer["native"]:
        return None
    # Only what stays the same while the earlier run goes on: the block is written before the copy.
    return bytes(
        jcs(
            {
                "format": ADOPTION_FORMAT,
                "adoptable": answer["adoptable"],
                "not_for_adoption": not answer["adoptable"],
                "reasons": answer["reasons"],
            }
        )
    )


def _tensors(path: Path) -> bytes:
    if not path.is_file():
        raise StartPointError("this copy of the run no longer has the generation's learner state")
    return path.read_bytes()


def _below_private_data(run_dir: Path) -> bool:
    """Whether the run, or the config a link there leads to, lies below a ``private-data``."""
    return any(
        "private-data" in Path(os.path.realpath(path)).parts
        for path in (run_dir, run_dir / layout.CONFIG)
    )


def _collect(earlier: Path, generation: int) -> tuple[dict[str, bytes], dict[str, Any], RunConfig]:
    """The files by name, the ``start_from`` block without ``optimiser``, the earlier config."""
    config = read_run_config(layout.read_json(earlier / layout.CONFIG))
    owners = is_private_run(config.raw)
    refuse_private(config.data_class, owners=owners)
    if owners and "private-data" not in Path(os.path.realpath(earlier)).parts:
        raise PrivateRootError("no_private_data_segment")
    if config.population:
        raise StartPointError("the earlier run is a population: it has no single pair")
    newest = layout.latest_complete(earlier)
    if newest is None or not 1 <= generation <= newest.generation:
        raise StartPointError(f"generation {generation} is not a trained, committed one of the run")
    # Verifies every manifest up to it. The games are not needed: they may have been deleted.
    registry = jcs(sources_registry(earlier, last=generation, allow_pruned=True))
    source = layout.generation_dir(earlier, generation)
    manifest = layout.read_json(source / layout.MANIFEST)
    pair = {role: manifest["checkpoints"][role] for role in ROLES}
    records = {}
    for path in lineage_paths(earlier, generation):
        record = read_record(layout.read_json(path))
        refuse_private(record.data_class, owners=owners)
        records[record.checkpoint_id] = path.read_bytes()
    adoption = _adoption(earlier, generation, list(pair.values()))
    played_with = source / TRAINING_TEAMS
    binding = binding_bytes(records, registry, adoption)
    files = {
        layout.CONFIG: (earlier / layout.CONFIG).read_bytes(),
        STATE_TENSORS: _tensors(source / f"learner-{generation}.safetensors"),
        STATE_SIDECAR: (source / f"learner-{generation}.json").read_bytes(),
        TEAM_SET: (source / TEAM_SET).read_bytes(),
        SOURCES: registry,
        **{f"records/{key}.json": data for key, data in records.items()},
        **({} if adoption is None else {ADOPTION_NAME: adoption}),
        **({TRAINING_TEAMS: played_with.read_bytes()} if played_with.is_file() else {}),
        BINDING_NAME: binding,  # last: a copy that was cut off has none
    }
    block = {
        "run_key": config.run_key,
        "run_config_hash": config.hash,
        "generation": generation,
        **pair,
        "learner_state_hash": manifest["learner_state_hash"],
        "ancestry_hash": sha256_hex(binding),
    }
    return files, block, config


def describe(
    earlier: Path, generation: int, optimiser: str, *, session: OwnerSession | None = None
) -> dict[str, Any]:
    """The ``start_from`` block of a run that starts from this generation: hashes and numbers."""

    def body() -> dict[str, Any]:
        return {**_collect(earlier, generation)[1], "optimiser": optimiser}

    # By its place alone, before anything there is opened.
    if not _below_private_data(earlier):
        return body()
    return guarded_start(earlier, body, session=session)


def write_block(
    earlier: Path,
    generation: int,
    optimiser: str,
    out: Path,
    *,
    session: OwnerSession | None = None,
) -> dict[str, Any]:
    """The block in a new file. The owner's terminal check refuses a command whose output is sent to
    a file, so for a run on their teams this is the way to one; it lies below ``private-data``."""
    block = describe(earlier, generation, optimiser, session=session)
    data = jcs({"start_from": block}) + b"\n"
    if _below_private_data(earlier):
        write_private_file(out.parent.absolute(), out.name, data)
    else:
        with out.open("xb") as file:
            file.write(data)
    return {"written": str(out)}


def import_start_point(
    earlier: Path, run_dir: Path, config: RunConfig, *, session: OwnerSession | None = None
) -> dict[str, Any]:
    """Copy the start that ``config`` names into ``run_dir``; a rerun changes nothing."""
    start = config.start_from
    if start is None:
        raise StartPointError("the run config has no start_from")
    owners = is_private_run(config.raw)
    if not owners and not _below_private_data(earlier):
        return _import(earlier, run_dir, config, start)
    refuse_private("private", owners=owners)
    before, after = Path(os.path.realpath(earlier)), Path(os.path.realpath(run_dir))
    if before == after or before in after.parents:
        # Not even the words of an error go there.
        raise StartPointError("--run-dir is in the earlier run's directory, which is only read")
    return guarded_start(
        earlier,
        lambda: guarded_run(
            config.raw, run_dir, lambda: _import(earlier, run_dir, config, start), session=session
        ),
        session=session,
    )


def _import(
    earlier: Path, run_dir: Path, config: RunConfig, start: Mapping[str, Any]
) -> dict[str, Any]:
    held = run_dir / layout.CONFIG
    if held.is_file() and layout.read_json(held) != config.raw:
        raise StartPointError("--run-dir is the directory of another run: nothing is copied there")
    files, block, before = _collect(earlier, start["generation"])
    other = sorted(key for key, value in block.items() if start[key] != value)
    if other:
        raise StartPointError(
            f"start_from.{', '.join(other)}: not what the earlier run holds at this generation "
            "(`python -m areneon_ml.loop start-point` prints the block)"
        )
    check_settings(before, config)
    for name, data in files.items():
        if name.startswith("records/"):
            check_tier(read_record(json.loads(data)), config)
    base = folder(run_dir)
    with layout.run_lock(run_dir):
        layout.ensure_run_dirs(run_dir)
        for name, data in files.items():
            target = base / name
            if target.exists() and target.read_bytes() != data:
                raise StartPointError(f"the run directory already holds another start ({name})")
            layout.write_atomic(target, data)
    return dict(start)
