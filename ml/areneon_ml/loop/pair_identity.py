"""``python -m areneon_ml.loop.pair_identity``: who a committed generation's frozen pair is, read
only (#1607).

The native campaign plays a learned pair as a corpus actor and records which pair it was. This
reads that pair by the progress evaluation's own rules (``progress.run._source``): the
generation's manifest is verified against its files, the run config hash must be the one it was
committed under, both checkpoint records must be synthetic and name the manifest's checkpoints in
their roles. It also gives the pair's sampled-play policy id as the loop computes it
(``records.policy_id`` with the run's ``generation.play`` and feature set), so the campaign's
seats play under exactly that id. Nothing under the run directory is written. Prints one JCS line.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.checkpoint.rebind import RebindError, load_rebinds, old_versions
from areneon_ml.checkpoint.record import read_record
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.records import features_hash, policy_id
from areneon_ml.model import encoder
from areneon_ml.model.encoder import encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import sheet_set
from areneon_ml.private.agent_permission import OWN_TEAMS
from areneon_ml.private.owner_session import OwnerSessionError, assert_guarded_child
from areneon_ml.private.private_root import PrivateRootError, assert_private_root
from areneon_ml.progress.run import ProgressError, _source


class PairIdentityError(ValueError):
    """The pair cannot be named: the run, the generation or a record is not a public pair's."""


def _format_of(version: str) -> int | None:
    """The encoder format an ``enc<N>:<hash>`` version names, or None for any other text."""
    match = re.fullmatch(r"enc(\d+):[0-9a-f]+", version)
    return None if match is None else int(match.group(1))


def _encoder_version_at(
    stored: str, config: Any, engine_data: Path, rebind_dir: Path | None = None
) -> str:
    """The encoder version the worker states for a pair whose records name ``stored``.

    The checkpoint of an older cut is read at this one only through an approved encoder rebind
    (``checkpoint.rebind``), and then the worker's scorer states the current version, so the
    campaign expects that one. A stored version that is neither the current nor one the approved
    records rebind is refused (#1636)."""
    game = GameData.from_table(json.loads(engine_data.read_text(encoding="utf-8")))
    current = encoder_version(game, config.model.encoder)
    if stored == current:
        return current
    written = _format_of(stored)
    if written is not None and written < encoder.ENCODER_FORMAT:
        raise PairIdentityError(
            f"the pair's encoder version was written under encoder format {written}, this "
            f"checkout's is {encoder.ENCODER_FORMAT}: a pair written under an older format can "
            "be read only by the code of the last commit that has that format (see "
            "docs/architecture/reducer-encoder.md, 'An older encoder format')"
        )
    try:
        rebinds = None if rebind_dir is None else load_rebinds(rebind_dir)
        rebound = stored in old_versions(game, config.model.encoder, rebinds)
    except RebindError as error:
        raise PairIdentityError(f"the encoder rebind does not hold: {error}") from error
    if not rebound:
        raise PairIdentityError(
            "the pair's encoder version is neither this cut's nor a rebound one"
        )
    return current


def pair_identity(  # noqa: PLR0913
    run_dir: Path,
    generation: int,
    member: str | None,
    engine_data: Path | None = None,
    rebind_dir: Path | None = None,
    *,
    allow_pruned: bool = False,
    allow_private: bool = False,
) -> dict[str, Any]:
    """``allow_pruned`` takes a generation whose bulk data was deleted (``layout.prunable``: its
    games, training stream and optimizer state). None of them says who the pair is, and every
    other file is still held to the manifest. ``allow_private`` takes a pair that learned on real
    teams, from a private run directory only, and says so (``data_class``): the caller has checked
    who asks, and keeps what it writes private."""
    raw = layout.read_json(run_dir / "run-config.json")
    config = read_run_config(raw)
    try:
        source = _source(
            run_dir,
            config,
            generation,
            needs_dataset=False,
            member=member,
            allow_pruned=allow_pruned,
            allow_private=allow_private,
        )
    except (ProgressError, layout.RunDirError) as error:
        raise PairIdentityError(str(error)) from error
    if source.data_class == "private":
        assert_private_root(run_dir.absolute())
    if source.member is not None and member is None:
        raise PairIdentityError("the run is a population: name the member")
    records = (
        run_dir / "generations" / f"g{generation:06d}" / "members" / str(source.member) / "records"
        if source.member is not None
        else run_dir / "generations" / f"g{generation:06d}" / "records"
    )
    battle = read_record(layout.read_json(records / "battle.json"))
    preview = read_record(layout.read_json(records / "preview.json"))
    if battle.encoder_version != preview.encoder_version:
        raise PairIdentityError("the pair's two records name different encoder versions")
    play = config.generation.temperature_ppm
    sheet = sheet_set(config.model.encoder.options)
    return {
        # Only a pair that reads the opponent sheet has the key: the campaign then holds each of its
        # battles to the blocks it read.
        **({} if sheet is None else {"sheet_hash": sheet.feature_set_hash}),
        **({} if source.data_class == "synthetic" else {"data_class": source.data_class}),
        "lineage_id": config.lineage_id,
        "run_config_hash": config.hash,
        "generation": generation,
        "member": source.member,
        "checkpoints": {"preview": source.preview, "battle": source.battle},
        "encoder_version": (
            battle.encoder_version
            if engine_data is None
            else _encoder_version_at(battle.encoder_version, config, engine_data, rebind_dir)
        ),
        "features_hash": features_hash(config),
        "play": None if play is None else {"temperature_ppm": play},
        "policy_id": policy_id(
            source.preview,
            source.battle,
            "sample",
            temperature_ppm=play,
            features=features_hash(config),
        ),
        "mode": "sample",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m areneon_ml.loop.pair_identity")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--member", default=None)
    parser.add_argument(
        "--engine-data",
        type=Path,
        default=None,
        help="state the encoder version the worker will state at this cut's engine data",
    )
    parser.add_argument(
        "--encoder-rebind-dir",
        type=Path,
        default=None,
        help="read the encoder rebind records from here (default: config/identity)",
    )
    parser.add_argument(
        "--allow-pruned",
        action="store_true",
        help="the generation's games, training stream and optimizer state may be deleted",
    )
    parser.add_argument(
        "--allow-private",
        action="store_true",
        help="also a run on real teams, privately; an agent needs the owner's permission",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.allow_private:
            assert_guarded_child(os.environ, accepts=OWN_TEAMS)
        sys.stdout.write(
            jcs(
                pair_identity(
                    args.run_dir,
                    args.generation,
                    args.member,
                    args.engine_data,
                    args.encoder_rebind_dir,
                    allow_pruned=args.allow_pruned,
                    allow_private=args.allow_private,
                )
            ).decode()
            + "\n"
        )
    except (
        OwnerSessionError,
        PairIdentityError,
        PrivateRootError,
        layout.RunDirError,
        OSError,
        ValueError,
    ) as error:
        sys.stderr.write(f"pair-identity: {error}\n")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
