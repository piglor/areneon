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
import sys
from pathlib import Path
from typing import Any

from areneon_contracts.contracts import jcs

from areneon_ml.checkpoint.record import read_record
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.records import features_hash, policy_id
from areneon_ml.model.options import sheet_set
from areneon_ml.progress.run import ProgressError, _source


class PairIdentityError(ValueError):
    """The pair cannot be named: the run, the generation or a record is not a public pair's."""


def pair_identity(run_dir: Path, generation: int, member: str | None) -> dict[str, Any]:
    raw = layout.read_json(run_dir / "run-config.json")
    config = read_run_config(raw)
    if sheet_set(config.model.encoder.options) is not None:
        raise PairIdentityError("the pair reads an opponent sheet, which the campaign cannot play")
    try:
        source = _source(run_dir, config, generation, needs_dataset=False, member=member)
    except (ProgressError, layout.RunDirError) as error:
        raise PairIdentityError(str(error)) from error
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
    return {
        "lineage_id": config.lineage_id,
        "run_config_hash": config.hash,
        "generation": generation,
        "member": source.member,
        "checkpoints": {"preview": source.preview, "battle": source.battle},
        "encoder_version": battle.encoder_version,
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
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.write(
            jcs(pair_identity(args.run_dir, args.generation, args.member)).decode() + "\n"
        )
    except (PairIdentityError, layout.RunDirError, OSError, ValueError) as error:
        sys.stderr.write(f"pair-identity: {error}\n")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
