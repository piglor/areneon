"""Loading the pair and the filler queries for the inference module and its tools (ADR-032 §4).

The networks come through ``load_checkpoint`` (the id-checked path every worker uses): from a run
directory by checkpoint id, or, for the gate tools, seeded and untrained from a run config's
``model`` section, written to a scratch run directory first so the very same id check runs.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from areneon_ml.checkpoint.files import checkpoint_bytes, checkpoint_id, load_checkpoint
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ModelConfig, PolicyNetwork, init_network
from areneon_ml.native_play.queries import REPO, encode_view, sample_views
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path
from areneon_ml.worker.checkpoints import CheckpointStore

ENGINE_DATA = engine_data_path(ACTIVE_FORMAT)
MAIN_CONFIG = REPO / "config" / "training" / "public-gpu16.json"


def load_game(path: Path = ENGINE_DATA) -> GameData:
    return GameData.from_table(json.loads(path.read_text(encoding="utf-8")))


def load_pair(
    run_dir: Path, preview_id: str, battle_id: str, game: GameData
) -> dict[str, PolicyNetwork]:
    store = CheckpointStore(run_dir)
    return {
        role: load_checkpoint(store.load(found), game, found, role=role)
        for role, found in (("preview", preview_id), ("battle", battle_id))
    }


def seeded_pair(
    config_path: Path, game: GameData, scratch: Path | None = None
) -> dict[str, PolicyNetwork]:
    """An untrained pair of ``config_path``'s model section, loaded back through the id check."""
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    model = ModelConfig.from_dict(config["model"])
    seeds = config["seeds"]
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        run_dir = Path(tmp)
        (run_dir / "checkpoints").mkdir()
        ids = {}
        for role in ("preview", "battle"):
            data = checkpoint_bytes(init_network(role, game, model, seeds[f"init_{role}"]), game)
            ids[role] = checkpoint_id(data)
            (run_dir / "checkpoints" / f"{ids[role]}.safetensors").write_bytes(data)
        return load_pair(run_dir, ids["preview"], ids["battle"], game)


def fillers(networks: dict[str, PolicyNetwork], game: GameData) -> dict[str, EncodedQuery]:
    """The padding query of each role: the committed sample of that role with one candidate, so it
    fits every bucket."""
    views = {v["observation"]["kind"]: v for v in sample_views()}
    return {
        role: encode_view(
            Encoder(game, net.config.encoder),
            {**views[role], "candidates": views[role]["candidates"][:1]},
        )
        for role, net in networks.items()
    }
