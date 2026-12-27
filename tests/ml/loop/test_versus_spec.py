"""The head-to-head request names the encoder version of the other run's own engine-data table.

A checkpoint is written for one table; a worker given another table refuses it. So two runs
made for different tables are compared only through ``--versus-engine-data``, and the request has
to carry the version of that table, not the evaluated run's.
"""

from __future__ import annotations

import copy
import json
from argparse import Namespace
from pathlib import Path

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import _versus_spec
from areneon_ml.model.encoder import encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.progress.run import ProgressError

from tests.ml.model.support import table

REPO = Path(__file__).resolve().parents[3]


def _args(run_dir: Path, engine_data: Path | None) -> Namespace:
    return Namespace(
        versus_run_dir=run_dir,
        versus_generation=1,
        versus_engine_data=engine_data,
        versus_member=None,
        run_games=2,
        all=False,
    )


def test_two_runs_of_different_tables_are_compared_only_through_the_option(tmp_path: Path) -> None:
    source = REPO / "fixtures/contracts/v1/training-run-config/valid/tiny.json"
    (tmp_path / "other").mkdir()
    layout.write_json(tmp_path / "other" / layout.CONFIG, json.loads(source.read_text()))
    other = read_run_config(layout.read_json(tmp_path / "other" / layout.CONFIG))
    evaluated = GameData.from_table(table())
    changed = copy.deepcopy(table())
    changed["items"][0]["fling_power"] += 1
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps(changed))

    without = _versus_spec(_args(tmp_path / "other", None), evaluated)
    assert without is not None
    assert without.encoder_version == encoder_version(evaluated, other.model.encoder)
    assert without.engine_data is None

    with_option = _versus_spec(_args(tmp_path / "other", changed_path), evaluated)
    assert with_option is not None
    assert with_option.engine_data == changed_path.resolve()
    assert with_option.encoder_version == encoder_version(
        GameData.from_table(changed), other.model.encoder
    )
    # The two requests name different versions: a worker holding one table refuses the other's
    # checkpoints.
    assert with_option.encoder_version != without.encoder_version

    with pytest.raises(ProgressError, match="needs --versus-run-dir"):
        _versus_spec(
            Namespace(
                versus_run_dir=None,
                versus_generation=None,
                versus_engine_data=changed_path,
                versus_member=None,
                run_games=2,
                all=False,
            ),
            evaluated,
        )
