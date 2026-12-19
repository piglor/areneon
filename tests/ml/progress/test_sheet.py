"""A pair that reads the opponent sheet is evaluated like any other (ADR-027 slice 5, #1272 part 3).

The refusal of part 2 is lifted: the run reaches the ordinary checks of its generation. The seats
build the blocks on the Node side (``packages/team-dataset/test/progress-sheet.python.test.ts``).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config
from areneon_ml.progress.records import ORACLE_NOTICE, read_progress_record
from areneon_ml.progress.run import ProgressError, _source, summary_of
from areneon_ml.progress.team_sheets import closed_view
from areneon_ml.report.model import _progress_facts

from tests.ml.progress.support import dataset_config, sample

SET = {"feature_set": "opponent-sheet/1", "feature_set_hash": "d" * 64}


def test_a_run_that_reads_the_sheet_is_no_longer_refused(tmp_path: Path) -> None:
    raw = copy.deepcopy(dataset_config().raw)
    raw["model"]["encoder"]["options"] = {"opponent_sheet": SET}
    with pytest.raises(ProgressError, match="is not committed"):
        _source(tmp_path, read_run_config(raw), 0)


def _oracle_record() -> dict[str, Any]:
    """The sample sheet match, renamed as the E2 oracle diagnostic: a record that reads back."""
    record = copy.deepcopy(sample("progress-evaluation-record-2/valid/sheet-match"))
    record["matches"][0]["match_id"] = "oracle-actor-rule-argmax"
    record["matches"][0]["sheet_source"] = {"kind": "oracle-diagnostic", "hash": "ab" * 32}
    record["matches"][0]["diagnostic"] = ORACLE_NOTICE
    for row in record["games"]:
        row["match_id"] = "oracle-actor-rule-argmax"
    return read_progress_record(record)


def test_an_oracle_match_is_summarised_with_its_source_and_notice_and_is_not_a_closed_result() -> (
    None
):
    record = _oracle_record()
    (found,) = summary_of(record)
    assert found["diagnostic"] == ORACLE_NOTICE
    assert found["sheet_source"]["kind"] == "oracle-diagnostic"
    assert closed_view(record)["matches"] == []
    facts = _progress_facts(record, None, None)
    assert [m.team_sheets for m in facts.matches] == ["oracle"]
    assert facts.matches[0].sheet_source == {"kind": "oracle-diagnostic", "hash": "ab" * 32}


def test_a_belief_match_is_summarised_with_its_source_and_no_notice() -> None:
    record = copy.deepcopy(sample("progress-evaluation-record-2/valid/sheet-match"))
    record["matches"][0]["sheet_source"] = {"kind": "belief", "hash": "ab" * 32}
    (found,) = summary_of(read_progress_record(record))
    assert found["sheet_source"]["kind"] == "belief"
    assert "diagnostic" not in found
