"""The dashboard says where a run went on in another inference environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from areneon_ml.loop import layout
from areneon_ml.loop.environment_change import ENVIRONMENT_CHANGE, EnvironmentChange
from areneon_ml.report.model import ReportError, read_report_model
from areneon_ml.report.render import build_report

from tests.ml.report.support import _reseal, make_run


def test_the_dashboard_says_where_the_environment_changed_and_what_can_be_equal(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    make_run(run, 5)
    assert "environment changed" not in build_report(read_report_model(run, None))
    for number, change in {
        3: EnvironmentChange(2, ("driver_version", "gpu_name")),
        4: EnvironmentChange(3, ("processor",)),
    }.items():
        change.write(layout.generation_dir(run, number))
        _reseal(run, number)
    model = read_report_model(run, None)
    assert f"generations/g000003/{ENVIRONMENT_CHANGE}" in model.inputs
    page = build_report(model)
    assert "at generation 3: driver_version, gpu_name; at generation 4: processor." in page
    assert "Generations of one environment: 1 to 2, 3, 4 to 5." in page


@pytest.mark.parametrize("fields", [[], ["a nickname"], ["gpu_name", 1]])
def test_the_dashboard_refuses_a_malformed_record(tmp_path: Path, fields: list[Any]) -> None:
    run = tmp_path / "run"
    make_run(run, 1)
    layout.write_json(
        layout.generation_dir(run, 1) / ENVIRONMENT_CHANGE,
        {"after_generation": 0, "fields": fields},
    )
    _reseal(run, 1)
    with pytest.raises(ReportError, match="generation 1: environment-change") as refused:
        read_report_model(run, None)
    assert "nickname" not in str(refused.value)
