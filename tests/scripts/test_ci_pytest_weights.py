from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import ci_pytest_weights as weights

JUNIT = """<?xml version="1.0"?><testsuites><testsuite>
<testcase classname="tests.test_a" name="test_x[p]" time="100.4"/>
<testcase classname="tests.test_a" name="test_x[q]" time="2"/>
<testcase classname="tests.test_a" name="test_y" time="90"/>
<testcase classname="tests.test_a.TestK" name="test_z[r]" time="70.6"/>
</testsuite></testsuites>"""


def _tree(root: Path) -> None:
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text("")


def test_node_id_of_a_function_and_of_a_method(tmp_path: Path) -> None:
    _tree(tmp_path)
    assert weights.node_id("tests.test_a", "test_y", tmp_path) == (
        "tests/test_a.py",
        "tests/test_a.py::test_y",
    )
    assert weights.node_id("tests.test_a.TestK", "t[1]", tmp_path)[1] == (
        "tests/test_a.py::TestK::t[1]"
    )
    with pytest.raises(ValueError, match="no test file"):
        weights.node_id("tests.nope", "t", tmp_path)


def test_weights_split_slow_parametrizations_from_the_rest(tmp_path: Path) -> None:
    _tree(tmp_path)
    junit = tmp_path / "junit.xml"
    junit.write_text(JUNIT)
    assert weights.weights([[junit]], 60, tmp_path) == {
        "files": {"tests/test_a.py": 92},
        "items": {
            "tests/test_a.py::TestK::test_z[r]": 71,
            "tests/test_a.py::test_x[p]": 100,
        },
    }


def _run(root: Path, name: str, shards: list[dict[str, float]]) -> Path:
    for i, shard in enumerate(shards, 1):
        folder = root / name / f"python-shard-{i}"
        folder.mkdir(parents=True)
        cases = "".join(
            f'<testcase classname="tests.test_a" name="{test}" time="{seconds}"/>'
            for test, seconds in shard.items()
        )
        (folder / f"junit-{i}.xml").write_text(f"<testsuites>{cases}</testsuites>")
    return root / name


def test_a_test_weighs_its_median_over_the_runs(tmp_path: Path) -> None:
    _tree(tmp_path)
    runs = [
        _run(tmp_path, "slow", [{"test_x[p]": 150, "test_y": 30}, {"test_x[q]": 61}]),
        _run(tmp_path, "usual", [{"test_x[p]": 90}, {"test_y": 20, "test_x[q]": 40}]),
        # A test that a run does not have (it is newer) weighs the median of the runs that have it.
        _run(tmp_path, "fast", [{"test_y": 10}]),
    ]
    assert weights.weights([weights.junit_files(run) for run in runs], 60, tmp_path) == {
        "files": {"tests/test_a.py": 70},
        "items": {"tests/test_a.py::test_x[p]": 120},
    }


def test_a_run_folder_without_a_junit_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no junit file"):
        weights.junit_files(tmp_path)


def test_main_writes_the_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "w.json"
    run = tmp_path / "run"
    run.mkdir()
    junit = run / "junit-1.xml"
    junit.write_text("<testsuites/>")
    assert weights.main(["x", str(run), "--output", str(out)]) == 0
    assert json.loads(out.read_text()) == {"files": {}, "items": {}}
    junit.write_text("<testsuites><testcase classname='nope' name='t'/></testsuites>")
    assert weights.main(["x", str(run), "--output", str(out)]) == 2
    assert "no test file" in capsys.readouterr().err
