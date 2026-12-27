"""Progress and the report of a run with real teams: private, below a private root, nothing more."""

from __future__ import annotations

import json
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.inspector.progress_replay import read_progress_games
from areneon_ml.inspector.readers import InspectError
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import __main__ as module
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import EXIT_REFUSED, main
from areneon_ml.private import private_run
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import (
    ERROR_FILE,
    PrivateRunError,
    ReportPlaceError,
    guarded_report,
)
from areneon_ml.report.render import PRIVATE_BANNER

from tests.ml.loop.support import make_loop
from tests.ml.loop.test_private_class import PrivatePlayer, _public_teams
from tests.ml.private.test_private_root import root
from tests.ml.private.test_private_run import CANARY, owner
from tests.ml.progress.support import (
    FakeProgressPlayer,
    committed_manifest,
    dataset_config,
    make_run,
)
from tests.ml.progress.test_main import DATA
from tests.ml.report.support import RichPlayer

CONFIG = read_run_config(
    json.loads(json.dumps(_public_teams().raw))
    | {"team_dataset": dataset_config().raw["team_dataset"]}
)
OWNERS = read_run_config(
    json.loads(json.dumps(CONFIG.raw))
    | {
        "lineage_id": "private-x",
        "private_pool": {
            "data_class": "private",
            "snapshot_hash": "a" * 64,
            "pool_commitment": "a" * 64,
            "share_permille": 1,
        },
    }
)


class PrivateRichPlayer(PrivatePlayer, RichPlayer):
    """Such a run with plans that the report can read."""


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("private-class") / "run"
    make_loop(run_dir, CONFIG, PrivateRichPlayer(config=CONFIG)).run(1)
    return run_dir


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    return root(tmp_path, name="reports")


def progress(run: Path, out: Path | None, monkeypatch: pytest.MonkeyPatch, *more: str) -> int:
    fake = FakeProgressPlayer(CONFIG, committed_manifest(run, 0))
    monkeypatch.setattr(module, "NodeProgressPlayer", lambda **_: fake)
    place = () if out is None else ("--progress-dir", str(out))
    return main(
        [
            *("progress", "--run-dir", str(run), "--engine-data", str(DATA), "--generation", "1"),
            *("--games", "2", "--record-games", "1", *place, *more),
        ]
    )


def test_the_reports_are_private_and_lie_below_a_private_root(
    run: Path, reports: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = layout.hash_tree(run)
    out = reports / "run.progress"
    assert progress(run, out, monkeypatch) == 0
    record = layout.read_json(out / "g000001" / "progress.json")
    assert record["data_class"] == "private"
    games = sorted((out / "g000001" / "games").iterdir())
    assert {layout.read_json(path)["data_class"] for path in games} == {"private"}
    assert progress(run, out, monkeypatch) == 0  # the committed one is read and shown again
    page = reports / "run.report.html"
    where = ("--progress-dir", str(out), "--out", str(page))
    assert main(["report", "--run-dir", str(run), *where]) == 0
    text = page.read_text(encoding="utf-8")
    assert PRIVATE_BANNER in text
    assert "public-lineage runs only" not in text
    made = [out, *out.rglob("*"), page]
    assert not [path for path in made if stat.S_IMODE(path.stat().st_mode) & 0o077]
    assert layout.hash_tree(run) == before
    capsys.readouterr()
    for run_dir in (None, run):  # no replay page of it, with or without the run
        with pytest.raises(InspectError):
            read_progress_games(out, 1, run_dir=run_dir)


def test_no_report_lies_elsewhere(
    run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert progress(run, None, monkeypatch) == EXIT_REFUSED  # the default lies beside the run
    assert progress(run, tmp_path / "p", monkeypatch) == EXIT_REFUSED
    for place in ((), ("--out", str(tmp_path / "r.html"))):
        assert main(["report", "--run-dir", str(run), *place]) == EXIT_REFUSED
    assert "private-data path segment" in capsys.readouterr().err
    assert not (tmp_path / "p").exists()
    assert sorted(path.name for path in run.parent.iterdir()) == ["run"]


def test_no_other_run_is_met_and_no_page_of_a_game_is_made(
    run: Path,
    reports: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_run(tmp_path / "other", generations=1)
    other = ("--versus-run-dir", str(tmp_path / "other"), "--versus-generation", "1")
    more = ("--run-games", "2")
    assert progress(run, reports / "p", monkeypatch, *other, *more) == EXIT_REFUSED
    assert "not compared with another run" in capsys.readouterr().err
    assert progress(run, reports / "p", monkeypatch, "--situational") == EXIT_REFUSED
    page = ("report", "--run-dir", str(run), "--out", str(reports / "r.html"))
    for extra in (("--inspect-dir", str(tmp_path)), ("--situational", str(tmp_path / "s"))):
        assert main([*page, *extra]) == EXIT_REFUSED
        assert "no replay pages" in capsys.readouterr().err


def test_a_run_whose_records_are_of_the_other_class_is_not_reported(
    run: Path, reports: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    path = layout.generation_dir(copy, 1)
    record: dict[str, Any] = layout.read_json(path / "records/battle.json")
    layout.write_json(path / "records/battle.json", record | {"data_class": "synthetic"})
    manifest = layout.read_json(path / layout.MANIFEST)
    layout.write_json(path / layout.MANIFEST, manifest | {"files": layout.hash_tree(path)})
    assert main(["report", "--run-dir", str(copy), "--out", str(reports)]) == EXIT_REFUSED
    assert "records/battle.json is not private" in capsys.readouterr().err


def test_only_the_owner_reports_on_a_run_with_their_own_teams(tmp_path: Path) -> None:
    run_dir, out = root(tmp_path, name="run"), tmp_path / "private-data" / "reports"
    agent = OwnerSession(
        env={"AI_AGENT": "1"}, is_terminal=lambda: (True, True, True), open_terminal=lambda: None
    )
    with pytest.raises(OwnerSessionError):
        guarded_report(OWNERS, run_dir, out, lambda: pytest.fail("reached"), session=agent)
    assert not out.exists()
    assert guarded_report(OWNERS, run_dir, out, lambda: 1, session=owner()) == 1

    def fail() -> None:
        raise ValueError(CANARY)

    with pytest.raises(PrivateRunError, match="in the directory of the reports") as caught:
        guarded_report(OWNERS, run_dir, out, fail, session=owner())
    assert CANARY not in str(caught.value)
    assert CANARY in (out / ERROR_FILE).read_text()
    assert list(run_dir.iterdir()) == []


def test_the_reports_do_not_lie_in_the_run_or_in_an_open_directory(tmp_path: Path) -> None:
    run_dir, wide = root(tmp_path, name="run"), root(tmp_path, 0o755, "wide")
    for out in (run_dir, run_dir / "progress"):
        with pytest.raises(ReportPlaceError):
            private_run.guarded_report(CONFIG, run_dir, out, lambda: pytest.fail("reached"))
    for out in (wide, wide / "a" / "b"):
        with pytest.raises(PrivateRootError):
            guarded_report(CONFIG, run_dir, out, lambda: pytest.fail("reached"))
