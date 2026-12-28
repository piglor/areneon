"""Progress and the report of a run with real teams: private, below a private root, nothing more."""

from __future__ import annotations

import json
import shutil
import stat
import time
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts import contracts
from areneon_contracts.contracts import jcs
from areneon_ml.inspector.progress_replay import read_progress_games
from areneon_ml.inspector.readers import InspectError
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import __main__ as module
from areneon_ml.loop import layout
from areneon_ml.loop.__main__ import EXIT_REFUSED, main
from areneon_ml.loop.left_out import FORMAT, holds_games, left_out_file
from areneon_ml.loop.training_teams import pool_key
from areneon_ml.loop.warm_start import import_clone
from areneon_ml.model.gamedata import GameData
from areneon_ml.private import private_run, start_permit
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import (
    ERROR_FILE,
    PrivateRunError,
    ReportPlaceError,
    guarded_report,
)
from areneon_ml.report import dominated
from areneon_ml.report.render import PRIVATE_BANNER

from tests.ml.loop.support import make_loop, reseal
from tests.ml.loop.test_private_class import PrivatePlayer, _public_teams
from tests.ml.loop.test_warm_start import clone_ids, clone_output
from tests.ml.private.test_private_root import root
from tests.ml.private.test_private_run import CANARY, owner
from tests.ml.private.test_start_permit import write_declaration
from tests.ml.progress.support import (
    FakeProgressPlayer,
    committed_manifest,
    dataset_config,
    make_run,
)
from tests.ml.progress.test_main import DATA
from tests.ml.report.support import RichPlayer

MACHINE = "01234567-89ab-cdef-0123-456789abcdef"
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
    config = read_run_config(json.loads((run / "run-config.json").read_text()))
    fake = FakeProgressPlayer(config, committed_manifest(run, 0))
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
    assert "--versus-run-dir are not for" in capsys.readouterr().err
    assert progress(run, reports / "p", monkeypatch, "--situational") == EXIT_REFUSED
    page = ("report", "--run-dir", str(run), "--out", str(reports / "r.html"))
    for extra in (("--inspect-dir", str(tmp_path)), ("--situational", str(tmp_path / "s"))):
        assert main([*page, *extra]) == EXIT_REFUSED
        assert "no replay pages" in capsys.readouterr().err


def test_a_run_that_went_on_without_its_games_is_followed_too(
    run: Path, reports: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On its next machine such a run has the hash of its training teams, and no stored games."""
    copy, out = tmp_path / "copy", reports / "p"
    shutil.copytree(run, copy)
    path = layout.generation_dir(copy, 1)
    layout.write_json(path / "training-teams.json", {"sha256": "a" * 64})
    reseal(copy, 1)
    games = {name: digest for name, digest in layout.hash_tree(path).items() if holds_games(name)}
    assert "stream.jsonl" in games
    for name in games:
        (path / name).unlink()
    report = ["report", "--run-dir", str(copy), "--out", str(reports / "r.html")]
    assert main(report) == EXIT_REFUSED  # nothing says that they are missing on purpose
    entry = {"files": games, "refused_games": {"refused_choice": 0, "wrong_list": 0}}
    listed = {"format": FORMAT, "generations": {"1": entry}}
    left_out_file(copy).write_text(json.dumps(listed), encoding="utf-8")
    assert progress(copy, out, monkeypatch) == 0
    assert main([*report, "--progress-dir", str(out)]) == 0
    # The list excuses only what it names.
    (path / "plan.json").unlink()
    assert main(report) == EXIT_REFUSED


def test_a_run_whose_records_are_of_the_other_class_is_not_reported(
    run: Path, reports: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    path = layout.generation_dir(copy, 1)
    record: dict[str, Any] = layout.read_json(path / "records/battle.json")
    layout.write_json(path / "records/battle.json", record | {"data_class": "synthetic"})
    reseal(copy, 1)
    assert main(["report", "--run-dir", str(copy), "--out", str(reports)]) == EXIT_REFUSED
    assert "battle" not in capsys.readouterr().err
    assert "records/battle.json is not private" in (reports / ERROR_FILE).read_text()


def places(value: Any, at: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """The way to every text and to every key of a JSON value; of the like entries of a list (rows
    of a table), the first one that has it."""
    seen: set[Any] = set()
    pairs = value.items() if isinstance(value, dict) else enumerate(value)
    for key, found in pairs:
        if isinstance(found, dict | list):
            for way in places(found):
                shape = way if isinstance(value, list) else (key, *way)
                if shape not in seen:
                    seen.add(shape)
                    yield (*at, key, *way)
        if isinstance(value, dict) or (isinstance(found, str) and not seen):
            seen.add(str)
            yield (*at, key)


def with_canary(text: str, way: tuple[Any, ...]) -> str:
    """The JSON text with the canary in the place of the text that ``way`` leads to; or, where it
    leads to something else, of its key."""
    value = holder = json.loads(text)
    for key in way[:-1]:
        holder = holder[key]
    if isinstance(holder[way[-1]], str):
        holder[way[-1]] = CANARY
    else:
        holder[CANARY] = holder.pop(way[-1])
    return jcs(value).decode() + "\n"


def test_every_shape_of_a_file_gets_the_canary() -> None:
    value = {"a": [{"b": "x"}, {"b": "y", "c": ["z", "w"]}], "d": 1}
    ways = [("a", 0, "b"), ("a", 1, "c", 0), ("a", 1, "c"), ("a",), ("d",)]
    assert list(places(value)) == ways
    changed = json.loads(with_canary(json.dumps(value), ways[1]))
    assert changed["a"][1]["c"] == [CANARY, "w"]
    assert CANARY in json.loads(with_canary(json.dumps(value), ways[4]))


def with_every_fact(run: Path, copy: Path) -> Path:
    """A copy of the run whose generation 1 also holds the files that only some generations have."""
    shutil.copytree(run, copy)
    path = layout.generation_dir(copy, 1)
    (path / "refused-games").mkdir()
    (path / "refused-games" / "game-1-a.json").write_text('{"cause":"candidate_list","game":1}')
    changed = {"after_generation": 0, "fields": ["gpu_name"]}
    layout.write_json(path / "environment-change.json", changed)
    summary = layout.read_json(path / "generation.json")
    sheet = {"requests": 2, "refused": 1, "refusals": [{"code": "reader_flagged", "count": 1}]}
    summary["games"][0] |= {"sheet": sheet}
    layout.write_json(path / "generation.json", summary)
    reseal(copy, 1)
    return path


class Once:
    """A schema's validator that looks at the same value once: of the files each command reads, all
    but one are as they were. A value with a fault is looked at every time."""

    def __init__(self, validator: Any) -> None:
        self.validator, self.passed = validator, set[str]()

    def iter_errors(self, instance: object) -> Iterator[Any]:
        text = json.dumps(instance)
        if text in self.passed:
            return iter(())
        errors = list(self.validator.iter_errors(instance))
        if not errors:
            self.passed.add(text)
        return iter(errors)


def test_a_value_with_a_fault_is_found_every_time() -> None:
    once = Once(contracts._validator("native-check-result", 1))
    first = [error.message for error in once.iter_errors({"a": 1})]
    assert first
    assert [error.message for error in once.iter_errors({"a": 1})] == first


@pytest.mark.parametrize(
    ("of", "wanted"), [("run", {0, EXIT_REFUSED}), ("evaluation", {EXIT_REFUSED})]
)
def test_no_text_of_a_file_reaches_the_page_or_the_terminal(  # noqa: PLR0913, PLR0917
    of: str,
    wanted: set[int],
    run: Path,
    reports: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A team's line stands in turn in the place of every text (or key) of the files that the two
    commands read of a generation: its own, its metrics and its evaluation. Neither shows it."""
    # Hundreds of commands: the committed tables are read once, and nothing waits for the disk.
    game = GameData.from_table(json.loads(DATA.read_text(encoding="utf-8")))
    monkeypatch.setattr(GameData, "from_table", lambda *_: game)
    for table in ("committed_move_classes", "committed_dominated_table"):
        monkeypatch.setattr(dominated, table, cache(getattr(dominated, table)))
    monkeypatch.setattr("os.fsync", lambda _: None)
    validator = contracts._validator
    monkeypatch.setattr(
        contracts, "_validator", cache(lambda name, version: Once(validator(name, version)))
    )
    copy, out, page = tmp_path / "copy", reports / "p", reports / "r.html"
    path = with_every_fact(run, copy)
    assert progress(copy, out, monkeypatch) == 0
    report = ("report", "--run-dir", str(copy), "--out", str(page))
    evaluation = ("--progress-dir", str(out))
    assert main([*report, *evaluation]) == 0
    # The control: both searches find a text that is shown.
    assert CONFIG.run_key in page.read_text(encoding="utf-8")
    assert str(page) in capsys.readouterr().out
    codes, quoted = set(), 0
    read = (path, copy / "metrics", out / "g000001")
    found = {file.name: file for place in read for file in place.rglob("*.json")}
    # The learner's state is not read. The stored games are alike, so one stands for all of them.
    left_out = {
        layout.MANIFEST,
        "learner-1.json",
        *(f.name for f in (out / "g000001/games").iterdir()),
    }
    left_out.remove("actor-rule-sample-0.json")
    files = [file for name, file in found.items() if name not in left_out]
    assert {"progress.json", "plan.json", "generation.json", "battle.json"} <= {
        file.name for file in files
    }
    # Two tests, for the time limit of one: together they have every file.
    for file in (one for one in files if one.is_relative_to(out) == (of == "evaluation")):
        before = file.read_text(encoding="utf-8")
        for way in places(json.loads(before)):
            file.write_text(with_canary(before, way), encoding="utf-8")
            reseal(copy, 1)
            sealed = layout.read_json(out / "g000001" / layout.MANIFEST)
            sealed["files"] = layout.hash_tree(out / "g000001")
            layout.write_json(out / "g000001" / layout.MANIFEST, sealed)
            page.unlink(missing_ok=True)
            # An evaluation names the generation it measured, so it is left out for a changed one.
            codes.add(main([*report, *(evaluation if file.is_relative_to(out) else ())]))
            if file.is_relative_to(out) or file.parent.name == "records":
                codes.add(progress(copy, out, monkeypatch))
            assert "Choice Scarf" not in "".join(capsys.readouterr()), f"{file.name} {way}"
            kept = (reports / ERROR_FILE).read_text() if (reports / ERROR_FILE).exists() else ""
            (reports / ERROR_FILE).unlink(missing_ok=True)
            # A file refused for its form would never be read as far as the text.
            assert "(JCS) form" not in kept, file.name
            quoted += "Choice Scarf" in kept
            if page.exists():
                assert "Choice Scarf" not in page.read_text(encoding="utf-8"), file.name
        file.write_text(before, encoding="utf-8")
    assert codes == wanted  # most places are refused, a few of the run are read by nobody
    assert quoted > 100  # the control: the errors do quote the text, and only the file has it


def test_the_words_of_a_failed_game_are_kept_back(
    run: Path, reports: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise ValueError(CANARY)

    monkeypatch.setattr(FakeProgressPlayer, "progress", fail)
    assert progress(run, reports / "p", monkeypatch) == EXIT_REFUSED
    assert "Choice Scarf" not in "".join(capsys.readouterr())
    assert CANARY in (reports / "p" / ERROR_FILE).read_text()


@pytest.fixture(scope="module")
def warm_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run with real teams that starts from a pair of public networks."""
    run_dir = tmp_path_factory.mktemp("private-warm") / "run"
    clone = clone_output(tmp_path_factory.mktemp("clone"))
    import_clone(clone, run_dir)
    config = read_run_config(json.loads(json.dumps(CONFIG.raw)) | {"warm_start": clone_ids(clone)})
    make_loop(run_dir, config, PrivateRichPlayer(config=config)).run(1)
    return run_dir


def test_a_run_that_started_from_a_public_pair_is_reported(
    warm_run: Path, reports: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = reports / "r.html"
    report = ("report", "--out", str(page), "--run-dir")
    assert main([*report, str(warm_run)]) == 0
    assert PRIVATE_BANNER in page.read_text(encoding="utf-8")
    capsys.readouterr()
    for generation, data_class in ((0, "private"), (1, "synthetic")):  # each the other way round
        copy = tmp_path / f"copy-{generation}"
        shutil.copytree(warm_run, copy)
        file = layout.generation_dir(copy, generation) / "records" / "battle.json"
        layout.write_json(file, layout.read_json(file) | {"data_class": data_class})
        reseal(copy, generation)
        assert main([*report, str(copy)]) == EXIT_REFUSED


@pytest.mark.parametrize("generation", [0, 1])
def test_a_run_that_started_from_a_public_pair_is_evaluated(
    warm_run: Path, reports: Path, monkeypatch: pytest.MonkeyPatch, generation: int
) -> None:
    config = layout.read_json(warm_run / layout.CONFIG)
    monkeypatch.setitem(globals(), "CONFIG", read_run_config(config))
    wanted = ("--generation", str(generation))
    assert progress(warm_run, reports / "p", monkeypatch, *wanted) == 0
    record = layout.read_json(reports / "p" / f"g{generation:06d}" / "progress.json")
    assert (record["schema_version"], record["data_class"]) == (3, "private")


def test_nothing_is_written_beside_the_private_directory(
    run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The log of the looks lies beside the reports, so they need a directory below it."""
    top = tmp_path / "private-data"
    top.mkdir(mode=0o700)
    assert progress(run, top, monkeypatch) == EXIT_REFUSED
    assert main(["report", "--run-dir", str(run), "--out", str(top / "r.html")]) == EXIT_REFUSED
    assert "a directory of their own below private-data" in capsys.readouterr().err
    assert list(top.iterdir()) == []
    assert [path.name for path in tmp_path.iterdir()] == ["private-data"]
    assert progress(run, top / "p", monkeypatch) == 0
    assert sorted(path.name for path in top.iterdir()) == ["p", "p.looks.jsonl"]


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


def test_the_strength_check_of_a_run_with_the_owners_teams_needs_their_permit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The watchdog starts this command beside the run, on a machine without a terminal."""
    run_dir = root(tmp_path, name="run")
    top = run_dir.parent
    top.chmod(0o700)
    make_loop(run_dir, OWNERS, PrivateRichPlayer(config=OWNERS)).run(1)
    teams = top / "training-teams" / f"{pool_key(OWNERS.raw)}.json"
    teams.parent.mkdir(mode=0o700)
    teams.write_text(CANARY)
    for name in ("CLAUDECODE", "AI_AGENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(start_permit, "this_machine", lambda: MACHINE)
    shares = [OWNERS.raw[name]["share_permille"] for name in ("private_pool", "public_teams")]
    write_declaration(
        tmp_path / "declarations",
        run_key=OWNERS.raw["seeds"]["run_key"],
        teams={"real_permille": sum(shares)},
    )
    monkeypatch.setattr(start_permit, "PRODUCTION", tmp_path / "declarations")
    capsys.readouterr()
    out = top / "run.plateau"
    assert progress(run_dir, out, monkeypatch, "--allow-pruned") == EXIT_REFUSED
    assert not out.exists()
    permit = top / start_permit.NAME
    permit.write_text(
        json.dumps(start_permit.make(OWNERS.raw, teams, MACHINE, now=int(time.time())))
    )
    permit.chmod(0o600)
    assert progress(run_dir, out, monkeypatch, "--allow-pruned") == 0
    printed = capsys.readouterr()
    assert CANARY not in printed.out + printed.err
    assert json.loads(printed.out)["generations"][0]["matches"]
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    files = [path for path in out.rglob("*") if path.is_file()]
    assert files
    assert {stat.S_IMODE(path.stat().st_mode) for path in files} == {0o600}
    monkeypatch.setenv("CLAUDECODE", "1")
    assert progress(run_dir, out, monkeypatch, "--allow-pruned") == EXIT_REFUSED


def test_the_reports_do_not_lie_in_the_run_or_in_an_open_directory(tmp_path: Path) -> None:
    run_dir, wide = root(tmp_path, name="run"), root(tmp_path, 0o755, "wide")
    for out in (run_dir, run_dir / "progress"):
        with pytest.raises(ReportPlaceError):
            private_run.guarded_report(CONFIG, run_dir, out, lambda: pytest.fail("reached"))
    for out in (wide, wide / "a" / "b"):
        with pytest.raises(PrivateRootError):
            guarded_report(CONFIG, run_dir, out, lambda: pytest.fail("reached"))
