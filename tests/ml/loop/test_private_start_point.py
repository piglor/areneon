"""A run on the owner's teams that starts from a stored round of another one (``start_from``).

Stand-ins only: made-up games of made-up teams below a temporary ``private-data``.
"""

from __future__ import annotations

import copy
import json
import shutil
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from areneon_contracts.contracts import jcs, sha256_hex
from areneon_ml.checkpoint.provenance import ProvenanceError
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout, start_point_import
from areneon_ml.loop.__main__ import EXIT_REFUSED, main
from areneon_ml.loop.driver import ConfigRefusedError, LoopError, provenance_graph
from areneon_ml.loop.play import PlayRequest
from areneon_ml.loop.start_point import StartPointError, check_settings, folder
from areneon_ml.loop.start_point_import import describe, import_start_point, write_block
from areneon_ml.loop.training_teams import RECORD, file_path
from areneon_ml.model.network import ROLES
from areneon_ml.private import start_permit
from areneon_ml.private.owner_session import OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import ERROR_FILE, PrivateRunError

from tests.ml.learner.support import edited_config, tiny_config
from tests.ml.loop.support import FakePlayer, make_loop, manifests, reseal
from tests.ml.private.test_owner_session import session
from tests.ml.private.test_private_root import root

ROUND = 2
OWNER = session()
AGENT = session(env={"CLAUDECODE": "1"})
#: No terminal, as on a rented machine: the place of a start permit.
MACHINE = session(flags=(False, False, False))
Edit = Callable[[dict[str, Any]], None]


def owners(raw: dict[str, Any]) -> None:
    raw["lineage_id"] = "private-main"
    raw["team_dataset"] = {"path": "d", "dataset_hash": "5" * 64}
    raw["private_pool"] = {
        "data_class": "private",
        "snapshot_hash": "7" * 64,
        "pool_commitment": "8" * 64,
        "share_permille": 60,
    }
    raw["public_teams"] = {"path": "t", "snapshot_hash": "6" * 64, "share_permille": 240}


class PrivatePlayer(FakePlayer):
    """The stand-in games, stored as a run on the owner's teams stores them."""

    def play(self, request: PlayRequest) -> None:
        super().play(request)
        out = request.out_dir
        lines = []
        for line in (out / "stream.jsonl").read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            raw["observation"]["data_class"] = "private"
            lines.append(jcs(raw).decode("utf-8") + "\n")
        stream = "".join(lines)
        (out / "stream.jsonl").write_text(stream, encoding="utf-8")
        made = layout.read_json(out / "training-set.json") | {
            "data_class": "private",
            "stream_sha256": sha256_hex(stream.encode("utf-8")),
        }
        layout.write_json(out / "training-set.json", made)
        summary = layout.read_json(out / "generation.json")
        layout.write_json(
            out / "generation.json", summary | {"training_set_hash": sha256_hex(jcs(made))}
        )


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The owner's earlier run of three rounds."""
    run_dir = root(tmp_path_factory.mktemp("home"), name="earlier")
    config = edited_config(owners)
    make_loop(run_dir, config, PrivatePlayer(config=config)).run(3)
    return run_dir


@pytest.fixture
def earlier(stored: Path, tmp_path: Path) -> Path:
    run_dir = root(tmp_path, name="earlier")
    shutil.copytree(stored, run_dir, dirs_exist_ok=True)
    run_dir.chmod(0o700)
    return run_dir


def new_run(earlier: Path, name: str = "branch") -> Path:
    run_dir = earlier.parent / name
    run_dir.mkdir(mode=0o700)
    return run_dir


def branch(earlier: Path, *edits: Edit) -> RunConfig:
    raw = copy.deepcopy(json.loads((earlier / layout.CONFIG).read_text()))
    raw["seeds"]["run_key"] = "branch-a"
    raw["start_from"] = describe(earlier, ROUND, "carried", session=OWNER)
    for edit in edits:
        edit(raw)
    return read_run_config(raw)


def minibatch(raw: dict[str, Any]) -> None:
    raw["ppo"]["minibatch_size"] *= 2


def public(raw: dict[str, Any]) -> None:
    raw["lineage_id"] = "public-main"
    for name in ("private_pool", "public_teams"):
        del raw[name]


def test_the_branch_starts_from_the_round_and_is_private_as_a_whole(earlier: Path) -> None:
    before = manifests(earlier)
    files = {path: path.stat().st_mtime_ns for path in earlier.rglob("*")}
    config, run_dir = branch(earlier, minibatch), new_run(earlier)
    import_start_point(earlier, run_dir, config, session=OWNER)
    player = PrivatePlayer(config=config)
    make_loop(run_dir, config, player).run(1)
    pair = layout.read_json(layout.generation_dir(earlier, ROUND) / layout.MANIFEST)["checkpoints"]
    assert {"preview": player.requests[0].preview, "battle": player.requests[0].battle} == pair
    for generation in (0, 1):
        for role in ROLES:
            path = layout.generation_dir(run_dir, generation) / "records" / f"{role}.json"
            assert layout.read_json(path)["data_class"] == "private"
    newest = layout.read_json(layout.generation_dir(run_dir, 1) / layout.MANIFEST)["checkpoints"]
    ancestry = provenance_graph(run_dir).ancestry([*newest.values()])
    assert set(pair.values()) < set(ancestry.checkpoints)
    # The earlier run is only read: no file of it is new, gone or written again.
    assert manifests(earlier) == before
    assert {path: path.stat().st_mtime_ns for path in earlier.rglob("*")} == files


def test_the_copy_is_for_the_owner_only_and_a_rerun_changes_nothing(earlier: Path) -> None:
    config, run_dir = branch(earlier), new_run(earlier)
    for _ in range(2):
        assert import_start_point(earlier, run_dir, config, session=OWNER) == config.start_from
    copied = [path for path in folder(run_dir).rglob("*") if path.is_file()]
    assert copied
    for path in copied:
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0
        # The runner leaves hidden files and links behind.
        assert not path.is_symlink()
        assert not path.name.startswith(".")


@pytest.mark.parametrize("who", [AGENT, MACHINE])
def test_only_the_owners_terminal_reads_the_round_and_a_permit_does_not_count(
    earlier: Path, monkeypatch: pytest.MonkeyPatch, who: Any
) -> None:
    config, run_dir = branch(earlier), new_run(earlier)
    monkeypatch.setattr(start_permit, "check", lambda *_, **__: None)  # a permit for everything
    monkeypatch.setattr(start_point_import, "_collect", lambda *_: pytest.fail("opened"))
    with pytest.raises(OwnerSessionError):
        describe(earlier, ROUND, "carried", session=who)
    with pytest.raises(OwnerSessionError):
        import_start_point(earlier, run_dir, config, session=who)
    assert not folder(run_dir).exists()


def test_the_commands_refuse_an_agents_session(
    earlier: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, run_dir = branch(earlier), new_run(earlier)
    path = tmp_path / "config.json"
    path.write_bytes(jcs(config.raw))
    monkeypatch.setenv("CLAUDECODE", "1")
    where = ["--earlier-run-dir", str(earlier)]
    assert main(["start-point", *where, "--generation", str(ROUND)]) == EXIT_REFUSED
    copied = ["import-start-point", *where, "--run-dir", str(run_dir), "--config", str(path)]
    assert main(copied) == EXIT_REFUSED
    shown = capsys.readouterr()
    assert shown.out == ""
    assert shown.err.count("agent session") == 2
    assert not folder(run_dir).exists()


def test_both_runs_lie_below_private_data(earlier: Path, tmp_path: Path) -> None:
    config = branch(earlier)
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    with pytest.raises(PrivateRootError):
        import_start_point(earlier, outside, config, session=OWNER)
    assert not folder(outside).exists()
    shutil.copytree(earlier, tmp_path / "copy")
    (tmp_path / "copy").chmod(0o700)
    with pytest.raises(PrivateRootError):
        describe(tmp_path / "copy", ROUND, "carried", session=OWNER)
    with pytest.raises(PrivateRootError):
        import_start_point(tmp_path / "copy", new_run(earlier), config, session=OWNER)


def test_no_public_run_starts_from_the_owners(earlier: Path, monkeypatch: Any) -> None:
    config, run_dir = branch(earlier, public), new_run(earlier)
    assert config.data_class == "synthetic"
    with monkeypatch.context() as patch:
        patch.setattr(start_point_import, "_collect", lambda *_: pytest.fail("opened"))
        with pytest.raises(StartPointError, match="only a run on the owner's own teams"):
            import_start_point(earlier, run_dir, config, session=OWNER)
    with pytest.raises(StartPointError, match="only a run on the owner's own teams"):
        check_settings(edited_config(owners), config)
    # Not by a copy made for a private run either.
    import_start_point(earlier, run_dir, branch(earlier), session=OWNER)
    with pytest.raises(ConfigRefusedError, match="only a run on the owner's own teams"):
        make_loop(run_dir, config, FakePlayer(config=config)).run(1)


def test_a_run_with_public_real_teams_alone_is_no_start(earlier: Path) -> None:
    def no_owner(raw: dict[str, Any]) -> None:
        del raw["private_pool"]

    def public_teams_only(raw: dict[str, Any]) -> None:
        owners(raw)
        no_owner(raw)

    before = edited_config(public_teams_only)
    assert before.data_class == "private"
    for new in (branch(earlier), branch(earlier, no_owner)):
        with pytest.raises(StartPointError, match="only a run on the owner's own teams"):
            check_settings(before, new)


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("private_pool", "snapshot_hash", "9" * 64),
        ("private_pool", "pool_commitment", "9" * 64),
        ("private_pool", "share_permille", 61),
        ("public_teams", "snapshot_hash", "9" * 64),
        ("public_teams", "share_permille", 239),
    ],
)
def test_the_branch_plays_the_same_teams_so_the_same_ones_stay_held_out(
    earlier: Path, name: str, field: str, value: object
) -> None:
    config = branch(earlier, lambda raw: raw[name].update({field: value}))
    with pytest.raises(StartPointError, match=rf"{name}\.{field}: differs"):
        check_settings(edited_config(owners), config)
    run_dir = new_run(earlier)
    with pytest.raises(PrivateRunError):
        import_start_point(earlier, run_dir, config, session=OWNER)
    assert not folder(run_dir).exists()
    assert field in (run_dir / ERROR_FILE).read_text()


def test_a_run_on_generated_teams_is_no_start_of_the_owners(tmp_path: Path) -> None:
    def start(raw: dict[str, Any]) -> None:
        owners(raw)
        raw["seeds"]["run_key"] = "branch-a"

    with pytest.raises(StartPointError, match="private_pool"):
        check_settings(tiny_config(), edited_config(start))


def test_the_words_of_an_error_stay_below_private_data(
    earlier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise ValueError("Secretnickname @ Choice Scarf")

    files = sorted(earlier.rglob("*"))
    monkeypatch.setattr(start_point_import, "_collect", fail)
    with pytest.raises(PrivateRunError) as caught:
        describe(earlier, ROUND, "carried", session=OWNER)
    assert "Secretnickname" not in str(caught.value)
    kept = earlier.parent / "tmp" / ERROR_FILE
    assert "Secretnickname" in kept.read_text()
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert sorted(earlier.rglob("*")) == files


def test_a_public_record_below_the_owners_run_is_refused(earlier: Path) -> None:
    config, run_dir = branch(earlier), new_run(earlier)
    import_start_point(earlier, run_dir, config, session=OWNER)
    make_loop(run_dir, config, PrivatePlayer(config=config)).run(1)
    path = layout.generation_dir(run_dir, 1) / "records" / "battle.json"
    layout.write_json(path, layout.read_json(path) | {"data_class": "synthetic"})
    with pytest.raises((ProvenanceError, layout.RunDirError)):
        provenance_graph(run_dir)


# -- what a review found -------------------------------------------------------------------------


def test_the_block_goes_to_a_private_file_and_a_redirected_command_is_refused(
    earlier: Path, tmp_path: Path
) -> None:
    earlier.parent.chmod(0o700)
    out = earlier.parent / "start.json"
    asked = (earlier, ROUND, "carried")
    # What a shell's ">" makes of the owner's terminal.
    with pytest.raises(OwnerSessionError):
        write_block(*asked, out, session=session(flags=(True, False, True)))
    assert not out.exists()
    assert write_block(*asked, out, session=OWNER) == {"written": str(out)}
    assert json.loads(out.read_text()) == {"start_from": describe(*asked, session=OWNER)}
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    for place in (out, tmp_path / "start.json"):  # never over a file, never outside
        with pytest.raises(PrivateRootError):
            write_block(*asked, place, session=OWNER)
    assert not (tmp_path / "start.json").exists()


def test_the_command_writes_the_block_of_a_run_on_generated_teams(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_loop(tmp_path / "run").run(1)
    out = tmp_path / "start.json"
    asked = ["start-point", "--earlier-run-dir", str(tmp_path / "run"), "--generation", "1"]
    assert main([*asked, "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"written": str(out)}
    assert json.loads(out.read_text()) == {"start_from": describe(tmp_path / "run", 1, "carried")}
    assert main([*asked, "--out", str(out)]) == EXIT_REFUSED


@pytest.mark.parametrize("inside", ["", "branch"])
def test_nothing_goes_into_the_earlier_runs_directory(earlier: Path, inside: str) -> None:
    config = branch(earlier)
    target = earlier / inside
    target.mkdir(mode=0o700, exist_ok=True)
    files = sorted(earlier.rglob("*"))
    with pytest.raises(StartPointError, match="only read"):
        import_start_point(earlier, target, config, session=OWNER)
    assert sorted(earlier.rglob("*")) == files


def test_a_link_to_the_owners_config_is_not_followed_without_them(
    earlier: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    (outside / layout.CONFIG).symlink_to(earlier / layout.CONFIG)
    with pytest.raises(OwnerSessionError):
        describe(outside, ROUND, "carried", session=AGENT)
    with pytest.raises(PrivateRootError):
        describe(outside, ROUND, "carried", session=OWNER)


def test_the_new_run_plays_with_the_earlier_runs_training_teams_file_only(earlier: Path) -> None:
    """Another file of the same name could hold teams that the earlier one had left out."""
    path = file_path(edited_config(owners), earlier)
    assert path is not None
    path.parent.mkdir(mode=0o700)
    path.write_text("stand-in")
    record = {"sha256": layout.sha256_file(path)}
    # As the driver writes it for a round played with the file.
    layout.write_json(layout.generation_dir(earlier, ROUND) / RECORD, record)
    reseal(earlier, ROUND)
    config, run_dir = branch(earlier), new_run(earlier)
    import_start_point(earlier, run_dir, config, session=OWNER)

    def run(generations: int) -> None:
        make_loop(run_dir, config, PrivatePlayer(config=config)).run(generations)

    run(0)
    assert layout.read_json(layout.generation_dir(run_dir, 0) / RECORD) == record
    path.write_text("another")
    with pytest.raises(LoopError, match="not the one this run has played with"):
        run(1)
    path.unlink()
    with pytest.raises(LoopError, match="is not there"):
        run(1)
    path.write_text("stand-in")
    run(1)
    assert layout.read_json(layout.generation_dir(run_dir, 1) / RECORD) == record


def test_a_damaged_record_of_the_training_teams_is_refused(earlier: Path) -> None:
    config, run_dir = branch(earlier), new_run(earlier)
    import_start_point(earlier, run_dir, config, session=OWNER)
    layout.write_json(folder(run_dir) / RECORD, {"sha256": 1})
    with pytest.raises(ConfigRefusedError, match="does not name one file"):
        make_loop(run_dir, config, PrivatePlayer(config=config)).run(0)
