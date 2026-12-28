"""The campaign's reading of a frozen pair (#1607).

By the progress evaluation's rules, read only, and under the loop's own policy id.
"""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from areneon_contracts.contracts import jcs
from areneon_ml.checkpoint.rebind import RebindError, old_versions, record_sha256
from areneon_ml.learner.config import read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop import pair_identity as module
from areneon_ml.loop.pair_identity import PairIdentityError, main, pair_identity
from areneon_ml.loop.records import policy_id
from areneon_ml.model import encoder as encoder_module
from areneon_ml.model.encoder import encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.regulation import ACTIVE_FORMAT

from tests.ml.private.test_private_root import root

RECORD_FILE = "encoder-rebind-6f3d19f02b0e-ed2e3d2e33d8.json"
FIXTURE = (
    Path(__file__).resolve().parents[3] / "fixtures" / "loop" / ACTIVE_FORMAT / "population-run"
)
# The approved rebind is the M-C lineage's: its old-cut pair and its current table are the frozen
# format's.
OLD_FORMAT_ID = "gen9championsvgc2026regmc"
OLD_FIXTURE = (
    Path(__file__).resolve().parents[3] / "fixtures" / "loop" / OLD_FORMAT_ID / "population-run"
)
OLD_ENGINE_DATA = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "showdown"
    / OLD_FORMAT_ID
    / "engine-data.json"
)
MEMBER_RECORDS = "generations/g000002/members/m0/records"


def _copy(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    return run


def _reseal(run: Path, *, run_config: bool = False) -> None:
    """Rewrite generation 2's manifest to match its files (a tamper the manifest cannot show)."""
    path = run / "generations" / "g000002"
    manifest = json.loads((path / layout.MANIFEST).read_text())
    if run_config:
        manifest["run_config_hash"] = read_run_config(
            json.loads((run / "run-config.json").read_text())
        ).hash
    manifest["files"] = layout.hash_tree(path)
    layout.write_json(path / layout.MANIFEST, manifest)


def _snapshot(run: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(run)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(run.rglob("*"))
    }


def test_names_the_fixture_pair_by_the_manifest_and_writes_nothing() -> None:
    before = _snapshot(FIXTURE)
    found = pair_identity(FIXTURE, 2, "m0")
    manifest = json.loads((FIXTURE / "generations/g000002" / layout.MANIFEST).read_text())
    assert found["checkpoints"] == manifest["members"]["m0"]["checkpoints"]
    assert found["member"] == "m0"
    assert found["generation"] == 2
    assert found["run_config_hash"] == manifest["run_config_hash"]
    assert found["policy_id"] == policy_id(
        found["checkpoints"]["preview"], found["checkpoints"]["battle"], "sample"
    )
    assert _snapshot(FIXTURE) == before


def test_the_command_prints_one_canonical_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--run-dir", str(FIXTURE), "--generation", "2", "--member", "m0"]) == 0
    line = capsys.readouterr().out
    assert line.endswith("\n")
    assert line.encode() == jcs(json.loads(line)) + b"\n"
    assert main(["--run-dir", str(FIXTURE), "--generation", "9", "--member", "m0"]) == 3


def test_refuses_a_file_that_differs_from_the_manifest(tmp_path: Path) -> None:
    run = _copy(tmp_path)
    record = run / MEMBER_RECORDS / "battle.json"
    record.write_text(record.read_text().replace('"synthetic"', '"private"'))
    with pytest.raises(PairIdentityError, match="differ from its manifest"):
        pair_identity(run, 2, "m0")


def test_refuses_a_private_record_even_when_the_manifest_is_resealed(tmp_path: Path) -> None:
    run = _copy(tmp_path)
    record = run / MEMBER_RECORDS / "battle.json"
    raw = json.loads(record.read_text())
    raw["data_class"] = "private"
    layout.write_json(record, raw)
    _reseal(run)
    with pytest.raises(PairIdentityError, match="synthetic, public-lineage runs only"):
        pair_identity(run, 2, "m0")


def test_refuses_a_record_that_names_another_checkpoint(tmp_path: Path) -> None:
    run = _copy(tmp_path)
    other = run / "generations/g000002/members/m1/records/battle.json"
    shutil.copy(other, run / MEMBER_RECORDS / "battle.json")
    _reseal(run)
    with pytest.raises(PairIdentityError, match="another checkpoint than the manifest"):
        pair_identity(run, 2, "m0")


def test_refuses_a_member_the_generation_does_not_have_and_a_missing_member_of_a_population(
    tmp_path: Path,
) -> None:
    with pytest.raises(PairIdentityError, match="no member m9"):
        pair_identity(FIXTURE, 2, "m9")
    with pytest.raises(PairIdentityError, match="a population: name the member"):
        pair_identity(FIXTURE, 2, None)


def test_refuses_a_generation_committed_under_another_run_config(tmp_path: Path) -> None:
    run = _copy(tmp_path)
    config = json.loads((run / "run-config.json").read_text())
    config["lineage_id"] = "public-someone-else"
    layout.write_json(run / "run-config.json", config)
    with pytest.raises(PairIdentityError, match="another run config"):
        pair_identity(run, 2, "m0")


def _with_config(run: Path, edit: dict[str, object]) -> None:
    config = json.loads((run / "run-config.json").read_text())
    for dotted, value in edit.items():
        node = config
        *path, last = dotted.split(".")
        for key in path:
            node = node.setdefault(key, {})
        node[last] = value
    layout.write_json(run / "run-config.json", config)
    _reseal(run, run_config=True)


def test_the_policy_id_is_the_loops_for_a_tempered_config_and_for_a_features_config(
    tmp_path: Path,
) -> None:
    tempered = _copy(tmp_path / "t")
    _with_config(tempered, {"generation.play": {"temperature_ppm": 700000}})
    found = pair_identity(tempered, 2, "m0")
    pair = found["checkpoints"]
    assert found["play"] == {"temperature_ppm": 700000}
    assert found["policy_id"] == policy_id(
        pair["preview"], pair["battle"], "sample", temperature_ppm=700000
    )
    assert (
        found["policy_id"]
        == "policy:067a4fced0e30d3af56d4fd5b24cc5fe429a9e0c8ff98bc27a15e8a606a8b14e"
    )  # the TS policyId pins the same

    featured = _copy(tmp_path / "f")
    _with_config(
        featured,
        {
            "model.encoder.options": {
                "candidate_features": {
                    "feature_set": "probe-damage/1",
                    "feature_set_hash": "a" * 64,
                }
            }
        },
    )
    found = pair_identity(featured, 2, "m0")
    assert found["features_hash"] == "a" * 64
    assert found["policy_id"] == policy_id(
        pair["preview"], pair["battle"], "sample", features="a" * 64
    )
    assert (
        found["policy_id"]
        == "policy:7c6619381b8ae1b0dffa3ea314e236f7759e73b4ec261072cd9e5f9e31d1728d"
    )


def test_a_pair_that_reads_an_opponent_sheet_says_which_and_another_pair_has_no_such_key(
    tmp_path: Path,
) -> None:
    run = _copy(tmp_path)
    _with_config(
        run,
        {
            "model.encoder.options": {
                "opponent_sheet": {"feature_set": "opponent-sheet/1", "feature_set_hash": "b" * 64}
            }
        },
    )
    found = pair_identity(run, 2, "m0")
    plain = pair_identity(FIXTURE, 2, "m0")
    assert found.pop("sheet_hash") == "b" * 64
    assert "sheet_hash" not in plain
    assert {**found, "run_config_hash": ""} == {**plain, "run_config_hash": ""}


def test_runs_as_a_module_and_writes_nothing(tmp_path: Path) -> None:
    before = _snapshot(FIXTURE)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "areneon_ml.loop.pair_identity",
            "--run-dir",
            str(FIXTURE),
            "--generation",
            "2",
            "--member",
            "m0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["generation"] == 2
    assert _snapshot(FIXTURE) == before


def test_a_pair_of_an_older_encoder_format_is_refused_with_its_reason() -> None:
    """The Regulation M-C lineage was written under encoder format 1: this checkout, which has
    format 4, names the format and the code that reads it instead of a generic mismatch."""
    with pytest.raises(
        PairIdentityError, match=r"written under encoder format 1, this checkout's is 5"
    ):
        pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)


def test_states_the_current_encoder_version_for_a_rebound_pair_and_refuses_any_other(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The rebind mechanism, run under the encoder format the committed record was made under
    (the checkout's own is newer, so the record itself rebinds nothing here).

    A checkpoint of the old cut is played at this one through an approved rebind: the worker
    states the current version, and a version no approved record rebinds is refused (#1636)."""
    monkeypatch.setattr(encoder_module, "ENCODER_FORMAT", 1)
    stored = pair_identity(OLD_FIXTURE, 2, "m0")["encoder_version"]
    game = GameData.from_table(json.loads(OLD_ENGINE_DATA.read_text(encoding="utf-8")))
    config = read_run_config(layout.read_json(OLD_FIXTURE / "run-config.json"))
    current = encoder_version(game, config.model.encoder)
    assert stored != current
    # The committed encoder rebind carries the owner's approval (journal 24261), but it is a
    # historical cut now: the code runs another facts format, so it rebinds nothing.
    with pytest.raises(PairIdentityError, match="historical cut"):
        pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)
    # Checked against the facts format it names, it rebinds.
    named = functools.partial(old_versions, facts_format="history-facts/3")
    monkeypatch.setattr(module, "old_versions", named)
    assert pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)["encoder_version"] == current
    committed = json.loads(
        (Path(__file__).resolve().parents[3] / "config/identity" / RECORD_FILE).read_text()
    )
    # The same record without its approval rebinds nothing.
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / RECORD_FILE).write_text(
        json.dumps({k: v for k, v in committed.items() if k != "approval"})
    )
    with pytest.raises(PairIdentityError, match=r"rebind does not hold: .*carries no approval"):
        pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA, bare)
    # Through a directory that holds the record with a test approval, the fixture pair is rebound.
    records = tmp_path / "records"
    records.mkdir()
    del committed["approval"]
    committed["approval"] = {"journal": 1, "record_sha256": record_sha256(committed)}
    (records / RECORD_FILE).write_text(json.dumps(committed))
    found = pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA, records)
    assert found["encoder_version"] == current
    assert found["checkpoints"] == pair_identity(OLD_FIXTURE, 2, "m0")["checkpoints"]
    monkeypatch.setattr(module, "old_versions", lambda *_a, **_k: set())
    with pytest.raises(PairIdentityError, match="neither this cut's nor a rebound one"):
        pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)
    monkeypatch.setattr(module, "old_versions", lambda *_a, **_k: {stored})
    assert pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)["encoder_version"] == current

    def broken(*_a: object, **_k: object) -> set[str]:
        raise RebindError("unapproved")

    monkeypatch.setattr(module, "old_versions", broken)
    with pytest.raises(PairIdentityError, match="rebind does not hold: unapproved"):
        pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)
    # The same version as the current one needs no record.
    monkeypatch.setattr(module, "encoder_version", lambda *_a, **_k: stored)
    assert pair_identity(OLD_FIXTURE, 2, "m0", OLD_ENGINE_DATA)["encoder_version"] == stored


def test_a_pair_that_learned_on_real_teams_is_named_only_when_asked_for_and_to_no_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _copy(tmp_path)
    for role in ("battle", "preview"):
        record = run / MEMBER_RECORDS / f"{role}.json"
        layout.write_json(record, json.loads(record.read_text()) | {"data_class": "private"})
    _reseal(run)
    private = root(tmp_path, name="runs") / "run"
    asked = ["--run-dir", str(private), "--generation", "2", "--member", "m0"]
    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.delenv("AI_AGENT", raising=False)
    open_place = [*asked[:1], str(run), *asked[2:], "--allow-private"]
    assert main(open_place) == 3
    assert "the private output root" in capsys.readouterr().err
    run.chmod(0o700)
    run.rename(private)
    assert main(asked) == 3
    assert main([*asked, "--allow-private"]) == 0
    assert json.loads(capsys.readouterr().out)["data_class"] == "private"
    monkeypatch.setenv("CLAUDECODE", "1")
    capsys.readouterr()
    assert main([*asked, "--allow-private"]) == 3
    assert capsys.readouterr().out == ""
