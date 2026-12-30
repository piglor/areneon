"""The Team Preview swap report: it sees a network that reads the opponent and one that does not, it
prints numbers only, and in an agent's session it reads nothing that is the owner's alone."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.inspector import checkpoint_health as health
from areneon_ml.inspector import preview_swap
from areneon_ml.inspector.checkpoint_health import HealthError
from areneon_ml.inspector.preview_swap import Swap, measure, swap_report
from areneon_ml.loop import layout
from areneon_ml.private.own_paths import OwnPathError, assert_own_path

from tests.ml.inspector.test_checkpoint_health import write_run

OWNER: dict[str, str] = {}
AGENT = {"CLAUDECODE": "1"}


@pytest.fixture(autouse=True)
def owners_session(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CLAUDECODE", "AI_AGENT"):
        monkeypatch.delenv(name, raising=False)


def scored(rows: list[list[float]], values: list[float]) -> health.Scored:
    logits = tuple(torch.tensor(row).log() for row in rows)
    return health.Scored(logits, torch.tensor(values), torch.zeros(len(rows), 1))


# -- the numbers ---------------------------------------------------------------------------------


def test_the_measure_is_moved_probability_new_first_choices_and_moved_value() -> None:
    before = scored([[0.6, 0.4], [0.9, 0.1]], [0.5, -0.5])
    after = scored([[0.4, 0.6], [0.8, 0.2]], [0.3, -0.5])
    found = measure(before, after)
    assert found.total_variation == pytest.approx(0.15)  # 0.2 and 0.1
    assert found.top_changed == 0.5
    assert found.value_moved == pytest.approx(0.1)
    assert measure(before, before) == Swap(0.0, 0.0, 0.0)


def test_the_report_agrees_with_the_health_check_on_the_same_decisions(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    found = swap_report(run, 1, seed=3, size=16)
    preview = next(r for r in health.check_run(run, 1, seed=3, size=16).roles if r.role != "battle")
    assert preview.opponent_swap is not None
    assert preview.own_swap is not None
    assert found["decisions"] == 16
    assert found["left_out"] == 0
    assert found["value_sd"] == pytest.approx(preview.value_sd)
    for name, other in (("opponent", preview.opponent_swap), ("own", preview.own_swap)):
        assert found[name]["total_variation"] == pytest.approx(other.total_variation)
        assert found[name]["total_variation"] > 0


def test_a_network_that_sees_no_difference_between_decisions_moves_by_nothing(
    tmp_path: Path,
) -> None:
    found = swap_report(write_run(tmp_path, collapsed=True), 1, size=16)
    assert found["opponent"]["total_variation"] < 1e-5
    assert found["opponent"]["top_changed"] == 0.0


def test_a_generation_without_its_decisions_is_asked_those_of_another(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    first, second = (layout.generation_dir(run, g) / "stream.jsonl" for g in (1, 2))
    second.parent.mkdir()
    first.rename(second)
    with pytest.raises(HealthError, match=r"stream\.jsonl cannot be read"):
        swap_report(run, 1)
    found = swap_report(run, 1, decisions_of=2, size=16)
    assert (found["generation"], found["decisions_of"]) == (1, 2)


def test_generation_zero_is_asked_the_decisions_of_generation_one(tmp_path: Path) -> None:
    assert swap_report(write_run(tmp_path, collapsed=False), 0, size=16)["decisions_of"] == 1


@pytest.mark.parametrize("wrong", [{"generation": -1}, {"generation": 1, "decisions_of": 0}])
def test_a_generation_that_cannot_be_is_refused(tmp_path: Path, wrong: dict[str, int]) -> None:
    with pytest.raises(HealthError, match="is a number from"):
        swap_report(write_run(tmp_path, collapsed=False), **wrong)


def test_a_population_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview_swap, "run_is_population", lambda _run: True)
    with pytest.raises(HealthError, match="population"):
        swap_report(write_run(tmp_path, collapsed=False), 1)


def test_decisions_that_all_have_the_same_teams_have_no_swap(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    stream.write_text(stream.read_text().splitlines()[0].join(("", "\n")) * 3)
    with pytest.raises(HealthError, match="no two decisions"):
        swap_report(run, 1)


# -- the command ---------------------------------------------------------------------------------


def words(run: Path, *more: str) -> list[str]:
    return ["--run-dir", str(run), "--generation", "1", *more]


def test_the_command_prints_numbers_and_no_team_no_checkpoint_and_no_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, collapsed=False)
    assert preview_swap.main(words(run, "--json")) == 0
    shown = json.loads(capsys.readouterr().out)

    def leaves(value: Any) -> list[Any]:
        return (
            [x for v in value.values() for x in leaves(v)] if isinstance(value, dict) else [value]
        )

    assert all(type(x) in (int, float) for x in leaves(shown))
    assert preview_swap.main(words(run)) == 0
    text = capsys.readouterr().out
    assert "opponent's six swapped" in text
    assert "own six swapped" in text
    assert str(tmp_path) not in text
    assert "Garchomp" not in text


def test_a_diverged_network_is_said_so_and_has_no_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, collapsed=False, damage="trunk")
    assert preview_swap.main(words(run, "--json")) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "not finite" in out.err


def test_a_refusal_says_why_and_an_unforeseen_error_only_its_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert preview_swap.main(words(tmp_path / "nothing")) == 2
    assert "cannot be read" in capsys.readouterr().err

    def fail(*_a: object, **_k: object) -> None:
        raise ValueError(f"Garchomp in {tmp_path}")

    monkeypatch.setattr(preview_swap, "swap_report", fail)
    assert preview_swap.main(words(tmp_path)) == 2
    assert capsys.readouterr().err == "error: the report cannot be made (ValueError)\n"


def test_a_damaged_checkpoint_is_refused_without_its_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, collapsed=False)
    record = layout.read_json(layout.generation_dir(run, 1) / "records" / "preview.json")
    (run / "checkpoints" / f"{record['checkpoint_id']}.safetensors").write_bytes(b"damaged")
    assert preview_swap.main(words(run)) == 2
    shown = capsys.readouterr().err
    assert "the preview checkpoint" in shown
    assert record["checkpoint_id"] not in shown


# -- what is the owner's alone -------------------------------------------------------------------


def test_an_agents_session_reads_no_run_below_private_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "private-data").mkdir()
    run = write_run(tmp_path / "private-data", collapsed=False)
    assert preview_swap.main(words(run)) == 0  # the owner's own session
    capsys.readouterr()
    monkeypatch.setenv("CLAUDECODE", "1")
    assert preview_swap.main(words(run)) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "--run-dir leads into private-data/" in out.err
    assert str(tmp_path) not in out.err


def test_an_agents_session_reads_no_network_that_learned_on_private_teams(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = write_run(tmp_path, collapsed=False)
    record = layout.generation_dir(run, 1) / "records" / "preview.json"
    layout.write_json(record, {**layout.read_json(record), "data_class": "private"})
    assert preview_swap.main(words(run)) == 0
    monkeypatch.setenv("AI_AGENT", "1")
    capsys.readouterr()
    assert preview_swap.main(words(run)) == 2
    assert "learned on private teams" in capsys.readouterr().err


def test_a_path_counts_by_how_it_is_written_and_by_where_it_leads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deep = tmp_path / "private-data" / "runs"
    deep.mkdir(parents=True)
    (tmp_path / "open").mkdir()
    (tmp_path / "link").symlink_to(deep)
    (tmp_path / "private-data" / "out").symlink_to(tmp_path / "open")
    monkeypatch.chdir(tmp_path)
    inside = [
        "private-data/runs/x",
        "link",
        "link/x",
        "link/../other",  # the system follows the link before the ..
        "private-data/out",  # written below it, leads elsewhere
        str(deep),
        "Private-Data/x",  # the same directory on a drive that ignores case
    ]
    for path in inside:
        with pytest.raises(OwnPathError, match=r"^--run-dir leads into private-data/"):
            assert_own_path("--run-dir", Path(path), AGENT)
        assert_own_path("--run-dir", Path(path), OWNER)
    for path in ("open", "open/x", "my-private-data-notes", "private-data/../open"):
        assert_own_path("--run-dir", Path(path), AGENT)


def test_a_link_that_leads_to_itself_is_refused(tmp_path: Path) -> None:
    os.symlink("loop", tmp_path / "loop")
    with pytest.raises(OwnPathError, match="cannot be followed"):
        assert_own_path("--run-dir", tmp_path / "loop" / "x", AGENT)
