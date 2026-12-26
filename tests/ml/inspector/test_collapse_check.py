"""The collapse check made by hand: its output is held to the run, the generation and the rule."""

from __future__ import annotations

import copy
import json
import shlex
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.checkpoint.rebind import REPO
from areneon_ml.inspector import collapse_check as cc
from areneon_ml.inspector.checkpoint_health import Alarm, HealthError, Report, RoleReport
from areneon_ml.inspector.checkpoint_health import Thresholds as Limits
from areneon_ml.loop import layout

from tests.ml.inspector.test_checkpoint_health import write_run

KEY = "sheet-experiment-control-a"
RULE: dict[str, Any] = {
    "alarms_in_a_row": 2,
    "last_generation": 4,
    "thresholds": asdict(Limits()),
}


def committed(tmp: Path, generations: int = 4) -> Path:
    """A run whose generations name checkpoints of their own."""
    run = tmp / "run"
    (run / "checkpoints").mkdir(parents=True)
    layout.write_json(run / layout.CONFIG, {"seeds": {"run_key": KEY}})
    for g in range(1, generations + 1):
        found = {}
        for role in ("battle", "preview"):
            made = tmp / "made"
            made.write_bytes(f"{role} {g}".encode())
            found[role] = layout.sha256_file(made)
            made.rename(run / "checkpoints" / f"{found[role]}.safetensors")
        layout.write_json(
            layout.generation_dir(run, g) / layout.MANIFEST, {"generation": g, "checkpoints": found}
        )
    return run


def checker(alarms: dict[int, tuple[str, str]], seen: list[int] | None = None) -> Any:
    def check(run: Path, generation: int) -> Report:
        if seen is not None:
            seen.append(generation)
        roles = []
        for role in ("battle", "preview"):
            has = alarms.get(generation, ("", ""))
            found = (Alarm(role, has[1], "low"),) if has[0] == role else ()
            roles.append(RoleReport(role, 2, 0.1, None, 0.1, None, None, found))
        return Report(generation, 0, False, tuple(roles))

    return check


def output(run: Path, generation: int, alarms: dict[int, tuple[str, str]] | None = None) -> Any:
    made = cc.make(run, generation, 2, checker(alarms or {}))
    return json.loads(json.dumps(made))


def test_a_clean_check_is_no_problem(tmp_path: Path) -> None:
    run = committed(tmp_path)
    assert cc.problem(output(run, 3), run, 3, RULE) is None


def test_an_alarm_is_looked_back_from_and_one_alone_is_no_problem(tmp_path: Path) -> None:
    run, seen = committed(tmp_path), list[int]()
    cc.make(run, 3, 2, checker({}, seen))
    assert seen == [3]
    made = cc.make(run, 3, 2, checker({3: ("preview", "value_sd")}, seen))
    assert seen == [3, 3, 2]
    assert [row["generation"] for row in made["generations"]] == [2, 3]
    assert cc.problem(made, run, 3, RULE) is None


@pytest.mark.parametrize(
    ("generation", "alarms", "why"),
    [
        (3, {2: ("preview", "state_spread"), 3: ("preview", "value_sd")}, "in a row up to"),
        (3, {2: ("battle", "state_spread"), 3: ("battle", "value_sd")}, "in a row up to"),
        (4, {4: ("battle", "value_sd")}, "at the last generation 4"),
        (3, {3: ("battle", "non_finite")}, "not finite"),
    ],
)
def test_an_alarm_the_rule_counts_is_refused(
    tmp_path: Path, generation: int, alarms: dict[int, tuple[str, str]], why: str
) -> None:
    run = committed(tmp_path)
    assert why in str(cc.problem(output(run, generation, alarms), run, generation, RULE))


def test_an_output_of_something_else_is_refused(tmp_path: Path) -> None:
    run = committed(tmp_path)
    good = output(run, 3, {3: ("preview", "value_sd")})

    def said(edit: Any, generation: int = 3) -> str:
        changed = copy.deepcopy(good)
        edit(changed)
        return str(cc.problem(changed, run, generation, RULE))

    def other_checkpoint(made: Any) -> None:
        made["generations"][-1]["checkpoints"]["battle"] = "0" * 64

    assert "another checkpoint than generation 3's" in said(other_checkpoint)
    assert "of another run" in said(lambda made: made.update(run_key="other"))
    assert "other thresholds" in said(lambda made: made["thresholds"].update(value_sd_floor=0.0))
    assert "does not end at generation 2" in said(lambda made: None, 2)
    assert "does not look at generation 2" in said(lambda made: made["generations"].pop(0))
    assert "both networks" in said(
        lambda made: made["generations"][-1]["report"]["roles"].pop("battle")
    )
    assert "of another generation" in said(
        lambda made: made["generations"][-1]["report"].update(generation=1)
    )
    not_one: tuple[Any, ...] = (None, {}, [], {"format": cc.FORMAT}, good | {"generations": []})
    for broken in not_one:
        assert cc.problem(broken, run, 3, RULE) is not None


def test_the_command_checks_the_real_networks_and_writes_what_they_were(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, collapsed=True)
    (run / layout.CONFIG).unlink()
    layout.write_json(run / layout.CONFIG, {"seeds": {"run_key": KEY}})
    folder = layout.generation_dir(run, 1)
    ids = {
        role: layout.read_json(folder / "records" / f"{role}.json")["checkpoint_id"]
        for role in ("battle", "preview")
    }
    layout.write_json(folder / layout.MANIFEST, {"generation": 1, "checkpoints": ids})
    words = ["--run-dir", str(run), "--generation", "1", "--alarms-in-a-row", "2"]
    assert cc.main(words) == 0
    assert "ALARM preview" in capsys.readouterr().out
    made = json.loads(cc.output_file(run, 1).read_text())
    assert made["generations"][0]["checkpoints"] == ids
    assert cc.problem(made, run, 1, RULE) is None  # one alarm, at generation 1 only
    (folder / "stream.jsonl").unlink()
    cc.output_file(run, 1).unlink()
    assert cc.main(words) == 2
    assert "cannot be read" in capsys.readouterr().err
    assert not cc.output_file(run, 1).exists()


def test_the_command_that_is_printed_runs_in_any_shell(tmp_path: Path) -> None:
    folder, words = cc.command(tmp_path / "a run", 7).split(" && ")
    assert shlex.split(folder) == ["cd", str(REPO)]
    python, _, module, *rest = shlex.split(words)
    assert (python, module) == (".venv/bin/python", cc.__name__)
    assert rest == ["--run-dir", str(tmp_path / "a run"), "--generation", "7"]


def test_a_checkpoint_that_is_not_what_its_name_says_is_not_checked(tmp_path: Path) -> None:
    run = committed(tmp_path)
    for path in (run / "checkpoints").iterdir():
        path.write_bytes(b"other")
    with pytest.raises(HealthError, match="is not the one its manifest names"):
        output(run, 3)
