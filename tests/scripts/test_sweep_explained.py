from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import sweep_explained as sx

EXPLAINED = (
    "facts s000587/p1/turn 10: opponent:b Baxcalibur hurt_this_turn: fact true engine false "
    "[explained: endure-at-one-hp]"
)
UNEXPLAINED = "facts s000001/p1/turn 2: own:a Kecleon times_attacked: fact 1 engine 2"


def test_the_committed_classes_each_have_a_reason_and_match_their_own_tag() -> None:
    classes = sx.load_classes(sx.DEFAULT_CLASSES)
    assert {name for name, _ in classes} >= {"endure-at-one-hp", "cud-chew-last-item"}
    assert len(classes) == len({name for name, _ in classes})
    counts, unexplained = sx.classify([EXPLAINED, UNEXPLAINED], classes)
    assert counts == {"endure-at-one-hp": 1}
    assert unexplained == [UNEXPLAINED]
    # a class the readers have fixed is gone: its old tag explains nothing, a return fails
    fixed = ("guard-up-mid-turn", "sleep-usable-move-after-cant", "gravity-ends-magnet-rise")
    assert not {name for name, _ in classes} & set(fixed)
    reducer = (
        'reducer sweep/s1/2/p1: {"base":{"column":"own_side_3"}} [explained: guard-up-mid-turn]'
    )
    assert sx.classify([reducer], classes)[1] == [reducer]


def _with_ceiling(tmp_path: Path) -> Path:
    """The endure class with a fixed ceiling in place of its pooled numbers."""
    document = json.loads(sx.DEFAULT_CLASSES.read_text(encoding="utf-8"))
    entry = next(c for c in document["classes"] if c["id"] == "endure-at-one-hp")
    entry.pop("pooled_battles"), entry.pop("pooled_count")
    entry["max_battles_per_1000"] = 2
    path = tmp_path / "ceiling.json"
    path.write_text(json.dumps({"classes": [entry]}))
    return path


def test_a_class_without_a_reason_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "classes.json"
    path.write_text(json.dumps({"classes": [{"id": "x", "pattern": "x", "reason": " "}]}))
    with pytest.raises(ValueError, match="no reason"):
        sx.load_classes(path)
    path.write_text(json.dumps({"classes": [{"id": "x", "pattern": "x", "reason": "r"}]}))
    with pytest.raises(ValueError, match="no ceiling"):
        sx.load_classes(path)
    # pooled numbers replace the ceiling: a class with both is refused
    both = {"id": "x", "pattern": "x", "reason": "r", "max_battles_per_1000": 2}
    path.write_text(json.dumps({"classes": [{**both, "pooled_battles": 10, "pooled_count": 0}]}))
    with pytest.raises(ValueError, match="pooled numbers and a ceiling"):
        sx.load_classes(path)


def test_a_class_over_its_ceiling_fails_even_when_every_line_is_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    many = tmp_path / "many.txt"
    # 7 battles over 3,000 battles against a ceiling of 2 per 1,000 (6): one battle counts once
    many.write_text(
        "".join(EXPLAINED.replace("s000587", f"s00058{n}") + "\n" for n in range(7))
        + (EXPLAINED + "\n") * 5
    )
    classes = str(_with_ceiling(tmp_path))
    assert sx.main(["--battles", "3000", "--first", "50000", str(many), classes]) == 1
    assert "over its ceiling: endure-at-one-hp" in capsys.readouterr().out
    assert sx.main(["--battles", "4000", "--first", "50000", str(many), classes]) == 0
    # the same battle many times is one battle
    once = tmp_path / "once.txt"
    once.write_text((EXPLAINED + "\n") * 20)
    assert sx.main(["--battles", "3000", "--first", "50000", str(once), classes]) == 0


def test_main_fails_on_an_unexplained_line_and_passes_on_an_explained_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good.txt"
    good.write_text(EXPLAINED + "\n\n")
    assert sx.main(["--battles", "3000", "--first", "50000", str(good)]) == 0
    assert "explained endure-at-one-hp: 1" in capsys.readouterr().out
    bad = tmp_path / "bad.txt"
    bad.write_text(EXPLAINED + "\n" + UNEXPLAINED + "\n")
    assert sx.main(["--battles", "3000", "--first", "50000", str(bad)]) == 1
    out = capsys.readouterr().out
    assert "unexplained: 1" in out
    assert UNEXPLAINED in out


def test_the_lines_of_one_battle_count_as_one_battle() -> None:
    classes = sx.load_classes(sx.DEFAULT_CLASSES)
    line = (
        "facts s016521/p1/turn {n}: own:a Oranguru last_move: fact null engine magicroom"
        " [explained: unknown-still-then-fail]"
    )
    cluster = [line.format(n=n) for n in range(1, 5)]
    other = (
        "facts s000042/p2/turn 3: own:a Maushold hurt_this_turn: fact true engine false"
        " [explained: endure-at-one-hp]"
    )
    counts, unexplained = sx.classify([*cluster, other, other], classes)
    assert unexplained == []
    assert counts["unknown-still-then-fail"] == 1  # four lines, one battle
    assert counts["endure-at-one-hp"] == 1
