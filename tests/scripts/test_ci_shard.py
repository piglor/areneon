from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import ci_shard


def _tree(root: Path, sizes: dict[str, int]) -> None:
    for name, size in sizes.items():
        path = root / "tests" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x" * size)


@pytest.mark.parametrize("count", [1, 2, 3, 7])
def test_real_tree_is_a_partition(count: int) -> None:
    assert ci_shard.check(count, None) == []
    every = ci_shard.collect_files()
    assert every
    flat = [f for shard in ci_shard.shards(count) for f in shard if "::" not in f]
    assert sorted(flat) == every
    assert len(flat) == len(set(flat))


def test_every_test_file_pytest_would_collect_is_listed() -> None:
    root = ci_shard.ROOT / "tests"
    on_disk = {
        p.relative_to(ci_shard.ROOT).as_posix()
        for p in root.rglob("*.py")
        if (p.name.startswith("test_") or p.name.endswith("_test.py"))
    }
    assert on_disk == set(ci_shard.collect_files())


def _weights(files: dict[str, int], items: dict[str, int]) -> dict[str, dict[str, int]]:
    return {"files": files, "items": items}


def test_split_is_deterministic_and_balanced(tmp_path: Path) -> None:
    _tree(tmp_path, {"a/test_a.py": 1, "a/test_b.py": 1, "test_c.py": 1, "test_d.py": 1})
    weights = _weights(
        {"tests/a/test_a.py": 100, "tests/a/test_b.py": 90, "tests/test_c.py": 50}, {}
    )
    first = ci_shard.shards(2, tmp_path, weights)
    assert first == ci_shard.shards(2, tmp_path, weights)
    # test_d.py is unknown: it counts the default seconds and goes to the lighter shard.
    assert first == [
        ["tests/a/test_a.py", "tests/test_d.py"],
        ["tests/a/test_b.py", "tests/test_c.py"],
    ]


def test_a_heavy_item_runs_alone_and_its_file_deselects_it(tmp_path: Path) -> None:
    _tree(tmp_path, {"test_a.py": 1, "test_b.py": 1})
    heavy = "tests/test_a.py::test_x[p]"
    weights = _weights({"tests/test_a.py": 5, "tests/test_b.py": 20}, {heavy: 50})
    planned = ci_shard.shards(2, tmp_path, weights)
    assert planned == [[heavy], ["--deselect=" + heavy, "tests/test_a.py", "tests/test_b.py"]]
    assert ci_shard.check(2, None, tmp_path, weights) == []
    # An item that lands with its file is run by the file alone: no node id, no deselect.
    assert ci_shard.shards(1, tmp_path, weights) == [["tests/test_a.py", "tests/test_b.py"]]
    assert ci_shard.check(1, None, tmp_path, weights) == []
    # Weights of a file the tree no longer has are ignored.
    gone = _weights({}, {"tests/test_gone.py::t[p]": 9})
    assert ci_shard.shards(1, tmp_path, gone) == [["tests/test_a.py", "tests/test_b.py"]]


def test_check_reports_an_item_run_twice_or_never(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tree(tmp_path, {"test_a.py": 1})
    heavy = "tests/test_a.py::test_x[p]"
    weights = _weights({"tests/test_a.py": 5}, {heavy: 50})
    # A plan that forgets the deselect runs the item in both shards; one that drops it, never.
    monkeypatch.setattr(ci_shard, "shards", lambda *_: [[heavy], ["tests/test_a.py"]])
    assert ci_shard.check(2, None, tmp_path, weights) == [f"{heavy} is in shards 1 and 2"]
    monkeypatch.setattr(
        ci_shard, "shards", lambda *_: [[], ["--deselect=" + heavy, "tests/test_a.py"]]
    )
    assert ci_shard.check(2, None, tmp_path, weights) == [f"{heavy} is in no shard"]


def test_the_committed_pytest_weights_name_real_files_and_items() -> None:
    weights = ci_shard.load_pytest_weights()
    every = set(ci_shard.collect_files())
    assert set(weights["files"]) <= every
    assert all(v >= 1 for v in [*weights["files"].values(), *weights["items"].values()])
    for item in weights["items"]:
        assert item.split("::", 1)[0] in weights["files"], item
        assert "[" in item
    assert ci_shard.check(10, None) == []


def test_check_reports_a_list_that_was_not_run(tmp_path: Path) -> None:
    _tree(tmp_path, {"test_a.py": 10, "test_b.py": 5})
    ran = tmp_path / "ran"
    ran.mkdir()
    assert ci_shard.check(2, ran, tmp_path) == [
        "shard 1 recorded no list of the files it ran",
        "shard 2 recorded no list of the files it ran",
    ]
    (ran / "shard-1.txt").write_text("tests/test_a.py\n")
    (ran / "shard-2.txt").write_text("")
    assert ci_shard.check(2, ran, tmp_path) == ["shard 2 ran another list than the planned one"]
    (ran / "shard-2.txt").write_text("tests/test_b.py\n")
    assert ci_shard.check(2, ran, tmp_path) == []


def test_empty_tree_and_bad_count(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    assert ci_shard.check(2, None, tmp_path) == ["no test file found"]
    with pytest.raises(ValueError, match="at least 1"):
        ci_shard.shards(0)


def test_main(capsys: pytest.CaptureFixture[str]) -> None:
    assert ci_shard.main(["x", "files", "1", "2"]) == 0
    assert "tests/" in capsys.readouterr().out
    assert ci_shard.main(["x", "files", "3", "2"]) == 2
    assert ci_shard.shards(2, ci_shard.ROOT, ci_shard.load_pytest_weights())
    assert ci_shard.main(["x", "check", "3"]) == 0
    assert ci_shard.main(["x", "nope"]) == 2
    assert ci_shard.main(["x", "check", "2", "/nonexistent-dir"]) == 1


def _list(path: Path, names: list[str], root: Path) -> None:
    path.write_text(json.dumps([{"file": str(root / n), "projectName": "p"} for n in names]))


def test_check_vitest(tmp_path: Path) -> None:
    total, shards_dir, results = tmp_path / "total.json", tmp_path / "s", tmp_path / "r.json"
    shards_dir.mkdir()
    _list(total, ["a.ts", "b.ts", "c.ts"], tmp_path)
    assert ci_shard.check_vitest(total, shards_dir, 2, None, tmp_path) == [
        "vitest shard 1 recorded no list of its files",
        "vitest shard 2 recorded no list of its files",
        "a.ts is in no vitest shard",
        "b.ts is in no vitest shard",
        "c.ts is in no vitest shard",
    ]
    _list(shards_dir / "shard-1.json", ["a.ts", "b.ts"], tmp_path)
    _list(shards_dir / "shard-2.json", ["b.ts", "c.ts", "d.ts"], tmp_path)
    assert ci_shard.check_vitest(total, shards_dir, 2, None, tmp_path) == [
        "b.ts is in vitest shards 1 and 2",
        "d.ts is listed by a shard but not in the whole suite",
    ]
    _list(shards_dir / "shard-2.json", ["c.ts"], tmp_path)
    assert ci_shard.check_vitest(total, shards_dir, 2, None, tmp_path) == []
    results.write_text(
        json.dumps(
            {"testResults": [{"name": str(tmp_path / "a.ts")}, {"name": str(tmp_path / "x.ts")}]}
        )
    )
    assert ci_shard.check_vitest(total, shards_dir, 2, results, tmp_path) == [
        "b.ts reported no result",
        "c.ts reported no result",
        "x.ts reported a result but is not listed",
    ]
    _list(total, [], tmp_path)
    assert "no vitest file listed" in ci_shard.check_vitest(total, shards_dir, 2, None, tmp_path)


def test_main_check_vitest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        ci_shard.main(["x", "check-vitest", str(tmp_path / "nope.json"), str(tmp_path), "1"]) == 2
    )
    assert "nope.json" in capsys.readouterr().err


def test_vitest_shards_balance_by_weight_and_are_a_partition() -> None:
    weights = {"a": 100, "b": 60, "c": 50, "d": 40, "e": 10}
    shards = ci_shard.vitest_shards(["e", "d", "c", "b", "a", "new"], 2, weights)
    assert shards == [["a", "d"], ["b", "c", "e", "new"]]
    assert shards == ci_shard.vitest_shards(["a", "b", "c", "d", "e", "new"], 2, weights)
    flat = sorted(f for s in ci_shard.vitest_shards(["a", "b", "c"], 5, weights) for f in s)
    assert flat == ["a", "b", "c"]
    with pytest.raises(ValueError, match="at least 1"):
        ci_shard.vitest_shards(["a"], 0, weights)


def test_committed_weights_cover_the_whole_suite_and_balance_it() -> None:
    weights = json.loads(ci_shard.WEIGHTS.read_text())
    assert all(isinstance(v, int) and v >= 1 for v in weights.values())
    shards = ci_shard.vitest_shards(sorted(weights), 12, weights)
    loads = [sum(weights[f] for f in s) for s in shards]
    # The heaviest file bounds a shard from below; beyond that, at most 10% over the mean.
    assert max(loads) <= max(*weights.values(), 1.1 * sum(loads) / 12)


def test_main_vitest_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    total = tmp_path / "total.json"
    names = sorted(json.loads(ci_shard.WEIGHTS.read_text()))[:3]
    _list(total, names, ci_shard.ROOT)
    assert ci_shard.main(["x", "vitest-files", "1", "1", str(total)]) == 0
    assert capsys.readouterr().out.split() == names
    assert ci_shard.main(["x", "vitest-files", "2", "1", str(total)]) == 2


def test_check_vitest_allows_an_empty_selection_only_when_asked(tmp_path: Path) -> None:
    total = tmp_path / "total.json"
    _list(total, [], tmp_path)
    assert ci_shard.check_vitest(total, tmp_path, 0, None, tmp_path) == ["no vitest file listed"]
    assert ci_shard.check_vitest(total, tmp_path, 0, None, tmp_path, allow_empty=True) == []
